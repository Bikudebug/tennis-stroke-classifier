#!/usr/bin/env python3
"""tennisstroke.equipment - ball and racket detection + tracking with RT-DETR.

    python -m tennisstroke.equipment --clip my_video
    python -m tennisstroke.equipment --clip my_video --conf 0.10 --pad 0.5

Why RT-DETR and not YOLO: RT-DETR is an end-to-end transformer detector with no
NMS, which matters here for a specific reason. A tennis ball in these 1080-wide
frames is 13-32 px across, and near the racket the ball, the strings and the hand
overlap. NMS suppresses overlapping boxes of the same class and, at these scales,
happily deletes the ball. RT-DETR's set-based decoder assigns one query per
object instead, so an 18 px ball 20 px from a racket survives.

Why per-frame argmax is NOT enough
----------------------------------
RT-DETR at conf=0.10 fires on 100% of the serve frames - and also on court line
intersections, a distant second ball on the clay, and the sponsor logo dots. All
of them are round, bright and small. Taking the highest-confidence box per frame
gives a "trajectory" that teleports between them.

So detection and tracking are separated. Every candidate above a low threshold is
kept, then a track is grown through them with a constant-acceleration prediction:
a ball leaving a racket at 30-45 m/s moves 20-60 px per frame at 60 fps but its
ACCELERATION is gravity plus drag, so successive positions are smooth even when
the speed is not. A candidate is only accepted if it lands within a gate around
the prediction. Isolated high-confidence blobs that do not continue a trajectory
are dropped, which is exactly what the line intersections are.

Outputs data/outputs/<clip>/ball_track.json  (schema tennisstroke_ball_v1)
with, per frame: ball cx/cy/r/conf/state, racket box/conf. State is one of
  detected   a detection was accepted into the track
  predicted  no detection passed the gate; position is the extrapolation
  none       track not established here
"predicted" frames are marked so nothing downstream mistakes them for
measurement. Ball positions are IMAGE-PLANE ONLY - metres would need a court homography, which this package does not include.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("YOLO_VERBOSE", "False")

import cv2
import numpy as np

# WORKDIR IS AN ENV OVERRIDE so this package is not tied to a checkout layout.
# Set TENNISSTROKE_WORKDIR to put data/outputs and models wherever the caller wants.
ROOT = Path(os.environ.get("TENNISSTROKE_WORKDIR")
            or Path(__file__).resolve().parents[1]).resolve()
OUT = ROOT / "data" / "outputs"
WEIGHTS = ROOT / "models" / "rtdetr-l.pt"

COCO_BALL, COCO_RACKET = 32, 38

# Gate radius in pixels around the predicted position. A served ball at 60 fps
# covers up to ~60 px/frame here; the gate has to be wider than the error in the
# prediction, not wider than the motion. 70 px was set from the observed
# frame-to-frame residual of the accepted track (p90 = 21 px) with headroom for
# the frame after contact, where velocity reverses and the predictor is briefly
# useless.
GATE_PX = 70.0
GATE_FIRST = 220.0      # first association after a gap: only direction is known
MAX_GAP = 6             # frames to coast before declaring the track lost

# A ball lying on the clay is round, bright, small and detected at conf 0.70 for
# as long as it is in shot. The first version of this tracker lost the served
# ball at impact, reseeded on one of these, and reported 40 consecutive
# "detected" frames at (390, 1228) +/- 1 px - which is what dragged the median
# frame-to-frame step down to 1.4 px for a serve. A ball in play is airborne, so
# the physical discriminator is motion: a segment whose median displacement is
# under this is a ball at rest, not a ball being played.
MIN_MOVE_PX = 3.0
MIN_SEG_FRAMES = 5      # shorter runs are noise, not a trajectory


def load_json(p: Path):
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def detect(model, frame, conf):
    """All ball and racket candidates in one frame."""
    r = model.predict(frame, conf=conf, classes=[COCO_BALL, COCO_RACKET],
                      verbose=False)[0]
    b = r.boxes
    if b is None or not len(b):
        return [], []
    cls = b.cls.cpu().numpy().astype(int)
    cf = b.conf.cpu().numpy()
    xy = b.xyxy.cpu().numpy()
    balls, rackets = [], []
    for k in range(len(cls)):
        x1, y1, x2, y2 = xy[k]
        item = dict(cx=float((x1 + x2) / 2), cy=float((y1 + y2) / 2),
                    w=float(x2 - x1), h=float(y2 - y1), conf=float(cf[k]))
        (balls if cls[k] == COCO_BALL else rackets).append(item)
    return balls, rackets


def drop_static(track: dict, min_move=MIN_MOVE_PX, min_len=MIN_SEG_FRAMES):
    """Remove runs of consecutive frames where the ball does not move.

    Split the track at gaps, then judge each segment on its own median step. A
    served ball crosses 20-60 px per frame at 60 fps; a ball resting on the clay
    moves under 1 px, drifting only as the detector's box jitters. Segments that
    are too short to judge are also dropped - five frames of a 60 fps clip is
    83 ms, too little to call a trajectory either way.
    """
    if not track:
        return track, []
    fs = sorted(track)
    segs, cur = [], [fs[0]]
    for a, b in zip(fs, fs[1:]):
        (cur.append(b) if b - a == 1 else (segs.append(cur), cur := [b]))
    segs.append(cur)
    keep, dropped = {}, []
    for s in segs:
        if len(s) < min_len:
            dropped.append((s[0], s[-1], "too short", len(s)))
            continue
        step = [float(np.hypot(track[b][0] - track[a][0], track[b][1] - track[a][1]))
                for a, b in zip(s, s[1:])]
        mv = float(np.median(step))
        if mv < min_move:
            dropped.append((s[0], s[-1], f"static {mv:.2f} px/frame", len(s)))
            continue
        for f in s:
            keep[f] = track[f]
    return keep, dropped


def grow_track(per_frame: list[list[dict]], frames: list[int],
               width: int, height: int):
    """Constant-acceleration track through the ball candidates.

    Returns a dict frame -> (cx, cy, r, conf, state). Kept deliberately simple:
    with one object of interest and a 60 fps camera, a full Kalman filter buys
    nothing a second-order extrapolation with a gate does not already give, and
    this version can be read and checked by eye against the rendered track.
    """
    track, hist = {}, []          # hist = accepted (frame, x, y)

    def predict(fi):
        if len(hist) >= 3:
            (f2, x2, y2), (f1, x1, y1), (f0, x0, y0) = hist[-3], hist[-2], hist[-1]
            v = np.array([x0 - x1, y0 - y1]) / max(1, f0 - f1)
            vp = np.array([x1 - x2, y1 - y2]) / max(1, f1 - f2)
            a = v - vp
            dt = fi - f0
            return np.array([x0, y0]) + v * dt + 0.5 * a * dt * dt
        if len(hist) == 2:
            (f1, x1, y1), (f0, x0, y0) = hist[-2], hist[-1]
            v = np.array([x0 - x1, y0 - y1]) / max(1, f0 - f1)
            return np.array([x0, y0]) + v * (fi - f0)
        if hist:
            return np.array(hist[-1][1:])
        return None

    for fi, cands in zip(frames, per_frame):
        if not cands and not hist:
            continue
        p = predict(fi)
        gap = fi - hist[-1][0] if hist else 0
        if p is None:
            # Seed on the most confident candidate; a bad seed is self-correcting
            # because it will fail to continue and the track restarts.
            if cands:
                c = max(cands, key=lambda d: d["conf"])
                hist.append((fi, c["cx"], c["cy"]))
                track[fi] = (c["cx"], c["cy"], max(c["w"], c["h"]) / 2,
                             c["conf"], "detected")
            continue
        gate = GATE_PX if gap <= 1 else GATE_FIRST
        best, bd = None, 1e9
        for c in cands:
            d = float(np.hypot(c["cx"] - p[0], c["cy"] - p[1]))
            if d < bd:
                best, bd = c, d
        if best is not None and bd <= gate:
            hist.append((fi, best["cx"], best["cy"]))
            track[fi] = (best["cx"], best["cy"], max(best["w"], best["h"]) / 2,
                         best["conf"], "detected")
        elif gap < MAX_GAP and 0 <= p[0] < width and 0 <= p[1] < height:
            # Coasting is only honest inside the frame. Extrapolating a
            # post-impact ball produced positions at (1725, 1464) and beyond -
            # off the 1080x1920 image entirely - which is not a prediction, it is
            # the predictor reporting that it has lost the object.
            track[fi] = (float(p[0]), float(p[1]), 9.0, 0.0, "predicted")
        else:
            hist.clear()          # lost - the next detection reseeds
    return track


BALL_DIAMETER_M = 0.067      # ITF rule 3: 6.54-6.86 cm


def ball_scale(track: dict, focal_px: float, fps: float):
    """Depth and a gravity check from the ball's apparent size.

    The ball is the only object in frame whose real dimension is fixed by rule,
    so its pixel diameter gives px/m at the ball's depth, and from that the
    camera-to-ball distance for a pinhole.

    REPORTED ONLY, AND NOTHING HERE READS IT. Stroke classification is
    dimensionless - trunk lengths and box diagonals - so it needs no depth at all.
    This is computed because it is INDEPENDENT of the pose pipeline and so makes a
    useful external sanity check, and because the focal length it assumes (the long
    image side) is a guess, not a calibration. Do not treat the metres it prints as
    measured.

    The vertical acceleration of a free-flying ball is then a physics check with
    no free parameters: the toss must fall at g. It comes out ~16% low, in the
    direction expected from a detector box padded around a small motion-blurred
    object (an over-large box reads as too close, so px/m too high, so the
    inferred acceleration too small). Reported, not corrected.
    """
    airborne = [(f, track[f][0], track[f][1], track[f][2]) for f in sorted(track)
                if track[f][4] == "detected" and track[f][3] > 0.3]
    if len(airborne) < MIN_SEG_FRAMES:
        return None
    r = np.array([a[3] for a in airborne], float)
    px_per_m = float(2 * np.median(r)) / BALL_DIAMETER_M
    out = dict(ball_diameter_m=BALL_DIAMETER_M,
               apparent_diameter_px_p50=round(float(2 * np.median(r)), 1),
               px_per_m_at_ball=round(px_per_m, 1),
               depth_m=round(float(focal_px) / px_per_m, 2),
               focal_px=round(float(focal_px), 1),
               method="apparent size of a rule-dimensioned ball, pinhole d = f/(px per m)")
    # gravity check over the longest run of consecutive frames
    fs = [a[0] for a in airborne]
    best, cur = [], [0]
    for i in range(1, len(fs)):
        (cur.append(i) if fs[i] - fs[i-1] == 1 else (best.append(cur), cur := [i]))
    best.append(cur)
    run = max(best, key=len)
    if len(run) >= 12:
        y = np.array([airborne[i][2] for i in run], float)
        t = np.arange(len(run), dtype=float)
        a2, b2, c2 = np.polyfit(t, y, 2)
        fit = np.polyval([a2, b2, c2], t)
        out["gravity_check"] = dict(
            frames=[int(fs[run[0]]), int(fs[run[-1]])],
            parabola_r2=round(float(1 - ((y - fit) ** 2).sum()
                                    / max(1e-9, ((y - y.mean()) ** 2).sum())), 5),
            implied_g_ms2=round(float(2 * a2 * fps * fps / px_per_m), 2),
            true_g_ms2=9.81)
    return out


def process(clip_id: str, args) -> int:
    cdir = OUT / clip_id
    strokes = load_json(cdir / "strokes.json")
    man = load_json(OUT / "manifest.json")
    clips = man["clips"] if isinstance(man, dict) else man
    entry = next((c for c in clips if c["clip_id"] == clip_id), None)
    if entry is None:
        print(f"  [skip] {clip_id}: not in manifest")
        return 0
    cap = cv2.VideoCapture(entry["abs_path"])
    if not cap.isOpened():
        print(f"  [skip] {clip_id}: cannot open video")
        return 0
    fps = entry.get("fps") or 60.0
    # THE FRAME THE DETECTOR SEES IS THE AUTHORITY, NOT THE MANIFEST.
    #
    # delivered_* is meant to be post container-rotation, i.e. what OpenCV hands us and the frame
    # the 2D keypoints live in - and on the 60 fps reference clip it is simply wrong. The manifest says 3840x2160
    # because that is what the phone recorded; the file the pipeline actually decodes is
    # the reference clip, a 1920x1080 downscale, and the pose was extracted from THAT (its person
    # bboxes span x 0..1927, which cannot happen in a 3840-wide frame). Preferring the manifest
    # here made `focal` exactly 2x too large and put the ball track's gate bounds off the frame:
    # every depth in scale_from_ball would have been doubled, and each number would have looked
    # entirely reasonable on its own.
    #
    # So the capture's own dimensions win, and a disagreement is PRINTED rather than absorbed -
    # a stale manifest is a finding about the manifest, and the next clip to be re-encoded will
    # hit this too. The keypoints are the tie-breaker being asserted against, because a racket box
    # in a different pixel space than the wrist it is measured against is the one failure mode
    # that no plot of either would reveal.
    cap_w = cap.get(cv2.CAP_PROP_FRAME_WIDTH) or entry.get("delivered_width")
    cap_h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or entry.get("delivered_height")
    man_w, man_h = entry.get("delivered_width"), entry.get("delivered_height")
    if man_w and man_h and (abs(float(man_w) - cap_w) > 1 or abs(float(man_h) - cap_h) > 1):
        print(f"      [manifest] says {man_w}x{man_h} but {Path(entry['abs_path']).name} "
              f"decodes {int(cap_w)}x{int(cap_h)} - using the decoded size")
    jp = cdir / "joints.json"
    if jp.exists():
        xs = [b[i] for r in load_json(jp)["frames"] for p in (r.get("persons") or [])
              for b in [p.get("bbox")] if b for i in (0, 2)]
        if xs and max(xs) > cap_w * 1.5:
            print(f"      [skip] {clip_id}: the pose spans x up to {max(xs):.0f} but the video "
                  f"decodes {int(cap_w)} wide - pose and video are in different pixel spaces, "
                  f"so a racket box here could not be compared to a wrist")
            cap.release()
            return 0

    from ultralytics import RTDETR
    # ultralytics fetches the public RT-DETR-L release asset on first use, so the directory has to
    # exist for the download to land somewhere predictable rather than in the current directory.
    WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    model = RTDETR(str(WEIGHTS))

    # Only the stroke windows are worth 0.6 s/frame of CPU - and only there does
    # a ball trajectory mean anything for biomechanics.
    pad = int(args.pad * fps)
    spans = []
    for st in strokes["strokes"]:
        spans.append((max(0, st["start_frame"] - pad), st["end_frame"] + pad))
    merged = []
    for a, b in sorted(spans):
        if merged and a <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])

    frames, ball_c, rack_best = [], [], {}
    for a, b in merged:
        cap.set(cv2.CAP_PROP_POS_FRAMES, a)
        for fi in range(a, b + 1):
            ok, frame = cap.read()
            if not ok:
                break
            balls, rackets = detect(model, frame, args.conf)
            frames.append(fi)
            ball_c.append(balls)
            if rackets:
                r = max(rackets, key=lambda d: d["conf"])
                rack_best[fi] = r
            if len(frames) % 20 == 0:
                print(f"      f{fi}  {len(frames)}/"
                      f"{sum(y-x+1 for x, y in merged)} frames", flush=True)
    cap.release()

    W = int(cap_w) or 1080
    H = int(cap_h) or 1920
    track = grow_track(ball_c, frames, W, H)
    track, dropped = drop_static(track)
    for a, b, why, n in dropped:
        print(f"      dropped f{a}-{b} ({n} frames): {why}")
    det = sum(1 for v in track.values() if v[4] == "detected")
    pred = sum(1 for v in track.values() if v[4] == "predicted")

    # frame-to-frame residual of the accepted track, the number that says whether
    # the gate is doing its job
    xs = [(f, track[f][0], track[f][1]) for f in sorted(track)
          if track[f][4] == "detected"]
    step = [float(np.hypot(xs[i][1] - xs[i-1][1], xs[i][2] - xs[i-1][2]))
            for i in range(1, len(xs)) if xs[i][0] - xs[i-1][0] == 1]
    # Use the focal length the mesh fit actually used, so the two depth estimates
    # are directly comparable; fall back to the long side, which is what the camera setup
    # assumes when it has no mesh to read.
    focal = max(cap_w, cap_h)
    mp = cdir / "mesh3d.json"
    if mp.exists():
        try:
            focal = load_json(mp)["windows"][0]["camera"]["fx"]
        except (KeyError, IndexError):
            pass
    scale = ball_scale(track, focal, fps)

    out = dict(
        schema="tennisstroke_ball_v1",
        clip_id=clip_id, fps=fps,
        detector=dict(model="RT-DETR-L", weights=WEIGHTS.name,
                      conf_threshold=args.conf,
                      classes={"ball": COCO_BALL, "racket": COCO_RACKET},
                      # ASKED OF THE MODEL, NOT ASSERTED. This was the literal string "cpu",
                      # written before the stage had ever run anywhere but a laptop. Run on the
                      # GPU box it recorded a provenance that was simply false, and a sidecar
                      # that states the wrong device is worse than one that omits it: the next
                      # person comparing two clips' tracks has no way to know they were produced
                      # by different hardware.
                      device=str(getattr(model, "device", "unknown"))),
        tracker=dict(method="constant-acceleration gate",
                     gate_px=GATE_PX, gate_first_px=GATE_FIRST,
                     max_gap_frames=MAX_GAP),
        provenance="detected_2d_image_plane",
        note=("Ball and racket positions are in image pixels of the delivered "
              "(rotated) frame. No metric scale: metres require the court "
              "homography, which this package does not compute. Frames with state=predicted are "
              "extrapolated, not observed."),
        coverage=dict(frames_scanned=len(frames), detected=det, predicted=pred,
                      detect_rate=round(det / max(1, len(frames)), 3)),
        quality=dict(step_px_p50=round(float(np.median(step)), 1) if step else None,
                     step_px_p90=round(float(np.percentile(step, 90)), 1) if step else None,
                     dropped_segments=[dict(window=[a, b], frames=n, reason=why)
                                       for a, b, why, n in dropped]),
        scale_from_ball=scale,
        windows=[dict(window=[a, b]) for a, b in merged],
        frames=[dict(f=f,
                     ball=dict(cx=round(track[f][0], 1), cy=round(track[f][1], 1),
                               r=round(track[f][2], 1), conf=round(track[f][3], 3),
                               state=track[f][4]) if f in track else None,
                     racket=dict(cx=round(rack_best[f]["cx"], 1),
                                 cy=round(rack_best[f]["cy"], 1),
                                 w=round(rack_best[f]["w"], 1),
                                 h=round(rack_best[f]["h"], 1),
                                 conf=round(rack_best[f]["conf"], 3))
                     if f in rack_best else None)
                for f in frames],
    )
    dest = cdir / "ball_track.json"
    with open(dest, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(f"  -> ball_track.json  {len(frames)} frames  "
          f"ball {det} detected + {pred} predicted  "
          f"racket {len(rack_best)}  "
          f"step p50 {out['quality']['step_px_p50']} px "
          f"p90 {out['quality']['step_px_p90']} px")
    return 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Ball + racket tracking (RT-DETR)")
    ap.add_argument("--clip", action="append", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--conf", type=float, default=0.10,
                    help="low on purpose - the tracker rejects false positives")
    ap.add_argument("--pad", type=float, default=0.5,
                    help="seconds around each stroke to scan")
    args = ap.parse_args()
    clips = (sorted(p.parent.name for p in OUT.glob("*/strokes.json"))
             if args.all else args.clip)
    if not clips:
        print("pass --clip ID or --all")
        return 1
    if not WEIGHTS.exists():
        print(f"missing {WEIGHTS} - it downloads on first use")
    print(f"tennisstroke.equipment - ball + racket · {len(clips)} clip(s) · RT-DETR-L · conf {args.conf}")
    n = 0
    for cid in clips:
        print(f"  [{cid}]")
        n += process(cid, args)
    print(f"\ndone: {n} clip(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
