#!/usr/bin/env python3
"""tennisstroke.pose - 2D pose extraction: video -> production-schema joints.json (+ annotated preview).

Backend: RTMPose WholeBody (COCO-WholeBody-133) via rtmlib/ONNX Runtime. Chosen
empirically, not by preference: WholeBody supplies 29/29 of the joints the
production schema carries, COCO-17 only 19/29 (no toes, heels, thumbs, pinkies).
Selectable with --format so the backend stays swappable.

Outputs per clip, under data/outputs/<clip_id>/:
    joints.json         production schema — frame_idx / timestamp_ms / fps /
                        persons[track_id, keypoints{name:{x,y,x_px,y_px,
                        confidence,visible}}, bbox] / ball / racket
    joints_extras.json  face + hand keypoints, sidecar so they cannot break the
                        detector schema consumed downstream
    pose_meta.json      run provenance: backend, timings, coverage, track stats
    annotated.mp4       skeleton overlay (optional, --annotate) — the thing you
                        can actually watch to confirm the pose is real

Two things this stage must get right, because everything downstream inherits them:

  * **Timestamps from the decoder, not from a frame counter.** t = frame_idx/fps
    assumes a perfectly constant frame rate. These clips are phone recordings at
    59.94-59.97 fps, and CAP_PROP_POS_MSEC is what the container actually says.
    Velocity is a derivative, so a timing error is a velocity error.
  * **Stable track_id across frames.** Without it, "the player" silently swaps to
    the hitting partner mid-clip and the stroke segmentation is nonsense. rtmlib
    has no tracker, so a small IoU+centroid tracker lives here.

Usage:
    python -m tennisstroke.pose --clip my_video --annotate --max-frames 300
    python -m tennisstroke.pose --all --stride 1
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

# WORKDIR IS AN ENV OVERRIDE so this package is not tied to a checkout layout.
# Set TENNISSTROKE_WORKDIR to put data/outputs and config wherever the caller wants; tennisstroke.run
# sets it for every stage so all three write into one --out directory.
ROOT = Path(os.environ.get("TENNISSTROKE_WORKDIR")
            or Path(__file__).resolve().parents[1]).resolve()
OUT = ROOT / "data" / "outputs"
CONFIG = ROOT / "config"

from .schema import (  # noqa: E402
    build_frame, load_mapping, verify_downstream_coverage,
)

# COCO-17 skeleton, for the overlay only.
SKELETON = [
    (0, 1), (0, 2), (1, 3), (2, 4),            # head
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),   # arms + shoulder line
    (5, 11), (6, 12), (11, 12),                # trunk
    (11, 13), (13, 15), (12, 14), (14, 16),    # legs
]


class Tracker:
    """Minimal multi-person tracker: IoU-first, centroid fallback.

    Deliberately simple and explicit rather than a dependency. Tennis clips have
    at most 2-3 people, well separated, so greedy matching on IoU is sufficient;
    the centroid fallback covers frames where the detector box jitters enough to
    drop IoU to zero but the person clearly has not teleported.
    """

    def __init__(self, iou_thr: float = 0.3, max_missing: int = 15,
                 centroid_frac: float = 0.5):
        self.iou_thr = iou_thr
        self.max_missing = max_missing
        self.centroid_frac = centroid_frac
        self.tracks: dict[int, dict] = {}   # id -> {bbox, missing, last_frame}
        self._next = 1

    @staticmethod
    def _iou(a, b) -> float:
        ax0, ay0, ax1, ay1 = a
        bx0, by0, bx1, by1 = b
        ix0, iy0 = max(ax0, bx0), max(ay0, by0)
        ix1, iy1 = min(ax1, bx1), min(ay1, by1)
        iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
        inter = iw * ih
        if inter <= 0:
            return 0.0
        ua = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
        return inter / ua if ua > 0 else 0.0

    def update(self, bboxes: list, frame_idx: int) -> list[int]:
        for t in self.tracks.values():
            t["missing"] += 1

        assigned: dict[int, int] = {}
        free = set(range(len(bboxes)))

        # Pass 1: IoU, greedy best-first over all (track, detection) pairs.
        pairs = []
        for tid, t in self.tracks.items():
            for di in free:
                iou = self._iou(t["bbox"], bboxes[di])
                if iou >= self.iou_thr:
                    pairs.append((iou, tid, di))
        for iou, tid, di in sorted(pairs, reverse=True):
            if tid in assigned.values() or di not in free:
                continue
            assigned[di] = tid
            free.discard(di)

        # Pass 2: centroid distance, scaled by box size so it adapts to how large
        # the person appears rather than using a fixed pixel budget.
        for di in sorted(free):
            bx = bboxes[di]
            cx, cy = (bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2
            diag = float(np.hypot(bx[2] - bx[0], bx[3] - bx[1]))
            best, bestd = None, 1e18
            for tid, t in self.tracks.items():
                if tid in assigned.values():
                    continue
                tb = t["bbox"]
                d = float(np.hypot((tb[0] + tb[2]) / 2 - cx, (tb[1] + tb[3]) / 2 - cy))
                if d < bestd:
                    best, bestd = tid, d
            if best is not None and bestd <= self.centroid_frac * diag:
                assigned[di] = best

        out = []
        for di, bx in enumerate(bboxes):
            tid = assigned.get(di)
            if tid is None:
                tid = self._next
                self._next += 1
            self.tracks[tid] = {"bbox": bx, "missing": 0, "last_frame": frame_idx}
            out.append(tid)

        for tid in [k for k, v in self.tracks.items() if v["missing"] > self.max_missing]:
            del self.tracks[tid]
        return out


def flag_implausible_jumps(frames: list, primary_tid: int, fps: float,
                           joints: tuple = ("right_wrist", "left_wrist",
                                            "right_elbow", "left_elbow",
                                            "right_ankle", "left_ankle"),
                           proximal_joints: tuple = ("left_shoulder", "right_shoulder",
                                                     "left_hip", "right_hip"),
                           max_body_lengths_per_s: float = 12.0,
                           max_proximal_body_lengths_per_s: float = 5.0,
                           round_trip_frac: float = 0.18,
                           return_frac: float = 0.35) -> dict:
    """Mark keypoints that moved impossibly fast between consecutive frames.

    Why this is not optional. Verified on clip C (serve set) frames 128-134
    (a rendered frame strip): the right wrist teleports
    from the hip to beside the elbow and back while the body is nearly static —
    254 px in one frame against a 3.5 px median. Confidence stays ~0.45 through
    the whole event, so no confidence threshold can catch it; only the kinematics
    can. Left unflagged, `max()` over velocity returns that artefact instead of
    the real peak. This is exactly the failure behind a commercial pipeline's "racket velocity
    130+ m/s" bug, and behind implausible velocity aggregates in
    commercial tracking data generally.

    The limit is expressed in **body lengths per second**, not pixels, so it is
    resolution- and distance-independent. A human wrist peaks near 8-10 body
    lengths/s in an elite serve, so 12 is a generous ceiling that only rejects
    the physically impossible: it flags artefacts without clipping real swings.

    ONE CEILING CANNOT SERVE EVERY JOINT, and applying the wrist's to all of them
    is how two shoulder artefacts reached the dashboard. 12.0 was reasoned about
    the WRIST, as the paragraph above says outright. A shoulder is the proximal
    end of the chain the dashboard reports in order precisely BECAUSE proximal
    segments are slower than distal ones, so a shoulder travelling at a hand's
    speed is a defect by definition - yet it passes a hand's ceiling untouched.
    Two did: clip C (serve set) f1909, where the left and right shoulders exchange
    positions for a single frame and swap back (10.09 bd/s, published as 9.8 on
    a smash), and the 60 fps reference clip f6956 (11.24 bd/s, published on `unclassified`
    s034). Both describe a shoulder outrunning the hand it drives, which no
    kinetic chain does.

    THE SECOND CEILING IS MEASURED, NOT GUESSED. Over 61446 visible consecutive
    pairs across all 17 clips, proximal joints run at median 0.40 bd/s, p99
    1.94, p99.9 3.12, and the cleanest joint (left_hip) maxes at 4.24. At 5.0 -
    above p99.9 and above every clean sample - this flags 16 samples in 61446
    (0.026%) and catches both known defects plus clip F (forehand set) f968 (8.18) and
    clip C (serve set) f1910, which are the same artefact and were equally wrong.
    12.0 catches 2 of the 16 and misses both known defects.

    WHY NOT LOWER `round_trip_frac` INSTEAD. The f1909 swap steps 0.168 body
    lengths against that rule's 0.18 floor, missing by 0.012 - but the floor
    cannot be lowered globally, because the comment below records that a real
    wrist accelerating into contact travels 0.33 bd against an artefact's 0.35.
    For a WRIST the two are inseparable by distance. For a shoulder they are
    trivially separable, because a shoulder never travels that far at all. The
    envelope is what differs per joint, so the envelope is what is set per joint.

    THAT CEILING IS NOT ENOUGH ON ITS OWN, and a published trail proved it. A
    spike can sit just under it — 170 px against a 196 px ceiling on a 60 fps clip —
    and it cannot be tightened, because the fastest real frame of that same
    serve travels almost as far. So a second, independent rule follows the loop
    below: a joint that goes out and comes straight back within one or two
    frames was attributed elsewhere, whatever its speed. See the comment there.

    Marks each offending keypoint `"implausible_jump": True` and drops its
    `visible` flag, so every downstream consumer already gating on `visible`
    inherits the filter for free. Nothing is deleted or interpolated — the
    measurement stays in the file, labelled.
    """
    seq = []
    for f in frames:
        for p in f["persons"]:
            if p["track_id"] == primary_tid:
                seq.append((f, p))
                break

    # Each joint carries its own ceiling, so the wrist keeps the generous 12.0 it was calibrated
    # for while a shoulder is held to what a shoulder actually does. The round-trip rule below is
    # left on the distal set alone: it is a rule about misattribution between similar-looking limbs,
    # and its floor is calibrated against a real wrist's excursion, not a torso's.
    ceilings = {j: max_body_lengths_per_s for j in joints}
    ceilings.update({j: max_proximal_body_lengths_per_s for j in proximal_joints})
    distal = tuple(joints)          # the round-trip rule's own set, before the proximal ones join
    joints = tuple(ceilings)

    flagged = {j: 0 for j in joints}
    for (fa, pa), (fb, pb) in zip(seq, seq[1:]):
        dt = (fb["timestamp_ms"] - fa["timestamp_ms"]) / 1000.0
        if dt <= 0:
            dt = 1.0 / fps
        # Body length from the bbox diagonal: the only scale reference available
        # per frame that does not depend on a joint that may itself be the bad one.
        bb = pb.get("bbox") or pa.get("bbox")
        if not bb:
            continue
        body = float(np.hypot(bb[2] - bb[0], bb[3] - bb[1]))
        if body <= 1:
            continue
        for j in joints:
            ka, kb = pa["keypoints"].get(j), pb["keypoints"].get(j)
            if not ka or not kb:
                continue
            ceiling_px = ceilings[j] * body * dt
            d = float(np.hypot(kb["x_px"] - ka["x_px"], kb["y_px"] - ka["y_px"]))
            if d > ceiling_px:
                kb["implausible_jump"] = True
                kb["visible"] = False
                flagged[j] += 1

    # ---- OUT AND STRAIGHT BACK, which the speed ceiling above cannot catch.
    #
    # Verified on a 60 fps clip frames 325-328, published in the serve trail: the right wrist sits at
    # x=367, jumps to x=537, holds for one frame, and returns to x=382 - 170 px out and 157 px back
    # while the body is nearly static. Confidence is 0.68, 0.70, 0.76 through the whole event, so no
    # confidence gate sees it, and the displacement is 170 px against a 196 px ceiling, so the speed
    # gate passes it by 26 px.
    #
    # THE CEILING CANNOT BE TIGHTENED TO CATCH IT. In this same track the wrist really does travel
    # 1.04 torso lengths in one frame accelerating into contact, which is 0.33 of a body length
    # against this artefact's 0.35. Any threshold that rejects the spike also rejects the fastest
    # part of a real serve - the one part the metrics are about. The two are not separable by
    # distance, so distance is the wrong question.
    #
    # WHAT SEPARATES THEM IS THE RETURN. A limb accelerating through a swing keeps going: successive
    # displacements point the same way. A misattributed keypoint goes somewhere and comes back to
    # where the limb actually was, so the two displacements are large, comparable, and nearly
    # opposite. That is the shape tested here: both steps above `round_trip_frac` of the ceiling, and
    # the net displacement across the pair under `return_frac` of the distance travelled out. Real
    # acceleration fails the second condition by construction - it has no net-zero.
    #
    # A WINDOW OF ONE OR TWO FRAMES, because that is what this artefact does: the pose model
    # attributes the joint to another position (a ball, the other arm, a line on the court) for as
    # long as that position looks better, then recovers. A longer hold is a tracking failure of a
    # different kind and is not claimed here.
    round_trip = {j: 0 for j in distal}
    for span in (1, 2):
        for a in range(len(seq) - span - 1):
            (fa, pa), (fb, pb) = seq[a], seq[a + span + 1]
            mid = [seq[a + s] for s in range(1, span + 1)]
            bb = pb.get("bbox") or pa.get("bbox")
            if not bb:
                continue
            body = float(np.hypot(bb[2] - bb[0], bb[3] - bb[1]))
            if body <= 1:
                continue
            for j in distal:
                ka, kb = pa["keypoints"].get(j), pb["keypoints"].get(j)
                if not ka or not kb:
                    continue
                outs = []
                for _, pm in mid:
                    km = pm["keypoints"].get(j)
                    if not km or not km.get("visible"):
                        outs = []
                        break
                    outs.append(km)
                if not outs:
                    continue
                # OUT to the far excursion, BACK to where the limb resumes.
                d_out = float(np.hypot(outs[0]["x_px"] - ka["x_px"],
                                       outs[0]["y_px"] - ka["y_px"]))
                d_back = float(np.hypot(kb["x_px"] - outs[-1]["x_px"],
                                        kb["y_px"] - outs[-1]["y_px"]))
                d_net = float(np.hypot(kb["x_px"] - ka["x_px"], kb["y_px"] - ka["y_px"]))
                floor = round_trip_frac * body
                if (d_out > floor and d_back > floor
                        and d_net < return_frac * max(d_out, d_back)):
                    for km in outs:
                        if not km.get("implausible_jump"):
                            km["implausible_jump"] = True
                            km["visible"] = False
                            round_trip[j] += 1
    for j in distal:
        flagged[j] += round_trip[j]

    n = max(1, len(seq))
    return {
        "flagged_counts": flagged,
        "flagged_fraction": {j: round(c / n, 5) for j, c in flagged.items()},
        "max_body_lengths_per_s": max_body_lengths_per_s,
        # THE TWO CEILINGS, IN THE FILE. A reader cannot otherwise tell that a shoulder was held to
        # a different bar than a wrist, and the whole point is that they are not comparable.
        "max_proximal_body_lengths_per_s": max_proximal_body_lengths_per_s,
        "proximal_joints": list(proximal_joints),
        "round_trip_counts": round_trip,
        "round_trip_frac": round_trip_frac,
        "return_frac": return_frac,
        "frames_checked": len(seq),
        "_method": "consecutive-frame displacement above the joint's ceiling x bbox-diagonal x dt "
                   "is physically impossible; keypoint kept but marked implausible_jump and "
                   "visible=False. TWO ceilings: 12.0 bd/s for the distal joints, which is what a "
                   "wrist was calibrated for, and 5.0 for shoulders and hips, because the kinetic "
                   "chain the dashboard reports is ordered proximal-to-distal precisely because "
                   "proximal segments are SLOWER - so a shoulder at a hand's speed is a defect that "
                   "a hand's ceiling cannot see. Measured over 61446 visible pairs of all 17 clips: "
                   "proximal median 0.40 bd/s, p99 1.94, p99.9 3.12, cleanest-joint max 4.24.",
        "_method_round_trip": "a joint that moves more than round_trip_frac x bbox-diagonal out "
                              "and back within 1-2 frames, with net displacement under return_frac "
                              "of the excursion, was attributed elsewhere and recovered - real "
                              "acceleration has no net-zero. Catches spikes that sit under the "
                              "speed ceiling, which cannot be tightened without rejecting the "
                              "fastest real frames of a serve.",
    }


def bbox_from_kpts(kpts: np.ndarray, scores: np.ndarray, thr: float = 0.3) -> list:
    """Keypoint-hull bbox. rtmlib returns pose results without the detector box,
    so it is reconstructed from the confident keypoints."""
    v = scores >= thr
    if v.sum() < 3:
        v = scores >= (scores.max() * 0.5 if scores.size else 0.0)
    pts = kpts[v]
    if pts.size == 0:
        return [0.0, 0.0, 0.0, 0.0]
    return [float(pts[:, 0].min()), float(pts[:, 1].min()),
            float(pts[:, 0].max()), float(pts[:, 1].max())]


def draw_overlay(frame, persons: list, primary_tid: int | None):
    """Skeleton overlay. The primary track is highlighted so it is visually
    obvious whether tracking held onto the right person for the whole clip."""
    import cv2

    for p in persons:
        k, s, tid = p["kpts"], p["scores"], p["track_id"]
        is_primary = (tid == primary_tid)
        col = (0, 235, 255) if is_primary else (150, 150, 150)
        thick = 2 if is_primary else 1
        for a, b in SKELETON:
            if s[a] >= 0.3 and s[b] >= 0.3:
                cv2.line(frame, tuple(k[a][:2].astype(int)),
                         tuple(k[b][:2].astype(int)), col, thick, cv2.LINE_AA)
        for i in range(17):
            if s[i] >= 0.3:
                cv2.circle(frame, tuple(k[i][:2].astype(int)),
                           3 if is_primary else 2, (60, 60, 255) if is_primary else col,
                           -1, cv2.LINE_AA)
        x0, y0, x1, y1 = (int(v) for v in p["bbox"])
        cv2.rectangle(frame, (x0, y0), (x1, y1), col, thick)
        cv2.putText(frame, f"id{tid}" + (" *" if is_primary else ""),
                    (x0, max(14, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1,
                    cv2.LINE_AA)
    return frame


def extract_clip(clip: dict, spec: dict, args, model) -> dict:
    import cv2

    clip_id = clip["clip_id"]
    dest = OUT / clip_id
    dest.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(clip["abs_path"])
    if not cap.isOpened():
        return {"clip_id": clip_id, "error": "cannot open video"}

    fps = float(clip.get("fps") or cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    # A start offset lets a subset run cover frames that actually contain strokes.
    # The lead-in of a serve clip is the player walking to the baseline, so
    # "first N frames" is not a representative sample of the clip.
    start = max(0, int(getattr(args, "start_frame", 0) or 0))
    if start:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    limit = min(total, start + args.max_frames) if args.max_frames else total

    writer = None
    if args.annotate:
        w = int(clip.get("delivered_width") or cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(clip.get("delivered_height") or cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(str(dest / "annotated.mp4"),
                                 cv2.VideoWriter_fourcc(*"mp4v"),
                                 fps / max(1, args.stride), (w, h))

    tracker = Tracker()
    frames, extras_all = [], []
    # Swing energy per track: total wrist travel. The player hitting the ball
    # moves their wrists far more than a partner standing still, so this picks
    # the subject without assuming they are the largest or most central person.
    energy: dict[int, float] = {}
    last_wrist: dict[int, np.ndarray] = {}
    counts: dict[int, int] = {}
    t0 = time.time()
    fi = start
    n_inferred = 0

    while fi < limit:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        if args.stride > 1 and (fi % args.stride):
            fi += 1
            continue

        # Decoder timestamp, read BEFORE inference. Falls back to the frame
        # counter only if the container carries no PTS.
        t_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
        if t_ms <= 0 and fi > 0:
            t_ms = fi / fps * 1000.0

        fh, fw = frame.shape[:2]
        kpts, scores = model(frame)
        kpts, scores = np.asarray(kpts, float), np.asarray(scores, float)
        n_inferred += 1

        persons_raw = []
        if kpts.ndim == 3 and kpts.shape[0] > 0:
            bboxes = [bbox_from_kpts(kpts[i], scores[i]) for i in range(kpts.shape[0])]
            tids = tracker.update(bboxes, fi)
            for i, tid in enumerate(tids):
                persons_raw.append({"track_id": tid, "kpts": kpts[i],
                                    "scores": scores[i], "bbox": bboxes[i]})
                counts[tid] = counts.get(tid, 0) + 1
                # Wrist travel, normalised by box diagonal so a person close to
                # the camera does not out-score one further away purely by scale.
                w_l, w_r = kpts[i][9][:2], kpts[i][10][:2]
                cur = np.concatenate([w_l, w_r])
                if tid in last_wrist:
                    diag = float(np.hypot(bboxes[i][2] - bboxes[i][0],
                                          bboxes[i][3] - bboxes[i][1])) or 1.0
                    energy[tid] = energy.get(tid, 0.0) + float(
                        np.linalg.norm(cur - last_wrist[tid])) / diag
                last_wrist[tid] = cur

        # Map into the production schema via the adapter (single source of truth
        # for indices — nothing hardcoded here).
        persons_mapped = [
            {"track_id": p["track_id"],
             "keypoints": np.column_stack([p["kpts"][:, 0], p["kpts"][:, 1],
                                           p["scores"]]).tolist(),
             "bbox": p["bbox"]}
            for p in persons_raw
        ]
        frame_dict, extras_entry = build_frame(
            frame_idx=fi, timestamp_ms=t_ms, fps=fps, persons=persons_mapped,
            frame_w=fw, frame_h=fh, spec=spec,
        )
        frames.append(frame_dict)
        if extras_entry["persons"]:
            extras_all.append(extras_entry)

        if writer is not None:
            primary = max(energy, key=energy.get) if energy else None
            vis = draw_overlay(frame, persons_raw, primary)
            cv2.putText(vis, f"{clip_id}  f{fi}  t={t_ms/1000:.2f}s  "
                             f"{len(persons_raw)} person(s)",
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
                        cv2.LINE_AA)
            writer.write(vis)

        if args.progress and n_inferred % args.progress == 0:
            el = time.time() - t0
            print(f"      f{fi}/{limit}  {n_inferred} inferred  "
                  f"{el/n_inferred:.3f}s/frame  eta "
                  f"{(limit - fi)/max(1,args.stride)*el/n_inferred:.0f}s", flush=True)
        fi += 1

    cap.release()
    if writer is not None:
        writer.release()

    elapsed = time.time() - t0
    primary = max(energy, key=energy.get) if energy else None

    # Kinematic plausibility BEFORE coverage, so the reported coverage reflects
    # the data downstream will actually trust.
    jump_report = (flag_implausible_jumps(frames, primary, fps,
                                          max_body_lengths_per_s=args.max_body_lengths_per_s)
                   if primary is not None else {})

    # Coverage: how often each required joint is actually visible on the primary
    # track. A metric built on a joint with poor coverage is not trustworthy, so
    # this number travels with the data instead of being rediscovered later.
    req = sorted({j for js in spec.get("downstream_required_joints", {}).values()
                  if isinstance(js, list) for j in js})
    seen = {j: 0 for j in req}
    n_primary = 0
    for f in frames:
        for p in f["persons"]:
            if p["track_id"] != primary:
                continue
            n_primary += 1
            for j in req:
                kp = p["keypoints"].get(j)
                if kp and kp["visible"]:
                    seen[j] += 1
    coverage = {j: round(seen[j] / n_primary, 4) for j in req} if n_primary else {}

    (dest / "joints.json").write_text(json.dumps({
        "schema": "tennisstroke_joints_v1",
        "clip_id": clip_id,
        "source_video": clip["rel_path"],
        "fps": fps,
        "frame_count": len(frames),
        "keypoint_format": spec["format"],
        "primary_track_id": primary,
        "frames": frames,
    }), encoding="utf-8")

    (dest / "joints_extras.json").write_text(json.dumps({
        "schema": "tennisstroke_joints_extras_v1",
        "clip_id": clip_id,
        "_desc": "face/hand keypoint sidecar; kept out of joints.json so the "
                 "detector schema consumed downstream cannot be broken by them",
        "frames": extras_all,
    }), encoding="utf-8")

    meta = {
        "schema": "tennisstroke_pose_meta_v1",
        "clip_id": clip_id,
        "subject_id": clip.get("subject_id"),
        "stature_m": clip.get("stature_m"),
        "view_class": clip.get("view_class"),
        "backend": {"library": "rtmlib", "model": args.format,
                    "mode": args.mode, "device": args.device},
        "fps_source": "manifest ffprobe",
        "fps": fps,
        "timestamp_source": "cv2.CAP_PROP_POS_MSEC (decoder PTS)",
        "frames_in_video": total,
        "frames_processed": len(frames),
        "window": {
            "start_frame": start,
            "end_frame": limit,
            "is_full_clip": start == 0 and limit >= total,
            "_note": "a partial window is a development subset, not a measurement "
                     "of the whole clip; session aggregates must not treat it as one",
        },
        "stride": args.stride,
        "seconds_elapsed": round(elapsed, 1),
        "seconds_per_frame": round(elapsed / max(1, n_inferred), 4),
        "tracks": {str(k): v for k, v in sorted(counts.items())},
        "track_swing_energy": {str(k): round(v, 2) for k, v in sorted(energy.items())},
        "primary_track_id": primary,
        "primary_track_frames": n_primary,
        "required_joint_coverage_on_primary": coverage,
        "min_required_coverage": min(coverage.values()) if coverage else None,
        "implausible_jump_filter": jump_report,
        "annotated_video": "annotated.mp4" if args.annotate else None,
    }
    (dest / "pose_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description="the pose stage — RTMPose extraction to production schema")
    ap.add_argument("--manifest", default=str(OUT / "manifest.json"))
    ap.add_argument("--mapping", default=str(CONFIG / "rtmpose_to_tennis_schema.json"))
    ap.add_argument("--clip", action="append", default=[], help="clip_id (repeatable)")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--format", default="coco_wholebody_133",
                    choices=["coco_wholebody_133", "coco_17"])
    ap.add_argument("--mode", default="balanced", choices=["performance", "balanced", "lightweight"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--stride", type=int, default=1, help="process every Nth frame")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--start-frame", type=int, default=0,
                    help="skip to this frame first, so a subset covers real strokes "
                         "rather than the walk-up at the start of a clip")
    ap.add_argument("--annotate", action="store_true", help="write annotated.mp4")
    ap.add_argument("--max-body-lengths-per-s", type=float, default=12.0,
                    help="kinematic ceiling for the implausible-jump filter "
                         "(elite wrist peaks near 8-10; 12 rejects only artefacts)")
    ap.add_argument("--progress", type=int, default=50, help="print every N frames")
    args = ap.parse_args()

    spec = load_mapping(args.mapping, args.format)
    cov = verify_downstream_coverage(spec)
    print(f"tennisstroke.pose - 2D keypoint extraction — format={args.format}")
    print(f"  downstream joints: {len(cov['ok'])} ok, {len(cov['missing'])} missing")
    if cov["missing"]:
        # Hard stop: a downstream metric would read a joint that never exists.
        print(f"  ABORT: format cannot supply {cov['missing']}", file=sys.stderr)
        return 1
    print(f"  approximated: {cov['approximated']}")
    print(f"  unavailable (omitted, never faked): {cov['unavailable']}")

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    by_id = {c["clip_id"]: c for c in manifest["clips"] if "error" not in c}
    if args.all:
        clips = list(by_id.values())
    elif args.clip:
        missing = [c for c in args.clip if c not in by_id]
        if missing:
            print(f"  ERROR: unknown clip_id(s) {missing}", file=sys.stderr)
            return 1
        clips = [by_id[c] for c in args.clip]
    else:
        print("  ERROR: pass --clip <id> or --all", file=sys.stderr)
        return 1

    from rtmlib import Body, Wholebody
    Model = Wholebody if args.format == "coco_wholebody_133" else Body
    print(f"  loading {Model.__name__} ({args.mode}, {args.device}) ...", flush=True)
    t = time.time()
    model = Model(mode=args.mode, backend="onnxruntime", device=args.device)
    print(f"  model ready in {time.time() - t:.1f}s\n")

    results = []
    for i, clip in enumerate(clips, 1):
        print(f"  [{i}/{len(clips)}] {clip['clip_id']}  "
              f"({clip.get('view_class')}, {clip.get('subject_display_name')}, "
              f"{clip.get('n_frames_declared')} frames)", flush=True)
        r = extract_clip(clip, spec, args, model)
        results.append(r)
        if "error" in r:
            print(f"      ERROR: {r['error']}")
            continue
        print(f"      -> {r['frames_processed']} frames in {r['seconds_elapsed']}s "
              f"({r['seconds_per_frame']}s/frame), tracks={list(r['tracks'])}, "
              f"primary=id{r['primary_track_id']}, "
              f"min joint coverage={r['min_required_coverage']}")
        jr = r.get("implausible_jump_filter") or {}
        if jr:
            hit = {j: c for j, c in jr["flagged_counts"].items() if c}
            print(f"      implausible-jump filter: "
                  f"{sum(jr['flagged_counts'].values())} keypoint(s) flagged"
                  + (f" {hit}" if hit else " (none)"))
        print(f"      wrote data/outputs/{clip['clip_id']}/"
              f"{{joints.json, joints_extras.json, pose_meta.json"
              f"{', annotated.mp4' if args.annotate else ''}}}", flush=True)

    ok = [r for r in results if "error" not in r]
    print(f"\npose done: {len(ok)}/{len(results)} clip(s)")
    if ok:
        print(f"  total frames {sum(r['frames_processed'] for r in ok)}, "
              f"{sum(r['seconds_elapsed'] for r in ok):.1f}s elapsed")
    return 0 if len(ok) == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
