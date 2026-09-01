#!/usr/bin/env python3
"""
tennisstroke.classify - stroke detection and phase segmentation.

Reads the pose output written by tennisstroke.pose (``data/outputs/<clip_id>/joints.json``) and
produces, per clip:

  strokes.json        detected strokes, each with 4-phase segmentation and a
                      contact_frame, in the shape of the Hawk-Eye stroke records
                      (start_frame / contact_frame / end_frame)
  phases.json         per-frame phase label for the subject, for the dashboard
                      timeline and for the metrics stage to window its metrics on
  stroke_meta.json    what was measured, what was rejected and why, plus the
                      accuracy of motion-based classification against the
                      held-out filename labels

Design decisions that matter, and why:

* Stroke type is classified from **motion only**. The Spanish filenames
  (Derecha / Reves / Saques) are held out and used solely to score the
  classifier - a commercial pipeline's own overview lists filename-based classification as a bug
  it had to fix.
* Speeds are in **body lengths per second**, normalised by the subject's own
  bbox diagonal, so one threshold is valid at any resolution or camera distance.
* Peaks are rejected when the pose stage marked the dominant wrist ``implausible_jump``
  nearby, so a detection teleport cannot manufacture a phantom stroke.
* The swinging person is re-confirmed **inside every stroke window**, not once
  per clip, so a hitting partner who also swings - or a tracker ID swap - is
  caught per stroke instead of being blended into the subject's numbers.
* Every threshold comes from ``config/thresholds.json``. Nothing is
  hardcoded here, matching the production stroke_labeler's contract.

Usage
-----
    python -m tennisstroke.classify --all
    python -m tennisstroke.classify --clip my_video --verbose
"""
from __future__ import annotations

import argparse
import json
import os
import math
import sys
import time
from pathlib import Path

import numpy as np

from . import spike as wrist_spike  # noqa: E402

# WORKDIR IS AN ENV OVERRIDE so this package is not tied to a checkout layout.
# Set TENNISSTROKE_WORKDIR to put data/outputs and models wherever the caller wants.
ROOT = Path(os.environ.get("TENNISSTROKE_WORKDIR")
            or Path(__file__).resolve().parents[1]).resolve()
CONFIG = ROOT / "config"
OUT = ROOT / "data" / "outputs"

PHASE_NONE = "none"
PHASE_WIND_UP = "wind_up"
PHASE_CONTACT = "contact"
PHASE_FOLLOW = "follow_through"


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def kp(person: dict, name: str, require_visible: bool = True):
    """Pixel position of a keypoint, or None when absent/invisible.

    ``visible`` is False both for low confidence and for keypoints the pose stage flagged as
    implausible jumps, so honouring it here inherits the spike filter.
    """
    k = person.get("keypoints", {}).get(name)
    if k is None:
        return None
    if require_visible and not k.get("visible", False):
        return None
    return (float(k["x_px"]), float(k["y_px"]))


def jump_flagged(person: dict, name: str) -> bool:
    k = person.get("keypoints", {}).get(name)
    return bool(k and k.get("implausible_jump", False))


def bbox_diag(person: dict) -> float | None:
    b = person.get("bbox")
    if not b or len(b) < 4:
        return None
    w, h = float(b[2]) - float(b[0]), float(b[3]) - float(b[1])
    if w <= 0 or h <= 0:
        return None
    return math.hypot(w, h)


def mid(a, b):
    if a is None or b is None:
        return None
    return ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)


def nanpct(values, q: float, default=None):
    arr = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    if arr.size == 0:
        return default
    return float(np.percentile(arr, q))


def nanmed(values, default=None):
    return nanpct(values, 50.0, default)


# --------------------------------------------------------------------------
# per-track series
# --------------------------------------------------------------------------
class TrackSeries:
    """Time series for one tracked person, indexed by position in the frame list.

    Gaps (frames where the track is missing, or a joint is invisible) stay as
    None. Nothing is interpolated: an invented position would become an
    invented velocity, which is the exact failure this pipeline filters for.
    """

    def __init__(self, track_id: int, n: int):
        self.track_id = track_id
        self.n = n
        self.present = [False] * n
        self.pos: dict[str, list] = {}
        self.diag: list = [None] * n
        self.jump: dict[str, list] = {}

    def joint(self, name: str) -> list:
        if name not in self.pos:
            self.pos[name] = [None] * self.n
        return self.pos[name]

    def jumps(self, name: str) -> list:
        if name not in self.jump:
            self.jump[name] = [False] * self.n
        return self.jump[name]


JOINTS_TRACKED = (
    "nose", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
)


def build_tracks(frames: list[dict]) -> dict[int, TrackSeries]:
    n = len(frames)
    tracks: dict[int, TrackSeries] = {}
    for i, fr in enumerate(frames):
        for p in fr.get("persons", []):
            tid = int(p["track_id"])
            ts = tracks.setdefault(tid, TrackSeries(tid, n))
            ts.present[i] = True
            ts.diag[i] = bbox_diag(p)
            for name in JOINTS_TRACKED:
                ts.joint(name)[i] = kp(p, name)
                if jump_flagged(p, name):
                    ts.jumps(name)[i] = True
    return tracks


RACKET_JOINT = "_racket"


def load_equipment(clip_dir) -> dict:
    """the equipment stage's ball and racket boxes for this clip, parsed once and used by two different rules.

    THE BALL AND THE RACKET ARE KEPT SEPARATE BECAUSE THEIR COVERAGE IS NOT COMPARABLE. On
    the 60 fps reference clip the equipment stage found the racket on 3938 of 3944 window frames (99.8%, median confidence 0.85) and
    the ball on 428 (10.9%). Calling both "equipment tracking" and treating them alike would let the
    ball's coverage borrow the racket's credibility. The racket is good enough to decide every
    stroke's side; the ball is good enough only to answer, on the frames where it exists, "is there a
    round thing at the strings here".

    ONLY OBSERVED BALLS ARE RETURNED. Rows carry state detected / predicted / none, and predicted is
    the tracker's own extrapolation across a gap. A predicted ball at the strings would be the
    tracker agreeing with itself about a frame it never saw, which is precisely the self-confirmation
    that putting contact on the ball is meant to replace.

    THE BALL IS NOT USED FOR DEPTH OR SPEED ANYWHERE, and the equipment stage's own sidecar is why: its gravity check
    reports implied_g = 4.52 m/s^2 against a true 9.81 on its longest airborne run, a factor of 2.2
    out. Either the depth is wrong or that run is not a free-flying ball. Same-frame image-plane
    proximity does not depend on either being right.
    """
    p = clip_dir / "ball_track.json"
    if not p.exists():
        return {"available": False, "reason": "no ball_track.json - the equipment stage has not run on this clip",
                "ball": {}, "racket": {}}
    doc = load_json(p)
    ball, racket = {}, {}
    for r in doc.get("frames") or []:
        f = int(r["f"])
        b = r.get("ball")
        if b and b.get("cx") is not None and b.get("state") == "detected":
            ball[f] = (float(b["cx"]), float(b["cy"]), float(b.get("r") or 0.0))
        k = r.get("racket")
        if k and k.get("cx") is not None:
            racket[f] = (float(k["cx"]), float(k["cy"]), float(k.get("w") or 0.0),
                         float(k.get("h") or 0.0), float(k.get("conf") or 0.0))
    return {"available": True, "ball": ball, "racket": racket,
            "detector": (doc.get("detector") or {}).get("model"),
            "frames_in_track": len(doc.get("frames") or []),
            "frames_with_racket": len(racket),
            "frames_with_observed_ball": len(ball),
            "_ball_is": "detected only; predicted rows are discarded, see load_equipment"}


def ball_racket_gap_px(ball: tuple, rk: tuple) -> float:
    """Distance in pixels from the ball centre to the racket box, 0 if the centre is inside it.

    Box distance rather than centre-to-centre because the racket box is long and thin and its
    centre sits in the shaft: a ball on the strings is a long way from the box CENTRE and no
    distance at all from the box. Centre-to-centre would make a genuine strike look like a miss
    and would do it worst on exactly the strokes where the racket is most side-on.
    """
    bx, by = ball[0], ball[1]
    cx, cy, w, h, _c = rk
    dx = max(abs(bx - cx) - w / 2.0, 0.0)
    dy = max(abs(by - cy) - h / 2.0, 0.0)
    return math.hypot(dx, dy)


def refine_contact_on_ball(seg: dict, frames: list[dict], equip: dict,
                           cfg: dict, fps: float) -> tuple[int, str, dict]:
    """Move a groundstroke's contact frame to where the ball is actually at the racket.

    WHY THE SPEED PEAK IS NOT THE STRIKE. contact_frame has been the dominant-wrist speed peak,
    which is a fact about the HAND. What "contact" means is the frame where the ball meets the
    strings, which is a fact about the RACKET and the BALL. On the 60 fps reference clip the two are not the same
    frame: of the 9 groundstrokes with an observed ball within +/-12 frames of the peak, 8 put the
    ball within 30 px of the racket box - at a frame a median of 5 frames away from the peak, up to
    8, with 6 of the 8 more than 2 frames off. At 60 fps 5 frames is 83 ms, which is the difference
    between a frame with the ball on the strings and a frame with the racket already past it. The
    user reported exactly this from watching the crops, and the measurement agrees.

    WHERE THE BALL IS NOT VISIBLE, NOTHING MOVES. The ball is observed near only a minority of
    contacts, and relocating the rest to some frame chosen without a ball in it would be the same
    guess wearing the word "ball". Those strokes keep the speed peak and say so in
    contact_frame_source, so the two populations are never confused on a dashboard.

    THE GATE IS RELATIVE TO THE RACKET BOX, NOT AN ABSOLUTE PIXEL COUNT. A fixed 30 px means one
    thing at 1080p and another at 4K, and this pipeline has already been bitten once by a
    resolution assumption (the manifest said 3840x2160 for a file that decodes 1920x1080). The
    threshold is a fraction of the racket box diagonal, which scales with the player's apparent
    size as well as with the frame; on this clip the box runs about 69x81 px, so the configured
    fraction lands at roughly the 30 px the measurement was made with.

    Returns (frame_position, source_string, evidence) where evidence is published on the stroke.
    """
    cl = cfg["classification"]
    ball, racket = equip.get("ball") or {}, equip.get("racket") or {}
    ev: dict = {"searched": False}
    if not ball or not racket:
        return seg["contact"], "dominant_wrist_speed_peak", {
            **ev, "_why": "no observed ball or no racket for this clip, so racket-on-ball "
                          "cannot be tested and the speed peak stands"}
    idx_of = {int(fr["frame_idx"]): i for i, fr in enumerate(frames)}
    peak = seg["contact"]
    search = int(round(float(cl["contact_on_ball_search_s"]) * fps))
    lo, hi = max(0, peak - search), min(len(frames) - 1, peak + search)

    cands = []
    for i in range(lo, hi + 1):
        f = int(frames[i]["frame_idx"])
        if f not in ball or f not in racket:
            continue
        rk = racket[f]
        diag = math.hypot(rk[2], rk[3])
        if diag <= 0:
            continue
        gap = ball_racket_gap_px(ball[f], rk)
        cands.append({"i": i, "f": f, "gap_px": round(gap, 1),
                      "gap_frac_of_racket_box": round(gap / diag, 3)})
    ev = {"searched": True, "search_frames": search,
          "frames_with_ball_and_racket_near_peak": len(cands),
          "speed_peak_frame": int(frames[peak]["frame_idx"])}
    if not cands:
        return peak, "dominant_wrist_speed_peak", {
            **ev, "_why": "the ball was not detected on any frame near this stroke, so there is "
                          "nothing to put contact on. Not moved"}

    max_frac = float(cl["contact_on_ball_max_gap_frac_of_racket_box"])
    eligible = [c for c in cands if c["gap_frac_of_racket_box"] <= max_frac]
    nearest = min(cands, key=lambda c: c["gap_frac_of_racket_box"])
    ev.update({"closest_ball_frame": nearest["f"], "closest_gap_px": nearest["gap_px"],
               "closest_gap_frac_of_racket_box": nearest["gap_frac_of_racket_box"],
               "max_gap_frac_allowed": max_frac,
               "frames_at_the_racket": len(eligible),
               "frames_at_zero_gap": sum(1 for c in cands if c["gap_px"] <= 0.0)})
    if not eligible:
        return peak, "dominant_wrist_speed_peak", {
            **ev, "_why": f"the closest the ball got to the racket box near this stroke was "
                          f"{nearest['gap_px']:.0f} px "
                          f"({nearest['gap_frac_of_racket_box']:.2f} of the box diagonal), past "
                          f"the {max_frac} gate - a ball in shot somewhere near the player is not "
                          "a ball on the strings. Not moved"}

    # ---- THE STRIKE IS WHERE THE BALL TURNS ROUND, NOT WHERE IT IS NEAREST -------------------
    #
    # PROXIMITY CANNOT LOCALISE THE IMPACT AND THE MEASUREMENT SAYS SO. The racket box is 100-160 px
    # across and the ball crosses it over several frames, so the gap pins to exactly 0.0 px for a RUN
    # of frames: 5 on s002, 8 on s007, 9 on s008 (the calibration harness). Every frame in such a run is
    # equally "the ball at the racket", so whatever breaks the tie is what actually chooses contact.
    # The first version broke it toward the wrist speed peak - which would have made this rule
    # re-derive the very frame it was written to replace, and on s002/s007/s008 it silently did.
    #
    # THE REVERSAL IS A SINGLE FRAME. A struck ball comes in one way and leaves the other, so the
    # sign of the dot product of consecutive step vectors flips exactly once, at impact. The frame
    # this flags is the APEX of the ball's path - the last frame on which it is still arriving, with
    # the step INTO it toward the racket and the step OUT of it away again:
    #     s002  in +6,+13  out -28,-16   -> f381
    #     s003  in +7,-2   out -26,-14   -> f573   (the wrist speed peak was 7 frames earlier, f566)
    #     s004  in +0,+2   out -40,-26   -> f777   (speed peak f773; the +0,+2 step IS the
    #                                               compression, the ball almost stationary against
    #                                               the strings)
    #     s008  in +1,-2   out -47,-18   -> f1397
    # The true impact lies BETWEEN this frame and the next and cannot be resolved more finely than
    # that at 60 fps - one frame is 16.7 ms and racket-ball contact lasts about 4 ms. The apex is the
    # right side of that pair to name, because it is the last frame on which the ball is still
    # touching the strings rather than already leaving them. This is the physics of the strike rather
    # than a distance threshold, and it resolves inside a run of tied zeros - which is exactly what
    # proximity cannot do.
    #
    # WEIGHTED BY HOW MUCH MOTION REVERSED, because the sign test alone is not enough: a ball that
    # has barely moved between two frames can flip sign on ordinary detector jitter. Scoring by
    # |step in| + |step out| makes a real reversal outrank a jitter reversal - s008's f1397 scores
    # 52 px of turned-round motion - without needing a magnitude threshold tuned on this clip.
    #
    # WHERE THERE IS NO REVERSAL, THE GAP DECIDES AND SAYS SO. s007's ball is detected erratically
    # through its own contact (f1211 missing, then a 200 px jump), so no clean reversal exists there
    # and the nearest-frame rule stands, with contact_frame_source recording which of the two
    # applied. A rule that reported the reversal it did not find would be worse than the gap.
    ok = {c["i"] for c in eligible}
    rev = []
    for c in eligible:
        i = c["i"]
        f_prev, f_next = int(frames[i - 1]["frame_idx"]) if i > 0 else None, \
            int(frames[i + 1]["frame_idx"]) if i + 1 < len(frames) else None
        if f_prev is None or f_next is None or f_prev not in ball or f_next not in ball:
            continue
        p0, p1, p2 = ball[f_prev], ball[c["f"]], ball[f_next]
        vin = (p1[0] - p0[0], p1[1] - p0[1])
        vout = (p2[0] - p1[0], p2[1] - p1[1])
        if vin[0] * vout[0] + vin[1] * vout[1] >= 0:
            continue          # still travelling the same way: not the strike
        rev.append({**c, "reversal_px": round(math.hypot(*vin) + math.hypot(*vout), 1)})

    if rev:
        best = max(rev, key=lambda c: c["reversal_px"])
        src, why = "ball_reverses_at_racket", (
            f"the ball is at the racket box ({best['gap_px']:.0f} px, "
            f"{best['gap_frac_of_racket_box']:.2f} of its diagonal) AND its direction of travel "
            f"reverses at frame {best['f']} - {best['reversal_px']:.0f} px of motion turned round - "
            f"which is the strike. {abs(best['i'] - peak)} frame(s) from the wrist speed peak")
        ev["reversal_candidates"] = len(rev)
        ev["reversal_px"] = best["reversal_px"]
    else:
        best = min(eligible, key=lambda c: (c["gap_frac_of_racket_box"], abs(c["i"] - peak)))
        src, why = "ball_at_racket_face_no_reversal", (
            f"the ball reaches the racket box ({best['gap_px']:.0f} px, "
            f"{best['gap_frac_of_racket_box']:.2f} of its diagonal) at frame {best['f']} but is not "
            "detected on consecutive frames through the strike, so its direction reversal cannot be "
            f"seen and the nearest frame is used instead. {len(ok)} frame(s) qualified on distance")
        ev["reversal_candidates"] = 0
    ev.update({"shift_frames": best["i"] - peak, "chosen_ball_frame": best["f"]})
    return best["i"], src, {**ev, "_why": why}


def attach_racket(tracks: dict, frames: list[dict], equip: dict) -> dict:
    """Load the equipment stage's racket box centre into every track as the pseudo-joint ``_racket``.

    WHY A PSEUDO-JOINT AND NOT A NEW CODE PATH. lateral_offset() already computes "signed offset of
    a point from the body midline on the player's own shoulder axis, in trunk lengths", which is
    exactly the question being asked of the racket. Loading the racket into the same indexed series
    the joints live in means the racket's side and the wrist's side are computed by the SAME
    function from different inputs, so a disagreement between them is a fact about the two inputs
    rather than about two implementations that might differ in a sign or a normalisation. A separate
    racket-specific version of that arithmetic is where a flipped axis would hide.

    WHAT IS AND IS NOT MEASURED HERE. the equipment stage gives one racket box per frame - the highest-confidence
    detection - and this takes its CENTRE. The centre of a box around the whole racket sits between
    the grip in the hand and the head, so it is not the racket head: it is a point displaced from
    the wrist toward the head by roughly half the racket's projected length. That makes it a
    CONSERVATIVE version of the cue, biased back toward the wrist, which is the right direction for
    the bias to run - it means agreement with the wrist is uninformative and disagreement is
    meaningful, never the reverse.

    ONE BOX PER FRAME IS ALSO A LIMIT WORTH NAMING: with two people in shot, the highest-confidence
    racket may belong to the other player. The primary track's own bbox is therefore required to
    contain the racket centre before it is accepted, so a coach's racket across the court cannot
    become this player's swing. Frames failing that stay None, and nothing is interpolated.
    """
    if not equip.get("available"):
        return {"available": False, "reason": equip.get("reason", "no equipment track")}
    box = equip.get("racket") or {}
    idx_of = {int(fr["frame_idx"]): i for i, fr in enumerate(frames)}
    n_set = n_out = 0
    for ts in tracks.values():
        series = ts.joint(RACKET_JOINT)
        for f, (cx, cy, _w, _h, _c) in box.items():
            i = idx_of.get(f)
            if i is None or not ts.present[i]:
                continue
            # THE RACKET MUST BE ON THIS PERSON. Checked against the pose bbox for this track on
            # this frame, padded, because a racket held out at arm's length legitimately sits just
            # outside a tight person box while another player's racket does not.
            fr = frames[i]
            pb = next((q.get("bbox") for q in (fr.get("persons") or [])
                       if int(q.get("track_id", -1)) == ts.track_id), None)
            if pb:
                pw, ph = (pb[2] - pb[0]), (pb[3] - pb[1])
                if not (pb[0] - 0.5 * pw <= cx <= pb[2] + 0.5 * pw
                        and pb[1] - 0.5 * ph <= cy <= pb[3] + 0.5 * ph):
                    n_out += 1
                    continue
            series[i] = (cx, cy)
            n_set += 1
    return {"available": True, "source": "equipment.racket_box_centre",
            "frames_with_racket": len(box), "assignments": n_set,
            "rejected_outside_person_bbox": n_out,
            "detector": equip.get("detector"),
            "_is": ("the CENTRE of the detected racket box, which lies between the grip and the "
                    "head - not the racket head. Displaced from the wrist toward the head by "
                    "about half the racket's projected length, so it is a conservative version "
                    "of the racket cue")}


def suspect_plateau(jumps: list, series: list, diag: list, max_span: int = 8) -> list:
    """Extend the pose stage's jump flags across the *plateau* between an out-and-back jump.

    the pose stage flags a keypoint when consecutive-frame displacement is impossible, which
    catches the transitions into and out of a teleport but not the frames in
    between: a wrist that jumps away and holds the wrong position for 3 frames
    gets flagged on entry and exit only, leaving the middle frames marked
    visible at a wrong location. Verified on clip C (serve set) f130-134 (wrist to
    y=721 while the torso was static at nose_y=809, confidence flat at 0.44).

    Any run of frames bracketed by two jump flags within ``max_span``, whose
    positions sit far from the pre-jump position, is marked suspect as well.
    """
    n = len(jumps)
    suspect = list(jumps)
    flagged = [i for i, j in enumerate(jumps) if j]
    for a, b in zip(flagged, flagged[1:]):
        if not (1 < b - a <= max_span):
            continue
        before = next((series[j] for j in range(a - 1, -1, -1) if series[j] is not None), None)
        after = next((series[j] for j in range(b + 1, n) if series[j] is not None), None)
        ref = before or after
        if ref is None:
            continue
        scale = next((d for d in (diag[a], diag[b]) if d), None)
        if not scale:
            continue
        for j in range(a + 1, b):
            p = series[j]
            if p is not None and math.hypot(p[0] - ref[0], p[1] - ref[1]) / scale > 0.15:
                suspect[j] = True
    return suspect


def speed_series(series: list, diag: list, dt_s: list, smooth_w: int,
                 suspect: list | None = None) -> list:
    """Speed in body-lengths/s between consecutive *available* samples.

    Frames where either endpoint is missing - or is marked suspect - yield None
    rather than a value bridged across the gap. Excluding spikes *here* rather
    than smoothing them away afterwards is what lets the smoothing window stay
    narrow: a median filter wide enough to erase a 3-frame teleport also erases
    the genuine 1-2 frame contact peak it is meant to measure (measured on
    clip C (serve set): a 5-frame median cut the true peak from 9.37 to 4.84 bl/s).
    """
    n = len(series)
    raw: list = [None] * n
    for i in range(1, n):
        a, b = series[i - 1], series[i]
        d, dt = diag[i], dt_s[i]
        if a is None or b is None or not d or not dt or dt <= 0:
            continue
        if suspect and (suspect[i] or suspect[i - 1]):
            continue
        raw[i] = math.hypot(b[0] - a[0], b[1] - a[1]) / d / dt
    if smooth_w <= 1:
        return raw
    half = smooth_w // 2
    out: list = [None] * n
    for i in range(n):
        window = [raw[j] for j in range(max(0, i - half), min(n, i + half + 1))
                  if raw[j] is not None]
        if window:
            out[i] = float(np.median(window))
    return out


# --------------------------------------------------------------------------
# body geometry
# --------------------------------------------------------------------------
def trunk_length(ts: TrackSeries, i: int) -> float | None:
    ms = mid(ts.joint("left_shoulder")[i], ts.joint("right_shoulder")[i])
    mh = mid(ts.joint("left_hip")[i], ts.joint("right_hip")[i])
    if ms is None or mh is None:
        return None
    d = math.hypot(ms[0] - mh[0], ms[1] - mh[1])
    return d if d > 1e-6 else None


def clip_facing_sign(ts: TrackSeries) -> tuple[float, float]:
    """Per-clip sign of (right_shoulder.x - left_shoulder.x), and its stability.

    In a near-perfect side-on view the shoulders overlap, so this cue is weak in
    any single frame - but it is a *bias*, not noise, so the median over a whole
    clip recovers which way the player faces. Returns (sign, agreement fraction)
    where agreement is how often individual frames matched the clip sign; that
    fraction becomes the confidence on every forehand/backhand call.
    """
    diffs = []
    for i in range(ts.n):
        rs, ls = ts.joint("right_shoulder")[i], ts.joint("left_shoulder")[i]
        if rs is None or ls is None:
            continue
        t = trunk_length(ts, i)
        if not t:
            continue
        diffs.append((rs[0] - ls[0]) / t)
    if not diffs:
        return 0.0, 0.0
    med = float(np.median(diffs))
    sign = 1.0 if med > 0 else -1.0
    agree = sum(1 for d in diffs if (d > 0) == (med > 0)) / len(diffs)
    return sign, float(agree)


def lateral_offset(ts: TrackSeries, i: int, joint: str, dom_side: str,
                   facing_sign: float, sep_gate: float) -> tuple[float | None, str]:
    """Signed lateral offset of ``joint`` from the body midline, in trunk lengths.

    Positive = on the player's dominant side. Uses the per-frame shoulder axis
    when the shoulders are separated enough to define a direction, otherwise the
    clip-level facing sign applied to image x.
    """
    w = ts.joint(joint)[i]
    rs, ls = ts.joint("right_shoulder")[i], ts.joint("left_shoulder")[i]
    if w is None or rs is None or ls is None:
        return None, "unavailable"
    t = trunk_length(ts, i)
    if not t:
        return None, "unavailable"
    centre = mid(rs, ls)
    dom_shoulder, off_shoulder = (rs, ls) if dom_side == "right" else (ls, rs)
    ax, ay = dom_shoulder[0] - off_shoulder[0], dom_shoulder[1] - off_shoulder[1]
    sep = math.hypot(ax, ay) / t
    if sep >= sep_gate:
        return ((w[0] - centre[0]) * ax + (w[1] - centre[1]) * ay) / (math.hypot(ax, ay) * t), \
            "per_frame_shoulder_axis"
    if facing_sign == 0.0:
        return None, "lateral_axis_degenerate"
    dom_x = facing_sign if dom_side == "right" else -facing_sign
    return (w[0] - centre[0]) * dom_x / t, "clip_facing_sign"


# --------------------------------------------------------------------------
# metric scale (Winter 2009)
# --------------------------------------------------------------------------
def estimate_px_per_m(ts: TrackSeries, stature_m: float, anthro: dict,
                      pct: float) -> tuple[float | None, dict]:
    """px-per-metre from body-segment pixel lengths vs Winter (2009) fractions.

    A monocular segment can appear shorter than it is (foreshortening) but never
    longer, so a high percentile of its observed pixel length approximates the
    un-foreshortened length. The median across segments is the estimate.
    """
    per_segment = {}
    for name, spec in anthro.get("segments", {}).items():
        a, b = spec["a"], spec["b"]
        lens = []
        for i in range(ts.n):
            pa, pb = ts.joint(a)[i], ts.joint(b)[i]
            if pa is None or pb is None:
                continue
            lens.append(math.hypot(pa[0] - pb[0], pa[1] - pb[1]))
        if len(lens) < 10:
            continue
        px = nanpct(lens, pct)
        metres = float(spec["fraction_of_stature"]) * stature_m
        if px and metres > 0:
            per_segment[name] = round(px / metres, 2)
    if not per_segment:
        return None, {"per_segment_px_per_m": {}, "n_segments": 0}
    vals = list(per_segment.values())
    est = float(np.median(vals))
    spread = (max(vals) - min(vals)) / est if est else None
    return est, {
        "per_segment_px_per_m": per_segment,
        "n_segments": len(vals),
        "relative_spread": round(spread, 3) if spread else None,
        "method": "winter_2009_segment_fractions",
        "percentile": pct,
        "_note": "Disagreement between segments is the honest uncertainty of "
                 "monocular scale: each segment is foreshortened differently by "
                 "the camera angle.",
    }


# --------------------------------------------------------------------------
# peak detection
# --------------------------------------------------------------------------
def travel_ratio(wrist: list, i: int, half: int = 3) -> float | None:
    """Net wrist displacement over a window, divided by the largest step in it.

    The discriminator between a real swing and a pose teleport, on trajectory
    rather than duration. A wrist accelerating through contact keeps travelling,
    so net displacement over +/-3 frames is several times the biggest single
    step. A keypoint that jumps out and snaps back has net displacement no
    larger than the step itself.

    This replaced full-width-at-half-maximum, which was rejecting genuine
    strikes: FWHM measures width at half the peak's OWN height, so the faster a
    real strike is the higher the threshold it must clear, and the fastest
    swings measure narrowest. clip B (backhand set)'s backhand at f281 (8.71
    body-lengths/s, FWHM 0.033 s) was rejected that way, and the stroke fell
    back to the takeback peak at f267 - racket still behind the head.

    Measured on 16 peaks labelled by eye from rendered frame strips: genuine
    strikes 2.01-5.15, pose artefacts 0.39-1.16, empty gap between them.
    """
    pts = []
    for f in range(i - half, i + half + 1):
        if 0 <= f < len(wrist) and wrist[f] is not None:
            pts.append(wrist[f])
    if len(pts) < 2 * half:
        return None
    steps = [math.hypot(pts[k + 1][0] - pts[k][0], pts[k + 1][1] - pts[k][1])
             for k in range(len(pts) - 1)]
    biggest = max(steps)
    if biggest < 1e-6:
        return None
    net = math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1])
    return net / biggest


def speed_over_baseline(wrist: list, i: int, baseline: int, dt_s: list,
                        diag: float) -> float | None:
    """Peak speed near frame ``i`` measured over a wider differencing baseline.

    Central difference over ``baseline`` frames instead of one. Localisation
    error stays constant while the true displacement grows with the baseline, so
    this suppresses jitter at the cost of blurring genuine peaks slightly. Used
    only as a cross-check on the single-frame reading, never as the headline.
    """
    h = max(1, baseline // 2)
    best = None
    for f in range(max(h, i - 4), min(len(wrist) - h, i + 5)):
        a, b = wrist[f - h], wrist[f + h]
        if a is None or b is None:
            continue
        span = sum(dt_s[j] for j in range(f - h + 1, f + h + 1)
                   if j < len(dt_s) and dt_s[j])
        if not span or not diag:
            continue
        v = math.hypot(b[0] - a[0], b[1] - a[1]) / diag / span
        if best is None or v > best:
            best = v
    return best


def detect_peaks(speed: list, fps: float, cfg: dict, jumps: list,
                 wrist: list | None = None) -> tuple[list, dict]:
    det = cfg["detection"]
    vals = [v for v in speed if v is not None]
    stats = {"n_speed_samples": len(vals)}
    if len(vals) < 10:
        return [], {**stats, "reason": "too few speed samples"}

    n = len(speed)
    refractory = max(1, int(round(det["refractory_s"] * fps)))

    # All local maxima first, then a gate calibrated on the *peak* distribution.
    #
    # A percentile of all frames is the wrong instrument: a rally clip is mostly
    # recovery and waiting, so p80 of every frame lands far below the stroke
    # band. Measured on clip A (forehand set) (a labelled forehand clip): real strokes
    # peak at 4.3-7.9 body-lengths/s while recovery motion never exceeds 2.0,
    # yet p80 of all frames was 1.28 - it would admit hundreds of non-strokes.
    # Calibrating against the clip's own demonstrated peak speed instead
    # separates those two populations at the gap between them, and the result
    # was insensitive to the exact fraction (0.45/0.50/0.55 all gave 6 strokes).
    cands = []
    for i in range(1, n - 1):
        v = speed[i]
        if v is None:
            continue
        left = next((speed[j] for j in range(i - 1, -1, -1) if speed[j] is not None), None)
        right = next((speed[j] for j in range(i + 1, n) if speed[j] is not None), None)
        if left is not None and v < left:
            continue
        if right is not None and v < right:
            continue
        cands.append((v, i))

    peak_vals = [v for v, _ in cands]
    if len(peak_vals) < 3:
        return [], {**stats, "reason": "too few candidate peaks"}
    ref_peak = nanpct(peak_vals, det["reference_peak_percentile"]) or 0.0
    gate_rel = float(det["gate_frac_of_reference_peak"]) * ref_peak
    gate = max(gate_rel, float(det["min_peak_speed_body_per_s"]))
    stats.update({
        "speed_gate_body_per_s": round(gate, 3),
        "reference_peak_body_per_s": round(ref_peak, 3),
        "gate_from_reference_peak": round(gate_rel, 3),
        "gate_floor_applied": gate_rel < det["min_peak_speed_body_per_s"],
        "_gate_floor_meaning": ("the clip's own fastest motion is slow enough that "
                                "the absolute floor decided the gate - typically a "
                                "clip with no full-speed stroke in the analysed window"
                                if gate_rel < det["min_peak_speed_body_per_s"] else
                                "gate set by the clip's own peak speed distribution"),
        "n_candidate_peaks": len(peak_vals),
        "median_speed_body_per_s": round(nanmed(vals) or 0.0, 3),
        "p95_speed_body_per_s": round(nanpct(vals, 95.0) or 0.0, 3),
    })
    cands = [(v, i) for v, i in cands if v >= gate]
    cands.sort(reverse=True)

    def peak_width_s(i: int) -> float:
        """Full width at half maximum of a speed peak, in seconds.

        The discriminator between a real swing and a residual pose artefact. A
        wrist accelerating to contact and decelerating after it takes >100 ms;
        a one-or-two-frame keypoint wobble produces the same peak *height* in
        33-50 ms, which no limb can do. Measured on clip A (forehand set) and
        clip C (serve set): real swings 67-167 ms, artefacts 17-50 ms - two
        populations with an empty gap between them.
        """
        half = (speed[i] or 0.0) / 2.0
        lo = i
        while lo > 0 and speed[lo - 1] is not None and speed[lo - 1] >= half:
            lo -= 1
        hi = i
        while hi < n - 1 and speed[hi + 1] is not None and speed[hi + 1] >= half:
            hi += 1
        return (hi - lo + 1) / fps

    rejected = {"refractory": 0, "prominence": 0, "implausible_jump": 0,
                "snap_back_trajectory": 0}
    min_width_s = float(det["min_peak_width_s"])
    min_ratio = float(det["min_travel_ratio"])
    widths: dict[int, float] = {}
    ratios: dict[int, float] = {}
    jump_win = int(det["reject_if_jump_within_frames"])
    chosen: list[int] = []
    for v, i in cands:
        if any(abs(i - c) < refractory for c in chosen):
            rejected["refractory"] += 1
            continue
        if any(jumps[j] for j in range(max(0, i - jump_win), min(n, i + jump_win + 1))):
            rejected["implausible_jump"] += 1
            continue
        # trajectory test: did the wrist travel, or jump out and snap back?
        if wrist is not None:
            tr = travel_ratio(wrist, i)
            if tr is not None:
                ratios[i] = round(tr, 2)
                if tr < min_ratio:
                    rejected["snap_back_trajectory"] += 1
                    continue
        widths[i] = peak_width_s(i)
        # prominence: the swing must rise out of a trough on at least one side
        need = v * float(det["min_prominence_frac"])
        lo_l = min((speed[j] for j in range(max(0, i - refractory), i)
                    if speed[j] is not None), default=None)
        lo_r = min((speed[j] for j in range(i + 1, min(n, i + refractory + 1))
                    if speed[j] is not None), default=None)
        lows = [x for x in (lo_l, lo_r) if x is not None]
        if lows and min(lows) > v - need:
            rejected["prominence"] += 1
            continue
        chosen.append(i)
        if len(chosen) >= int(det["max_strokes_per_clip"]):
            break
    stats["rejected_peaks"] = rejected
    stats["min_travel_ratio"] = min_ratio
    stats["travel_ratios"] = {str(i): ratios[i] for i in sorted(chosen) if i in ratios}
    # width is reported but no longer filters - it penalised the fastest strikes
    stats["min_peak_width_s_reported_only"] = min_width_s
    stats["peak_widths_s"] = {str(i): round(widths[i], 3) for i in sorted(chosen)}
    return sorted(chosen), stats


def segment_phases(speed: list, peak: int, fps: float, cfg: dict,
                   bounds: tuple[int, int]) -> dict:
    ps = cfg["phase_segmentation"]
    peak_v = speed[peak] or 0.0
    trough = peak_v * float(ps["trough_frac_of_peak"])
    lo_limit = max(bounds[0], peak - int(round(ps["max_wind_up_s"] * fps)))
    hi_limit = min(bounds[1], peak + int(round(ps["max_follow_through_s"] * fps)))

    start = peak
    for j in range(peak - 1, lo_limit - 1, -1):
        start = j
        if speed[j] is not None and speed[j] <= trough:
            break
    end = peak
    for j in range(peak + 1, hi_limit + 1):
        end = j
        if speed[j] is not None and speed[j] <= trough:
            break

    # Record whether the span was *measured* from the speed profile or *clamped*
    # to a floor. A clamped span carries no duration information, so downstream
    # rules that key on swing duration (volley) must not fire on one.
    clamped = False
    if peak - start < int(ps["min_wind_up_frames"]):
        start = max(lo_limit, peak - int(ps["min_wind_up_frames"]))
        clamped = True
    if end - peak < int(ps["min_follow_through_frames"]):
        end = min(hi_limit, peak + int(ps["min_follow_through_frames"]))
        clamped = True

    hw = int(ps["contact_half_width_frames"])
    return {
        "span_clamped_to_minimum": clamped,
        "start": start,
        "contact_start": max(start, peak - hw),
        "contact": peak,
        "contact_end": min(end, peak + hw),
        "end": end,
    }


# --------------------------------------------------------------------------
# classification
# --------------------------------------------------------------------------
def refine_overhead_contact(ts: TrackSeries, seg: dict, dom_side: str,
                            fps: float, cfg: dict) -> tuple[int, str]:
    """For an overhead action, move the contact frame to the highest reach.

    On a serve the dominant-wrist SPEED peak is not the strike: the arm is still
    accelerating at impact and reaches its greatest speed on the way down, so the
    speed peak lands after contact. Verified visually on clip C (serve set) - the
    racket was fully extended overhead with the player airborne at f1885-1895,
    while the speed peak sat at f1905 with the arm already dropping
    (a rendered frame strip).

    Racket-ball impact is closest to the instant the wrist is highest, so for
    overhead actions contact is taken as the minimum wrist y (highest point)
    within the swing window. Groundstrokes are left on the speed peak, where the
    wrist genuinely is fastest at contact.
    """
    lo = max(0, seg["start"] - int(round(float(cfg["classification"]["serve_contact_search_s"]) * fps)))
    hi = min(ts.n - 1, seg["end"])
    best, best_y = None, None
    for j in range(lo, hi + 1):
        w = ts.joint(f"{dom_side}_wrist")[j]
        if w is None:
            continue
        if best_y is None or w[1] < best_y:
            best, best_y = j, w[1]
    if best is None:
        return seg["contact"], "speed_peak (no wrist height available)"
    return best, "highest_dominant_wrist_reach (overhead action)"


def classify_stroke(ts: TrackSeries, seg: dict, dom_side: str, off_side: str,
                    facing_sign: float, facing_agree: float, fps: float,
                    cfg: dict, dom_speed: list, off_speed: list) -> dict:
    cl = cfg["classification"]
    sep_gate = float(cl["shoulder_separation_min_frac_of_trunk"])
    dom_wrist, off_wrist = f"{dom_side}_wrist", f"{off_side}_wrist"
    contact = seg["contact"]

    def above_head(joint: str, i: int, frac: float) -> bool | None:
        w, nose = ts.joint(joint)[i], ts.joint("nose")[i]
        t = trunk_length(ts, i)
        if w is None or nose is None or not t:
            return None
        return w[1] < nose[1] - frac * t  # image y grows downward

    cues: dict = {}
    # Overhead-ness is tested across the whole swing window, not only at the
    # speed peak. On a serve the speed peak falls after the strike with the arm
    # already dropping, so "above head at the peak frame" misses real serves:
    # measured on clip C (serve set) f1905, where the wrist was 0.13 trunk lengths
    # BELOW head height at the peak although the racket had been fully extended
    # overhead ten frames earlier.
    frac_head = float(cl["serve_wrist_above_head_frac_of_trunk"])
    overhead_frames = [j for j in range(seg["start"], seg["end"] + 1)
                       if above_head(dom_wrist, j, frac_head)]
    dom_high = len(overhead_frames) >= int(cl["serve_min_overhead_frames"])
    cues["dominant_wrist_above_head_at_contact"] = above_head(dom_wrist, contact, frac_head)
    cues["dominant_wrist_overhead_frames_in_swing"] = len(overhead_frames)

    look = int(round(float(cl["serve_toss_lookback_s"]) * fps))
    toss_frames = [j for j in range(max(0, seg["start"] - look), contact + 1)
                   if above_head(off_wrist, j, float(cl["serve_toss_arm_above_head_frac_of_trunk"]))]
    cues["toss_arm_raised_frames"] = len(toss_frames)

    lat_wind, lat_src = lateral_offset(ts, seg["start"], dom_wrist, dom_side,
                                       facing_sign, sep_gate)
    lat_contact, _ = lateral_offset(ts, contact, dom_wrist, dom_side,
                                    facing_sign, sep_gate)
    cues["lateral_at_wind_up"] = round(lat_wind, 3) if lat_wind is not None else None
    cues["lateral_at_contact"] = round(lat_contact, 3) if lat_contact is not None else None
    cues["lateral_axis_source"] = lat_src

    peak_v = dom_speed[contact] or 0.0
    swing_frames = seg["end"] - seg["start"]
    cues["peak_speed_body_per_s"] = round(peak_v, 3)
    cues["swing_frames"] = swing_frames

    # ---- BOTH HANDS ON THE RACKET, over the swing rather than at one frame ----
    #
    # WHY THIS IS MEASURED OVER THE TAKEBACK-TO-CONTACT INTERVAL AND NOT AT CONTACT. The old cue
    # was the wrist gap on the single contact frame, which is the most motion-blurred frame in the
    # swing - the same mistake that made the side call unreliable. But a grip is not a sweep: both
    # hands are on the handle from the takeback right through impact, so there are 15-120 samples
    # of a quantity that barely changes, and reading it off the worst one is indefensible. What is
    # reported is the FRACTION of the interval with the hands together, so a two-handed stroke
    # reads near 1.0, a one-handed stroke near 0.0, and a genuinely unclear stroke reads in the
    # middle instead of being rounded to a side.
    #
    # THE FOLLOW-THROUGH IS EXCLUDED ON PURPOSE. On a one-handed forehand the off arm swings across
    # the body to balance, which brings the wrists close after the ball has gone; including it
    # dragged s029 to 0.44 over the whole swing while the takeback-to-contact half reads 0.00.
    # The grip that matters is the one held while the ball is being struck.
    #
    # MEASURED, THEN TRUSTED - NOT ASSUMED. This threshold is not a taste call: on the 60 fps reference clip's 37
    # groundstrokes the fraction is strictly bimodal, 23 strokes at or below 0.40 and 14 at or
    # above 0.60, with NOTHING in between (the calibration harness). 0.5 therefore sits in an empty gap
    # rather than in a smear, so no stroke on this clip is decided by where exactly it is put. If a
    # future clip populates the middle, `two_handed_confident` goes False and the branch below
    # stands aside instead of guessing - which is the behaviour a threshold in a smear needs.
    gap_max = float(cl["two_handed_wrist_gap_max_frac_of_trunk"])
    gaps = []
    for j in range(seg["start"], contact + 1):
        dwj, owj = ts.joint(dom_wrist)[j], ts.joint(off_wrist)[j]
        tj = trunk_length(ts, j)
        if dwj and owj and tj:
            gaps.append(math.hypot(dwj[0] - owj[0], dwj[1] - owj[1]) / tj)
    two_frac = (sum(1 for g in gaps if g <= gap_max) / len(gaps)) if gaps else None

    gap = None
    dw, ow = ts.joint(dom_wrist)[contact], ts.joint(off_wrist)[contact]
    t = trunk_length(ts, contact)
    if dw and ow and t:
        gap = math.hypot(dw[0] - ow[0], dw[1] - ow[1]) / t
    off_v = off_speed[contact] or 0.0

    two_lo = float(cl["two_handed_frac_of_takeback_min"])
    two_hi = float(cl["one_handed_frac_of_takeback_max"])
    two_handed = bool(two_frac is not None and two_frac >= two_lo)
    # ENOUGH SAMPLES THAT ONE FRAME CANNOT DECIDE THE GRIP. The empty gap between the two measured
    # populations is 0.40-0.60, so a fraction has 0.10 of margin either side of the threshold. With
    # n samples a single mis-detected frame moves the fraction by 1/n, so it can only be prevented
    # from crossing into the gap when 1/n < 0.10, i.e. n >= 10. That is where the minimum comes
    # from - the width of the gap the thresholds sit in, not a taste call. s000 is measured over
    # FOUR frames, where one frame is a quarter of the answer, and it is also the only stroke on
    # this clip the requirement changes: s002 (6), s023 (7) and s022 (9) fall below it too but the
    # racket independently reads -0.71, -0.49 and -1.06 there, so they stay backhands regardless.
    min_n = int(cl["two_handed_min_frames_measured"])
    enough = bool(two_frac is not None and len(gaps) >= min_n)
    # Confident only OUTSIDE the empty gap the data showed AND with enough samples to be in it on
    # purpose. Inside the gap the fraction is not evidence of either grip and the caller must not
    # act on it.
    two_confident = bool(enough and (two_frac >= two_lo or two_frac <= two_hi))
    cues["wrist_gap_at_contact"] = round(gap, 3) if gap is not None else None
    cues["two_handed_frac_of_takeback"] = round(two_frac, 3) if two_frac is not None else None
    cues["two_handed_frames_measured"] = len(gaps)
    cues["two_handed"] = two_handed
    cues["two_handed_confident"] = two_confident
    cues["two_handed_enough_frames"] = enough
    cues["two_handed_min_frames_required"] = min_n
    cues["off_wrist_speed_frac_of_dominant"] = (round(off_v / peak_v, 3)
                                                if peak_v else None)
    cues["_two_handed_means"] = (
        "the fraction of the takeback-to-contact interval during which both wrists are within "
        f"{gap_max} trunk lengths of each other - i.e. how much of the swing into the ball was "
        "played with both hands on the racket. Not a reading at the contact frame")

    # THE SIDE OF THE BODY THE BALL IS STRUCK ON, measured over the contact window
    # rather than on the single peak frame.
    #
    # This is the quantity the classification rule is about, and it is not the same
    # quantity the previous version voted on. That version summed two cues - where
    # the hand was during the WIND-UP (lat_wind) and which way it TRAVELLED
    # (lat_contact - lat_wind) - and neither of those is which side of his body he
    # hit the ball on. A player who takes the racket back across his body and drives
    # it out to his right hits a forehand while lat_wind is negative; a player who
    # reaches to his left off a wide ball hits a backhand while travelling rightwards.
    # Both were being read backwards. Measured on the 60 fps reference clip, the wind-up cue and the
    # contact side disagree on 15 of the 34 groundstrokes.
    #
    # Averaged over the resolvable neighbourhood of contact for the same reason the
    # contact SPEED is a windowed statistic (config _contact_speed_note): the wrist is
    # most motion-blurred exactly at impact, so a single frame there is the least
    # reliable frame in the swing. Positive is the player's dominant side, from his
    # OWN shoulder axis - which is what makes the rule about his body and not about
    # the left and right of the video frame.
    lat_win, lat_n = [], 0
    for j in range(seg["contact_start"], seg["contact_end"] + 1):
        v, _s = lateral_offset(ts, j, dom_wrist, dom_side, facing_sign, sep_gate)
        if v is not None:
            lat_win.append(v)
            lat_n += 1
    lat_strike = float(np.median(lat_win)) if lat_win else lat_contact
    cues["lateral_at_strike"] = round(lat_strike, 3) if lat_strike is not None else None
    cues["lateral_at_strike_frames"] = lat_n
    cues["_lateral_at_strike_means"] = (
        "signed offset of the racket HAND from the body midline at the moment of "
        "impact, in trunk lengths, on the player's own shoulder axis: positive is his "
        "dominant side. Kept and published, but no longer the primary decider - see "
        "racket_lateral_at_strike, which measures the same thing on the racket")

    # ---- THE SAME OFFSET, MEASURED ON THE RACKET INSTEAD OF THE HAND ------
    #
    # THIS IS THE CUE THE RULE IS ACTUALLY ABOUT. The user's rule is which side of his body the BALL
    # is struck on. The ball is only detectable near 9 of 37 contacts on this clip, but the racket is
    # detected on 3938 of 3944 window frames at median confidence 0.85 - and the ball is struck by
    # the racket, roughly half a metre past the wrist. So the racket is the closest well-measured
    # proxy for the ball there is, and it is far better than the hand:
    #
    #   on the 7 strokes published as backhands the WRIST offset reads -0.003 to -0.32 - every one
    #   of them within a whisker of the midline, which is why the label flipped when the 5-frame
    #   window moved. The RACKET offset on the same windows reads -0.49 to -1.38. The same strokes,
    #   the same axis, the same median, a separation five times larger (the calibration harness).
    #
    # A wrist on the midline with the racket head out to his right IS a forehand, and the wrist
    # offset cannot see that. That is not a tuning improvement, it is the difference between
    # measuring the arm and measuring the implement that hits the ball.
    #
    # MEASURED OVER THE SAME WINDOW WITH THE SAME MEDIAN, deliberately, so this is a change of
    # INPUT and not a change of method. If the racket cue were also computed over a different
    # window or with a different statistic, a disagreement with the wrist could not be attributed
    # to the point being tracked.
    rk_win = []
    for j in range(seg["contact_start"], seg["contact_end"] + 1):
        v, _s = lateral_offset(ts, j, RACKET_JOINT, dom_side, facing_sign, sep_gate)
        if v is not None:
            rk_win.append(v)
    rk_strike = float(np.median(rk_win)) if rk_win else None
    cues["racket_lateral_at_strike"] = round(rk_strike, 3) if rk_strike is not None else None
    cues["racket_lateral_at_strike_frames"] = len(rk_win)
    cues["_racket_lateral_means"] = (
        "the same signed offset from the body midline, in trunk lengths, on the same shoulder "
        "axis and over the same contact window - but of the detected RACKET rather than the hand. "
        "Positive is the player's dominant side. This is the primary decider of forehand vs "
        "backhand when the racket is tracked, because the racket is what strikes the ball and it "
        "separates his strokes about five times more strongly than the wrist does")

    # ---- overhead: serve only --------------------------------------------
    #
    # SMASH IS NO LONGER AN OUTPUT TYPE. It was reported on 3 of that pipeline's strokes purely
    # because the wrist passed above head height with no toss arm raised, which is also
    # what a high forehand, a jumping shot and a wave of the racket look like. There is
    # no smash footage in this dataset to calibrate against, so every one of those
    # labels was a guess. Overhead contact WITHOUT a toss is now judged by the same
    # side-of-body rule as any other stroke rather than given a type of its own.
    #
    # The serve branch is untouched and still requires the toss arm: all 8 of the second subject's
    # serves classify through it at 0.85, so no serve depends on either removed branch.
    if dom_high and len(toss_frames) >= 3:
        # A SERVE HAS NO SIDE, and the key says so rather than being absent. The side-of-body rule
        # is never reached on this path - a serve is struck in front of the body and the sign of the
        # lateral offset means nothing there - so recording "not_applicable" is the difference
        # between "this stroke has no side" and "something failed to measure one".
        cues["side_offset_source"] = "not_applicable_serve"
        cues["side_offset_used"] = None
        return {"stroke_type": "serve", "confidence": 0.85, "two_handed": False,
                "evidence": "dominant wrist above head at contact and toss arm "
                            "raised above head during wind-up",
                "cues": cues}

    # ---- forehand or backhand, by which side of his body he hit it on ----
    #
    # THE RULE, and the whole rule:
    #   right-handed: struck on his RIGHT  -> forehand,  on his LEFT  -> backhand
    #   left-handed:  struck on his LEFT   -> forehand,  on his RIGHT -> backhand
    # lateral_offset() already signs the axis by the player's own dominant shoulder, so
    # "dominant side" is right for a right-hander and left for a left-hander and one
    # comparison covers both. Running, reaching and changing direction do not enter
    # into it, and neither does how fast he was moving.
    if lat_strike is None and rk_strike is None:
        # NO GUESS. The previous version returned "forehand" at 0.15 confidence here,
        # which is how a moment that was not a stroke at all could be published as
        # Forehand 1 with a name, a video and four phases. If the shoulders and hips
        # are not both visible there is no body axis, so there is no side, so there is
        # no answer - and 'unclassified' says that.
        # SET ON THIS PATH TOO, so the key is present on EVERY stroke record rather than only on
        # the ones that got a side. A consumer that does `cues["side_offset_source"]` to check
        # provenance would otherwise KeyError exactly on the strokes whose provenance is the
        # thing in question, and one that uses .get() would read a missing key as "unknown
        # source" - indistinguishable from a bug in this function.
        cues["side_offset_source"] = "none_measurable"
        cues["side_offset_used"] = None
        return {"stroke_type": "unclassified", "confidence": 0.0,
                "two_handed": two_handed, "side_measured": False,
                "evidence": "neither the racket nor the racket hand can be placed against a "
                            "shoulder axis through contact, so which side of his body the ball "
                            "was struck on cannot be measured. No type is guessed",
                "cues": cues}

    # WHICH OFFSET DECIDES: THE RACKET WHEN IT IS TRACKED, THE HAND ONLY AS A FALLBACK.
    #
    # This ordering is not a preference, it is the measured reliability of the two cues on this clip
    # (the numbers are in _racket_lateral_means above and in the calibration harness). The hand's offset
    # sweeps through zero inside the very 5-frame window it is averaged over, so its sign is chosen
    # by where the window landed - 15 of 37 strokes change label under a 2-frame shift. The racket's
    # offset is 5x larger on the same windows and does not sit on the midline. When both are
    # available the racket decides; when the racket is not tracked the hand decides, and
    # side_source records which, so no stroke's label is ambiguous about its own provenance.
    side_offset = rk_strike if rk_strike is not None else lat_strike
    side_source = ("racket_lateral_at_strike" if rk_strike is not None
                   else "lateral_at_strike_wrist_fallback")
    cues["side_offset_used"] = round(side_offset, 3)
    cues["side_offset_source"] = side_source
    # BOTH ANSWERS ARE PUBLISHED EVEN WHEN THEY AGREE, so a reader can see the cue that was NOT
    # used. A pipeline that only records the winning cue cannot be audited after the fact.
    cues["side_by_wrist"] = (None if lat_strike is None
                             else ("forehand" if lat_strike > 0 else "backhand"))
    cues["side_by_racket"] = (None if rk_strike is None
                              else ("forehand" if rk_strike > 0 else "backhand"))
    cues["wrist_and_racket_agree"] = (None if (lat_strike is None or rk_strike is None)
                                      else ((lat_strike > 0) == (rk_strike > 0)))

    # ---- WHEN THE STRIKE IS ON THE MIDLINE, THE SWEEP'S DIRECTION DECIDES -----------------------
    #
    # WHY A TIEBREAKER IS NEEDED AT ALL, and only here. The racket offset at the strike is the right
    # cue and it decides 27 of the 29 undisputed strokes at 0.49-2.03 trunk lengths out - nowhere near
    # the midline. But two strokes sit INSIDE clear_side_margin, where the offset's own record already
    # says the margin is narrow: s022 at +0.09 and s026 at +0.33. s026 is the one the user reclassified
    # ("forehand 16 is a backhand"), and the rendered strip shows why he is right: at the labelled
    # contact the racket is barely to his right with the ball still in the air, and the swing it belongs
    # to is a backhand. A quantity that reads +0.33 on a 1.30-wide separation is not measuring the side,
    # it is measuring where the sweep happened to be as it crossed the body.
    #
    # WHAT REPLACES IT INSIDE THE BAND: how far the racket got from the midline over the WHOLE swing,
    # with the sign corrected when that extreme is follow-through rather than the strike.
    #
    #   a forehand takes the racket back to his RIGHT, so the swing's furthest excursion is positive;
    #   a backhand takes it to his LEFT, so the excursion is negative.
    #
    # A single extremum is not enough on its own, because a follow-through carries the racket across
    # the body and can travel FURTHER than the takeback did: s018's |extremum| is +2.45 nine frames
    # AFTER its contact, on a stroke published as a backhand. So the extremum is only read as the side
    # when the offset was still heading toward that side when it arrived; if the racket was already
    # coming back, the extreme belongs to the follow-through and the strike was on the other side.
    #
    # WHY NOT THE SWEEP'S DIRECTION, which this replaces. The first version of this tiebreaker measured
    # the change in offset across the strike, and that quantity is wrong here in a way that only showed
    # once it was published: it flipped Forehand 14 ([4888,4938], offset +0.09) to a backhand, and
    # Forehand 14 is a stroke nobody disputed. Scored against the types in the published document -
    # NOT against a rerun's own output, which is how the error survived its first check - the two
    # candidates come out:
    #
    #   |extremum| corrected by direction   27 of 28 undisputed; in-band 2 of 2 (the calibration harness)
    #   change in offset across the strike  24 of 28 undisputed; wrong on Forehand 14, in the band
    #
    # Its one miss, Backhand 5, is at -0.76 trunk lengths - well OUTSIDE the band - so within the scope
    # where this rule is allowed to act it has no measured error. Outside the band the offset decides
    # alone and no published type can move.
    #
    # Read here rather than at the margin block below, because the band it defines now scopes this
    # tiebreaker as well as the confidence. One value, one meaning: "close enough to the midline that
    # the offset's sign is not a measurement".
    clear_at = float(cl["clear_side_margin_trunk_lengths"])
    ext_side, ext_val, ext_frame, ext_toward = None, None, None, None
    if rk_strike is not None and abs(rk_strike) < clear_at:
        ser = []
        for j in range(int(seg["start"]), int(seg["end"]) + 1):
            v, _s = lateral_offset(ts, j, RACKET_JOINT, dom_side, facing_sign, sep_gate)
            if v is not None:
                ser.append((j, float(v)))
        # Boxcar over +-2 SAMPLES: one mis-detected racket box must not be able to invent the
        # extremum, nor the direction read just before it.
        if len(ser) >= 5:
            sm = []
            for i in range(len(ser)):
                lo, hi = max(0, i - 2), min(len(ser), i + 3)
                sm.append((ser[i][0], sum(v for _, v in ser[lo:hi]) / (hi - lo)))
            vals = [v for _, v in sm]
            ia = max(range(len(vals)), key=lambda i: abs(vals[i]))
            ext_val, ext_frame = vals[ia], sm[ia][0]
            pre = vals[max(0, ia - 4):ia + 1]
            # was the offset still moving toward that side when it got there?
            ext_toward = bool(len(pre) >= 2
                              and ((pre[-1] - pre[0]) * (1.0 if ext_val > 0 else -1.0)) > 0)
            ext_side = "forehand" if ext_val > 0 else "backhand"
            if not ext_toward:
                ext_side = "backhand" if ext_side == "forehand" else "forehand"
    cues["racket_extreme_offset_of_swing"] = None if ext_val is None else round(ext_val, 3)
    cues["racket_extreme_offset_frame"] = ext_frame
    cues["racket_extreme_was_still_travelling_out"] = ext_toward
    cues["side_by_extreme_offset"] = ext_side
    cues["_extreme_offset_means"] = (
        "the racket's signed offset from the midline at the moment it was FURTHEST from it over the "
        "whole stroke, in trunk lengths, on the same shoulder axis as the offset at the strike. A "
        "right-hander takes the racket back to his right for a forehand and to his left for a "
        "backhand, so this names the side the swing came from - unless the racket was already "
        "travelling back when it reached that extreme, in which case the extreme is follow-through "
        "and the side reported is the other one. Computed and used ONLY when the offset at the strike "
        "is inside clear_side_margin of the midline, where that offset has run out of resolution")

    side = "forehand" if side_offset > 0 else "backhand"
    side_by_offset_only = side
    sweep_decided = False
    if ext_side is not None and ext_side != side:
        side = ext_side
        side_offset = -abs(side_offset) if side == "backhand" else abs(side_offset)
        sweep_decided = True
    cues["side_decided_by_extreme_offset"] = sweep_decided
    if sweep_decided:
        heading_txt = ("still travelling out, so that extreme is the takeback" if ext_toward else
                       "already travelling back, so that extreme is follow-through and the strike "
                       "was on the other side")
        cues["_extreme_offset_why"] = (
            f"the racket was only {abs(rk_strike):.2f} trunk lengths from the midline at the strike - "
            f"inside the {clear_at} margin at which the offset's own sign is chosen by where the "
            f"5-frame window landed rather than by the stroke - but over the swing it reached "
            f"{ext_val:+.2f} at frame {ext_frame}, {heading_txt}. That makes it a {side}; the offset "
            f"alone would have said {side_by_offset_only}")
    lat_strike = side_offset          # everything below reads the offset that actually decided
    hand = "right" if dom_side == "right" else "left"
    struck = hand if lat_strike > 0 else ("left" if hand == "right" else "right")

    # HOW FAR from the midline, reported ALONGSIDE the side and never instead of it.
    #
    # A strike 1.2 trunk lengths out to his dominant side is unambiguous; one at 0.02 is
    # on the midline, where the sign is closer to the noise in the shoulder axis than to
    # a measurement. That is worth publishing - it is the difference between a stroke a
    # coach can be shown and one that needs an eye on it - but it is NOT grounds for
    # refusing to name the stroke, and the first version of this fix made that mistake.
    # It emitted 'unclassified' for every margin under the confidence floor, which took
    # out 10 of 39 strokes including the backhand whose direction was independently
    # confirmed correct (s002, struck 0.05 to his left). The rule has no caveat in it: if
    # the side is measured, the side decides the type. A low margin lowers the confidence
    # attached to the answer, it does not withdraw the answer.
    margin = abs(lat_strike)
    clarity = min(1.0, margin / clear_at)
    axis_trust = 1.0 if lat_src == "per_frame_shoulder_axis" else max(0.35, facing_agree)
    # Floored at the emit threshold so a genuinely measured side is never withheld by the
    # generic min_confidence_to_emit gate downstream. The floor applies to the CONFIDENCE
    # only; the margin itself is published unrounded in the cues, and near_midline flags
    # the strokes where the call is close, so nothing is hidden by the floor.
    floor = float(cl["min_confidence_to_emit"])
    conf = round(min(0.95, max(floor, clarity * axis_trust)), 3)
    near_midline = margin < clear_at

    # ---- THE GRIP DECIDES WHEN THE HANDS ARE TOGETHER ---------------------
    #
    # THIS PLAYER PLAYS A TWO-HANDED BACKHAND AND A ONE-HANDED FOREHAND, so for him "both hands on
    # the racket" IS "backhand". That is a fact about him, not a rule of tennis - a two-handed
    # player exists whose forehand is also two-handed - so it is applied only where it has been
    # measured to hold, and `grip_rule_applies` below records that scope explicitly.
    #
    # WHY THE GRIP OUTRANKS THE SIDE HERE, having been removed for outranking it before. The reason
    # is not a change of mind about which cue is more meaningful; it is that the two cues have very
    # different measured reliability on this clip:
    #
    #   the SIDE   is a median over a 5-frame window of a quantity that sweeps through zero inside
    #              that window. 15 of 37 groundstrokes change label if the window moves 2 frames
    #              either way (the calibration harness). It is decided by where the window landed.
    #   the GRIP   is stable for the whole takeback: 23 strokes at or below 0.40 of the interval,
    #              14 at or above 0.60, and NOTHING between (the calibration harness). All 7 published
    #              backhands read 0.92 or higher.
    #
    # So this is not "a hand-count beats a geometric rule". It is the reliable measurement beating
    # the unreliable one, and when the last version let the sweep win it published seven strokes
    # with both hands on the handle as forehands.
    #
    # WHEN THE GRIP STANDS ASIDE. If the fraction lands in the empty middle (two_confident False)
    # the grip is not evidence of anything and the side call stands unmodified. And a stroke with
    # the hands APART is never forced to forehand: a one-handed backhand is an ordinary stroke and
    # the side is the only thing that can identify it. The override is one-directional - hands
    # together implies backhand, hands apart implies nothing.
    # AND THE GRIP MAY ONLY DECIDE WHERE THE RACKET CANNOT.
    #
    # The grip says which hands are on the handle. It does NOT say where the ball was struck, and
    # when the racket has positively measured that, a hand count cannot argue with it. Measured on
    # the 13 strokes the first version of this override changed (the calibration harness):
    #
    #   on 10 the racket already read the non-dominant side (-0.36 to -1.38), so the override only
    #        sharpens a call the racket had made anyway and the gate below changes nothing;
    #   on  2 the racket sat on the midline (s000 +0.26, s035 +0.28, s008 -0.06), which is exactly
    #        where the racket genuinely cannot tell and the grip should decide;
    #   on  1 - s036 - the racket read +1.18 trunk lengths to his DOMINANT side. That is not a
    #        marginal reading: it is as far out as s021 (+1.03) and s019 (+0.87), both unambiguous
    #        forehands. A ball struck a full trunk length to his right is not a backhand whatever
    #        his hands are doing, and s036 also overlaps s035 by 77 frames, so its takeback window -
    #        the window the grip fraction is measured over - is partly another stroke's swing.
    #
    # So the override is scoped to the band where the racket has no answer, using the SAME
    # clear_side_margin the confidence already uses for "on the midline". Outside that band the
    # racket wins and the disagreement is published rather than resolved silently.
    grip_within_racket_doubt = (rk_strike is None or abs(rk_strike) < clear_at)
    # THE OVERRIDE IS OPT-IN, BECAUSE IT IS A FACT ABOUT ONE PLAYER AND NOT ABOUT TENNIS. It reads
    # "both hands on the handle" as "therefore a backhand", which holds only for someone who plays a
    # TWO-HANDED BACKHAND AND A ONE-HANDED FOREHAND - the grip pattern of the player it was calibrated
    # on, and the common one, but not a universal. For a one-handed backhand the cue carries no
    # information; for a two-handed FOREHAND it points exactly the wrong way, and it would fire only
    # inside the midline band where the racket has already run out of answer, so nothing downstream
    # would catch it. Defaulting it on would make the tool quietly worse for a player it was never
    # measured on, which is the one thing a shipped default must not do.
    # Off by default. Turn it on with --two-handed-backhand only if that describes the player.
    grip_override_enabled = bool(cl.get("two_handed_backhand_side_override_enabled", False))
    grip_rule_applies = (grip_override_enabled and two_confident and two_handed
                         and grip_within_racket_doubt)
    # OVERRULED MEANS THE TWO CUES DISAGREED, NOT MERELY THAT THE SCOPE EXCLUDED THE GRIP. On 8 of
    # this clip's two-handed strokes the racket is well outside the midline band AND reads the
    # non-dominant side, so the scope keeps the grip out of a decision the grip would have made the
    # same way. Flagging those as a conflict would raise 8 false alarms against 1 real one (s036,
    # where the racket reads +1.18 to his dominant side), and a flag that fires when the cues agree
    # teaches a reader to ignore it. The condition is therefore the disagreement itself.
    grip_overruled_by_racket = bool(
        grip_override_enabled and two_confident and two_handed and not grip_within_racket_doubt
        and rk_strike is not None and rk_strike > 0)
    side_by_offset = side
    if grip_rule_applies and side != "backhand":
        side = "backhand"
        struck = "left" if hand == "right" else "right"
    cues["side_by_lateral_offset"] = side_by_offset
    cues["side_decided_by"] = "two_handed_grip" if grip_rule_applies else "lateral_offset_at_strike"
    cues["two_handed_backhand_override_enabled"] = grip_override_enabled
    if two_confident and two_handed and grip_within_racket_doubt and not grip_override_enabled:
        cues["_grip_override_available_but_off"] = (
            f"both hands were on the racket for {two_frac:.0%} of the swing into the ball, and the "
            f"striking side is inside the {clear_at} trunk-length band where the racket cannot tell. "
            "Had --two-handed-backhand been set, this would have been called a backhand. It is off "
            "because a two-handed grip only implies a backhand for a player with a two-handed "
            "backhand and a one-handed forehand")
    cues["grip_overruled_by_racket"] = grip_overruled_by_racket
    cues["grip_agreed_with_racket"] = (None if (rk_strike is None or two_frac is None or not enough)
                                       else (two_handed == (rk_strike < 0)))
    if grip_overruled_by_racket:
        cues["_grip_overruled_why"] = (
            f"both hands were on the racket for {two_frac:.0%} of the swing into the ball, which on "
            "its own would make this a backhand - but the racket was "
            f"{abs(rk_strike):.2f} trunk lengths to his DOMINANT side at the strike, past the "
            f"{clear_at} margin at which the side is unambiguous and as far out as strokes nobody "
            "disputes are forehands. The grip says which hands hold the handle, not where the ball "
            "was struck, so a positive measurement of the striking side outranks it")
    if two_frac is not None and two_handed and not enough:
        cues["_grip_not_used_why"] = (
            f"the grip was measurable on only {len(gaps)} frame(s), below the {min_n} needed for a "
            f"single mis-detected frame not to move the fraction across the {two_hi}-{two_lo} gap "
            "the two grips leave empty")

    if grip_rule_applies:
        # The confidence now comes from the grip, because the grip is what decided it. Carrying the
        # side's margin-based confidence here would attach the shakier cue's uncertainty to an
        # answer it did not make - and on the strokes this override corrects, that margin is small
        # precisely because the sweep was passing through the midline.
        conf = round(min(0.95, max(float(cl["min_confidence_to_emit"]), two_frac)), 3)
        note = (f"played with both hands on the racket for {two_frac:.0%} of the swing into the "
                f"ball ({len(gaps)} frame(s) measured), and he plays a two-handed backhand and a "
                f"one-handed forehand, so this is a backhand"
                + (f". The hand's offset from the midline at contact said {side_by_offset} "
                   f"({margin:.2f} trunk lengths to his "
                   f"{'right' if lat_strike > 0 else 'left'}), but that offset sweeps across the "
                   "body during the 5 frames it is measured over, while the grip is held "
                   "throughout" if side_by_offset != "backhand" else ""))
    else:
        note = (f"struck {margin:.2f} trunk lengths to his {struck} at contact "
                f"({lat_n} frame(s), {lat_src}); {hand}-handed, so {struck} = {side}"
                + (f"; one hand on the racket ({two_frac:.0%} of the swing with the hands "
                   f"together)" if two_frac is not None else "")
                + (f"; taken close to the body ({margin:.2f} < {clear_at} trunk lengths from the "
                   "midline), so the side is measured but the margin is narrow"
                   if near_midline else ""))
        if two_frac is not None and not two_confident:
            note += ("; the grip is ambiguous on this stroke (hands together for "
                     f"{two_frac:.0%} of the swing, between the {two_hi:.0%} and {two_lo:.0%} "
                     "the two grips occupy), so it was not used")

    cues["near_midline"] = near_midline
    # WHICH SIDE OF HIS OWN BODY, AS FINALLY DECIDED - not as the wrist saw it. Written here rather
    # than re-derived downstream because two things now move the answer away from the wrist offset:
    # the racket replaces the hand as the tracked point, and the grip can override the offset
    # entirely. struck_side() used to read cues["lateral_at_strike"], the WRIST value, so a stroke
    # relabelled by either mechanism published a stroke_type and a struck_side_of_body that
    # contradicted each other - and the contradiction would read as a bug in the rule rather than
    # as two fields answering from different inputs.
    cues["struck_side_of_body"] = "dominant" if side == "forehand" else "non_dominant"
    cues["side_margin_trunk_lengths"] = round(margin, 3)
    cues["clear_side_margin_trunk_lengths"] = clear_at
    swing_s = swing_frames / fps
    cues["swing_duration_s"] = round(swing_s, 3)
    return {"stroke_type": side, "confidence": conf, "two_handed": two_handed,
            "side_measured": True, "near_midline": near_midline,
            "grip_decided": grip_rule_applies,
            "evidence": note, "cues": cues}


# --------------------------------------------------------------------------
# per-stroke subject confirmation
# --------------------------------------------------------------------------
def struck_side(cls: dict) -> str | None:
    """'dominant' / 'non_dominant' / None - which side of his own body the ball was struck on.

    None when the offset was not measurable, NOT False: a boolean here would read as
    "not the dominant side", which is the other answer rather than the absence of one.
    Written out rather than chained with and/or for exactly that reason - the chained
    version returns False for an unmeasured stroke.

    READS THE DECIDED SIDE, NOT THE WRIST'S OPINION OF IT. This used to read
    cues["lateral_at_strike"], which is the HAND's offset. Two things now move the type away from
    that number - the racket replaces the hand as the tracked point, and the grip can override the
    offset - so keying off the wrist made this field disagree with stroke_type on exactly the
    strokes the fixes corrected. classify_stroke now writes struck_side_of_body from the side it
    actually returned; the old key is the fallback for a record written before that existed.
    """
    cues = cls.get("cues") or {}
    if cues.get("struck_side_of_body") is not None:
        return cues["struck_side_of_body"]
    v = cues.get("lateral_at_strike")
    if v is None:
        return None
    return "dominant" if v > 0 else "non_dominant"


def swing_energy(ts: TrackSeries, lo: int, hi: int, dom_side: str) -> float:
    """Wrist travel over a window, normalised by body scale.

    The same statistic the pose stage uses to pick the primary person, recomputed inside one
    stroke window so the swinging person is confirmed per stroke.
    """
    total, prev = 0.0, None
    for j in range(lo, hi + 1):
        w = ts.joint(f"{dom_side}_wrist")[j] or ts.joint("left_wrist")[j] or ts.joint("right_wrist")[j]
        d = ts.diag[j]
        if w is None or not d:
            prev = None
            continue
        if prev is not None:
            total += math.hypot(w[0] - prev[0], w[1] - prev[1]) / d
        prev = w
    return total


def confirm_subject(tracks: dict, primary: int, seg: dict, dom_side: str,
                    cfg: dict) -> dict:
    sc = cfg["subject_confirmation"]
    lo, hi = seg["start"], seg["end"]
    energies = {tid: round(swing_energy(ts, lo, hi, dom_side), 3)
                for tid, ts in tracks.items()
                if any(ts.present[lo:hi + 1])}
    mine = energies.get(primary, 0.0)
    others = {t: e for t, e in energies.items() if t != primary}
    best_other, best_e = (max(others.items(), key=lambda kv: kv[1])
                          if others else (None, 0.0))
    margin = (mine / best_e) if best_e > 0 else None
    contested = bool(best_e > 0 and mine < best_e * float(sc["energy_margin_to_reattribute"]))
    return {
        "primary_track_id": primary,
        "primary_swing_energy": mine,
        "competing_track_id": best_other,
        "competing_swing_energy": best_e,
        "energy_ratio": round(margin, 2) if margin else None,
        "is_primary_the_swinger": bool(mine >= best_e),
        "contested": contested,
        "_note": ("another tracked person swung comparably in this window - the "
                  "stroke is kept on the subject but flagged, because blending "
                  "two people's kinematics is worse than a wide error bar"
                  if contested else "subject is clearly the swinging person here"),
    }


def not_a_stroke_reasons(strokes: list, ts: "TrackSeries", equip: dict, frames: list,
                         cfg: dict, fps: float) -> dict:
    """Which published segments are not groundstrokes at all, by measurement rather than by review.

    THE TWO THINGS THE USER REJECTED, in his words: "forehand 17 should not have any action ... it's
    not have forehand and backhand propeties", and of two more, "it don't have the complete action ...
    Rendered strips (the calibration harness) show what all three are:

      s027   he is WALKING across the court with the racket hanging at his hip. No takeback, no swing.
      s033   he is RUNNING and stooping to collect balls off the ground.
      s034   the SAME run as s033 - which is why their spans overlap by 42 frames.

    WHY TWO RULES AND NOT ONE THRESHOLD. A carried racket and a run are different events and no single
    quantity catches both. Every quantity that describes "how much did he move" fails outright, and
    that is a result rather than a tuning gap: real strokes involve running too, so ankle travel puts
    s003 at 10.80 trunk lengths ABOVE s034's 10.79, and net hip displacement, body-path ratio and speed
    relative to the clip's reference peak all fail the same way (s034 ranks 20th of 33 on speed, above
    real strokes as low as 0.42). See the calibration harness and the calibration harness, which print the false-positive
    count for every candidate so a rule that trades errors cannot be adopted by accident.

    RULE 1 - THE RACKET WAS CARRIED, NOT SWUNG. The fraction of the span with the racket centre below
    the hip line. A swung racket rises above the hips; a carried one hangs at them. s027 reads 0.96 and
    the next highest of all 33 is 0.36, a gap of 0.60 - which is where a threshold belongs, and it is
    set inside that gap rather than next to either edge. Zero false positives.

    RULE 2 IS NOT APPLIED HERE ANY MORE - IT IS MEASURED HERE AND APPLIED IN a downstream profile stage. The
    reason is the population, and it cost two real strokes to find. The duplicate half of the rule asks
    whether a segment shares frames with ANOTHER PUBLISHED STROKE, and this function runs inside the classify stage,
    where nothing is published yet: the classify stage's list still holds segments that s13 will later drop for want of
    a complete four-phase split. On the published 33 there was exactly one overlapping pair; on the classify stage's
    raw list there are three. So the census run here answered a different question than the one the
    rule asks, and the first version removed [867,971] - published as Forehand 3, a real stroke - for
    overlapping [938,987], which was NEVER published at all (the calibration harness).

    AND NO THRESHOLD CAN REPAIR IT IN PLACE, which is why this moved rather than being retuned. The
    pair that must survive shares MORE of its span (0.68) than the pair that must go (0.55), and both
    are unplanted at both ends (the calibration harness). The two are not separable by any function of the overlap
    or the feet on this population - they are only separable by knowing which partners are strokes.
    The cues are written onto every stroke below so the rule can be applied where that is known.

    WHAT RULE 2 SAYS, once it is applied in the right place. Two conditions, because neither is
    sufficient:

      the feet    ankle-midpoint speed over contact +-4 frames. On a real groundstroke he runs to the
                  ball and then PLANTS - the feet stop and the body rotates - so this is low even when
                  the approach was fast. It is measured AT contact and not over the span precisely
                  because "he travelled" does not separate anything. s034 reads 10.11 TL/s and s033
                  5.55, but s003 - a real stroke nobody disputes - reads 8.41, so on its own this rule
                  has one false positive and CANNOT be used alone.
      the overlap two published strokes cannot own the same frames. s033 and s034 overlap by 42, and
                  they are the only overlapping pair in the clip: one physical event was detected
                  twice, once from each side of the same run. s003 overlaps nothing.

    Together they catch s033 and s034 with zero false positives ON THE PUBLISHED SET, and the
    conjunction is not a fitted pair - it is the two halves of one claim: this segment is a moment
    inside a continuous run that was ALSO published as a different stroke. Rather than deleting both
    members of the pair blindly, only the ones failing the plant test go; if a real strike ever
    overlaps a neighbour, it plants, and it survives.

    WHAT THIS RULE DELIBERATELY DOES NOT CATCH. s026 - the stroke whose type the user corrected - is a
    real stroke and must survive: it reads 0.07 below-hip and 1.30 TL/s at contact, nowhere near either
    threshold, and it overlaps nothing. A removal rule that also deleted it would be answering a
    different complaint than the one he made.

    Returns {stroke_id: {...why...}}; the caller removes and records. Nothing is measured here that the
    clip does not already carry.
    """
    cl = cfg["classification"]
    max_low = cl.get("carried_racket_max_frac_of_span_below_hip")
    max_feet = cl.get("unplanted_feet_max_tl_per_s")
    if max_low is None or max_feet is None:
        return {}
    # Rule 2's own removal is disabled here on purpose - see the docstring. The measurement below
    # still runs, because s13 applies the rule and reads these cues; only the removal moved.
    APPLY_OVERLAP_RULE_HERE = False
    half = int(cl.get("unplanted_feet_half_window_frames", 4))
    racket = (equip or {}).get("racket") or {}
    idx_of = {int(fr["frame_idx"]): i for i, fr in enumerate(frames)}

    def hip_y(i):
        rh, lh = ts.joint("right_hip")[i], ts.joint("left_hip")[i]
        return None if (rh is None or lh is None) else (rh[1] + lh[1]) / 2.0

    def ankle_mid(i):
        ra, la = ts.joint("right_ankle")[i], ts.joint("left_ankle")[i]
        return None if (ra is None or la is None) else ((ra[0] + la[0]) / 2.0,
                                                       (ra[1] + la[1]) / 2.0)

    # Overlap census first, so the duplicate half of rule 2 is a fact about the whole published set
    # rather than a pairwise test that could miss a third member of a chain.
    overlaps: dict = {}
    for i, a in enumerate(strokes):
        for b in strokes[i + 1:]:
            n = min(a["end_frame"], b["end_frame"]) - max(a["start_frame"], b["start_frame"]) + 1
            if n > 0:
                overlaps.setdefault(a["stroke_id"], []).append((b["stroke_id"], n))
                overlaps.setdefault(b["stroke_id"], []).append((a["stroke_id"], n))

    out: dict = {}
    for s in strokes:
        if s.get("stroke_type") == "serve":
            continue                    # the serve rules are out of scope and stay exactly as they are
        a, b, cf = int(s["start_frame"]), int(s["end_frame"]), int(s["contact_frame"])

        low = tot = 0
        for f in range(a, b + 1):
            i = idx_of.get(f)
            if i is None or f not in racket:
                continue
            hy = hip_y(i)
            if hy is None:
                continue
            tot += 1
            if racket[f][1] > hy:       # image y grows downward, so greater = lower on the body
                low += 1
        frac_low = (low / tot) if tot else None

        pts = []
        for f in range(cf - half, cf + half + 1):
            i = idx_of.get(f)
            if i is None:
                continue
            m, t = ankle_mid(i), trunk_length(ts, i)
            if m and t:
                pts.append((f, m, t))
        feet = None
        if len(pts) >= 2:
            tl = 0.0
            for k in range(1, len(pts)):
                (f0, p0, t0), (f1, p1, t1) = pts[k - 1], pts[k]
                if f1 > f0:
                    tl += math.hypot(p1[0] - p0[0], p1[1] - p0[1]) / ((t0 + t1) / 2.0)
            span_s = (pts[-1][0] - pts[0][0]) / fps
            feet = (tl / span_s) if span_s > 0 else None

        s.setdefault("cues", {})
        s["cues"]["frac_of_span_racket_below_hip"] = (None if frac_low is None
                                                     else round(frac_low, 3))
        s["cues"]["ankle_speed_at_contact_tl_per_s"] = None if feet is None else round(feet, 2)
        s["cues"]["overlaps_other_strokes"] = [o for o, _ in overlaps.get(s["stroke_id"], [])]

        if frac_low is not None and frac_low > float(max_low):
            out[s["stroke_id"]] = {
                "rule": "carried_racket_not_swung",
                "frac_of_span_racket_below_hip": round(frac_low, 3),
                "threshold": float(max_low),
                "frames_measured": tot,
                "_why": (f"the racket stayed below his hip line for {frac_low:.0%} of this segment. A "
                         f"swung racket rises above the hips; this one was carried. The threshold is "
                         f"{float(max_low):.0%}, inside the empty gap between this segment and the "
                         f"highest of every other stroke in the clip"),
            }
            continue
        ov = overlaps.get(s["stroke_id"]) or []
        if APPLY_OVERLAP_RULE_HERE and ov and feet is not None and feet > float(max_feet):
            out[s["stroke_id"]] = {
                "rule": "unplanted_feet_in_an_overlapping_pair",
                "ankle_speed_at_contact_tl_per_s": round(feet, 2),
                "threshold": float(max_feet),
                "overlaps": [{"stroke_id": o, "frames": n} for o, n in ov],
                "_why": (f"his feet were still travelling {feet:.1f} trunk lengths per second at the "
                         f"frame called contact, so he never planted - and this segment shares "
                         f"{max(n for _, n in ov)} frame(s) with another published stroke, which two "
                         f"separate strikes cannot do. It is a moment inside one continuous run that "
                         f"was detected twice, not a stroke"),
            }
    return out


def apply_reviewed_rejections(strokes: list, clip_id: str, cfg: dict) -> tuple[list, list]:
    """Drop segments a human watched and judged not to be strokes at all.

    WHY THIS IS A LIST AND NOT A THRESHOLD. The user rejected the first two published forehands on
    the 60 fps reference clip ("forhand 1,2 please remove that"), and the rendered crops show exactly why: in
    a rendered frame strip he is WALKING with the racket hanging at his hip and a ball in his other
    hand, and in fh12_s001.jpg he is TAPPING a ball at waist height with no takeback. Neither is a
    groundstroke. But five independent searches for a measured quantity that separates those two from
    the 35 real strokes all came back empty:

      wrist quantities   neither is the extreme of speed, duration, takeback excursion or side margin
                         (the calibration harness).
      ball presence      28 of 37 strokes have no detected ball anywhere in the window, including
                         undisputed ones, at 10.9% detection (the calibration harness).
      racket path/height s000 is the lowest racket range with a real gap (1.48 vs 2.32 trunk lengths),
                         but s001 is mid-pack on path, range AND height (the calibration harness).
      body rotation      discarded: the 2D shoulder-line unwrap accumulated drift and reported 545 deg
                         of shoulder-hip separation, which is a bug, not a motion (the calibration harness).
      lateral vs vertical racket travel in the body frame - the quantity that should have caught a
                         carry and a tap - puts s001 at lat_exc 2.77 and lat_frac 0.60, dead mid-pack,
                         ABOVE the lowest real stroke s029 at 0.68 (the calibration harness).

    So a threshold that removed these two would be fitted to two known answers and would take real
    strokes with it. The honest implementation is the one that matches what actually happened: a person
    watched the frames and rejected them. That is recorded here, per clip, with the reason, and the
    published stroke count says so - rather than inventing a cutoff and calling it a measurement.

    MATCHED ON FRAME SPAN, NOT ON stroke_id. Ids are positional and get RENUMBERED when duplicate
    peaks merge, so an id-keyed list would silently start deleting a different stroke. A frame span is
    a fact about the video and survives renumbering, re-classification and reordering.

    AN ENTRY THAT MATCHES NOTHING IS AN ERROR, NOT A NO-OP. If the detector's windows shift, a stale
    rejection would quietly stop applying and the walk-up would reappear as a stroke. Unmatched entries
    are returned and the caller prints them.
    """
    entries = list((cfg.get("reviewed_rejections") or {}).get(clip_id) or [])
    if not entries:
        return strokes, []
    kept, removed, unmatched = [], [], []
    matched_at = set()
    for e in entries:
        want = (int(e["start_frame"]), int(e["end_frame"]))
        tol = int(e.get("match_tolerance_frames", 2))
        hit = next((s for s in strokes
                    if abs(int(s["start_frame"]) - want[0]) <= tol
                    and abs(int(s["end_frame"]) - want[1]) <= tol), None)
        if hit is None:
            unmatched.append({**e, "_error": "no stroke matches this span; the rejection did NOT "
                                             "apply, so review it against the current windows"})
            continue
        matched_at.add(id(hit))
        removed.append({
            "stroke_id": hit["stroke_id"],
            "span": [hit["start_frame"], hit["end_frame"]],
            "published_type_before_removal": hit.get("stroke_type"),
            "reason": e.get("reason"),
            "reviewed_evidence": e.get("evidence"),
            "_basis": "human review of the rendered frames, not a measured threshold",
        })
    for s in strokes:
        if id(s) not in matched_at:
            kept.append(s)
    return kept, [removed, unmatched]


# --------------------------------------------------------------------------
# per-clip driver
# --------------------------------------------------------------------------
def process_clip(clip: dict, cfg: dict, subjects: dict, anthro: dict,
                 verbose: bool = False) -> dict | None:
    clip_id = clip["clip_id"]
    cdir = OUT / clip_id
    jpath = cdir / "joints.json"
    if not jpath.exists():
        return None

    joints = load_json(jpath)
    pose_meta = load_json(cdir / "pose_meta.json") if (cdir / "pose_meta.json").exists() else {}
    frames = joints["frames"]
    n = len(frames)
    fps = float(joints.get("fps") or clip.get("fps") or 30.0)
    primary = int(joints.get("primary_track_id", pose_meta.get("primary_track_id", 0)))

    subject_id = pose_meta.get("subject_id") or clip.get("subject_id")
    subj = subjects.get("subjects", {}).get(subject_id, {}) if subject_id else {}
    # HANDEDNESS IS REQUIRED, NOT DEFAULTED. Forehand and backhand are decided by which side of his
    # own body the racket was on, signed by the dominant shoulder - so an assumed hand does not
    # degrade the answer, it INVERTS every groundstroke label while leaving confidence untouched.
    # That is the worst failure mode available: wrong, and indistinguishable from right. Serves
    # survive (the toss-arm test is symmetric), which is exactly why the error is easy to miss.
    # An earlier revision defaulted to "right" here; it is a refusal now.
    raw_hand = (subj.get("handedness") or "").strip().lower()
    if not raw_hand.startswith(("l", "r")):
        raise SystemExit(
            f"FATAL: subject '{subject_id}' has handedness={subj.get('handedness')!r}.\n"
            "Refusing to classify. Forehand/backhand inverts if this is guessed, and the output "
            "would carry full confidence while being exactly backwards.\n"
            "Pass --handedness right|left to tennisstroke.run, or set it in subjects.json.")
    dom_side = "left" if raw_hand.startswith("l") else "right"
    off_side = "left" if dom_side == "right" else "right"
    stature = float(subj.get("stature_m")
                    or subjects.get("_reference_fallback", {}).get("stature_m", 1.75))

    # timestamps come from the decoder (the pose stage recorded PTS), never frame_idx/fps
    ts_ms = [float(fr.get("timestamp_ms") or (fr["frame_idx"] * 1000.0 / fps)) for fr in frames]
    dt_s = [None] + [max((ts_ms[i] - ts_ms[i - 1]) / 1000.0, 1e-6) for i in range(1, n)]

    tracks = build_tracks(frames)
    # THE RACKET, IF the equipment stage HAS RUN. Attached before segmentation so classify_stroke can read it as an
    # ordinary indexed series. Absent racket is not an error: every clip processed before the equipment stage existed
    # classifies exactly as it did, on the wrist, and racket_track.available records which it was.
    equip = load_equipment(cdir)
    racket_info = attach_racket(tracks, frames, equip)
    if verbose:
        print("    racket: " + (f"{racket_info['assignments']} frame(s) assigned to a person"
                                f" ({racket_info['rejected_outside_person_bbox']} rejected as "
                                f"another player's)" if racket_info.get("available")
                                else racket_info.get("reason", "unavailable")))
        print(f"    ball:   {len(equip.get('ball') or {})} frame(s) with an OBSERVED ball")
    min_life = int(round(float(cfg["detection"]["min_track_lifetime_s"]) * fps))
    flicker = [t for t, s in tracks.items() if sum(s.present) < min_life]
    tracks = {t: s for t, s in tracks.items() if sum(s.present) >= min_life or t == primary}

    if primary not in tracks:
        return {"clip_id": clip_id, "error": "primary track absent from joints.json"}
    pts = tracks[primary]

    diag_med = nanmed([d for d in pts.diag if d]) or 1.0
    diag_filled = [d if d else diag_med for d in pts.diag]
    smooth_w = int(cfg["detection"]["smoothing_window_frames"])
    plateau_span = int(cfg["detection"]["jump_plateau_max_span_frames"])
    dom_jumps = suspect_plateau(pts.jumps(f"{dom_side}_wrist"),
                                pts.joint(f"{dom_side}_wrist"), diag_filled, plateau_span)
    off_jumps = suspect_plateau(pts.jumps(f"{off_side}_wrist"),
                                pts.joint(f"{off_side}_wrist"), diag_filled, plateau_span)
    n_plateau = sum(dom_jumps) - sum(pts.jumps(f"{dom_side}_wrist"))

    # THE TWO-MODE FLIP, which neither of the filters above can see. the pose stage's gate needs one
    # impossible step and suspect_plateau needs two of its flags to bracket a run; on
    # the 60 fps reference clip the wrist alternates between two positions ~45 px apart with NO flag raised
    # at all, at 0.44-0.66 confidence. It produced s004's 8.85 body-lengths/s "strike" and,
    # through it, an inverted swing axis and a withheld phase split. The separating quantity
    # is the residual against a line fitted to the NEIGHBOURING frames with this frame left
    # out, which is blind to speed by construction - see lib/wrist_spike.py for the two
    # measured populations and why forearm length, confidence and speed all fail to separate
    # them.
    dom_flips = wrist_spike.flag_flips(pts.joint(f"{dom_side}_wrist"), diag_filled)
    off_flips = wrist_spike.flag_flips(pts.joint(f"{off_side}_wrist"), diag_filled)
    n_flip_dom = sum(1 for i, f in enumerate(dom_flips) if f and not dom_jumps[i])
    # How much was withheld is a finding in its own right, not a detail to bury: past this
    # fraction the hitting-hand track is unusable rather than cleaned, and a stroke measured
    # from it should be read as unmeasurable. Published, and printed below.
    flip_unusable_dom = wrist_spike.flagged_fraction_exceeded(
        pts.joint(f"{dom_side}_wrist"), diag_filled)
    dom_jumps = [a or b for a, b in zip(dom_jumps, dom_flips)]
    off_jumps = [a or b for a, b in zip(off_jumps, off_flips)]

    # The POSITION is blanked, not only the speed sample. Masking the speed alone would leave
    # the wrong position readable by everything that asks where the hand was - the lateral
    # offset that now decides forehand vs backhand, the swing axis, the contact refinement -
    # so the flip would keep deciding the stroke type while looking filtered. Blanked rather
    # than corrected: an interpolated position becomes an interpolated velocity, which is the
    # failure this whole filter exists to avoid.
    for name, flags in ((f"{dom_side}_wrist", dom_flips), (f"{off_side}_wrist", off_flips)):
        col = pts.joint(name)
        for i, f in enumerate(flags):
            if f:
                col[i] = None
    dom_speed = speed_series(pts.joint(f"{dom_side}_wrist"), diag_filled, dt_s,
                             smooth_w, dom_jumps)
    off_speed = speed_series(pts.joint(f"{off_side}_wrist"), diag_filled, dt_s,
                             smooth_w, off_jumps)

    peaks, det_stats = detect_peaks(dom_speed, fps, cfg, dom_jumps,
                                    wrist=pts.joint(f"{dom_side}_wrist"))
    facing_sign, facing_agree = clip_facing_sign(pts)
    px_per_m, scale_info = estimate_px_per_m(
        pts, stature, anthro, float(cfg["metric_scale"]["segment_length_percentile"]))

    strokes = []
    for si, peak in enumerate(peaks):
        # A STROKE'S WINDOW MAY NOT REACH PAST ITS NEIGHBOURING PEAKS.
        #
        # segment_phases walks outward from the peak until the speed drops to a trough, bounded only by
        # max_wind_up_s / max_follow_through_s. When two strikes are close and the speed never troughs
        # between them, both windows swallow the gap and each one ends up containing the OTHER stroke's
        # contact frame. Measured on the 60 fps reference clip: s033 spanned f6837-6919 while s034's contact sits at
        # f6914, and s003 spanned f867-985 containing s004's contact at f972 - overlaps of 78 and 86
        # frames.
        #
        # That is not a cosmetic overlap. Every cue is a statistic over a window: the grip fraction is
        # measured across the takeback, the racket offset across the contact window. s033's grip was
        # therefore measured partly over s034's swing, and s033 is the one stroke whose published type
        # disagrees with its own racket reading. A cue computed over another stroke's motion is not a
        # weak cue, it is a cue about the wrong event.
        #
        # THE PAIRS ARE STILL TWO REAL STRIKES, so the fix is to the spans and not to the count: the
        # contacts are 0.58 s and 0.72 s apart, both beyond the 0.5 s refractory interval the detector
        # already enforces, and the duplicate-peak merge below catches the genuine one-strike-two-peaks
        # case by relocated contact frame. Bounding at the midpoint would be the tidier-looking choice
        # but would cut real follow-through; bounding AT the neighbouring peak takes only what provably
        # belongs to the other stroke.
        lo_b = peaks[si - 1] + 1 if si > 0 else 0
        hi_b = peaks[si + 1] - 1 if si + 1 < len(peaks) else n - 1
        seg = segment_phases(dom_speed, peak, fps, cfg, (lo_b, hi_b))
        cls = classify_stroke(pts, seg, dom_side, off_side, facing_sign, facing_agree,
                              fps, cfg, dom_speed, off_speed)
        # An overhead action's contact is the highest reach, not the speed peak.
        contact_source = "dominant_wrist_speed_peak"
        contact_evidence = None
        hw = int(cfg["phase_segmentation"]["contact_half_width_frames"])
        if cls["stroke_type"] == "serve":
            refined, contact_source = refine_overhead_contact(pts, seg, dom_side, fps, cfg)
            if refined != seg["contact"]:
                seg = {**seg, "contact": refined,
                       "contact_start": max(seg["start"], refined - hw),
                       "contact_end": min(seg["end"], refined + hw)}
        else:
            # CONTACT IS WHERE THE BALL MEETS THE RACKET, on the strokes where the ball can be
            # seen. Groundstrokes only: the serve's contact rule is the highest reach and its phase
            # split are the serve rule's own, and both are left exactly as they were.
            refined, contact_source, contact_evidence = refine_contact_on_ball(
                seg, frames, equip, cfg, fps)
            if refined != seg["contact"]:
                seg = {**seg, "contact": refined,
                       "contact_start": max(seg["start"], refined - hw),
                       "contact_end": min(seg["end"], refined + hw)}
                # THE SIDE IS RE-MEASURED ON THE CORRECTED WINDOW, because the side is measured
                # OVER the contact window and that window has just moved. Leaving the first pass's
                # answer would mean publishing a stroke whose contact frame is the strike and whose
                # forehand/backhand call was read 5 frames away from it - the arm sweeps across the
                # body in that time, which is the whole reason the offset was unreliable in the
                # first place. Both labels are kept below so a flip caused by the relocation is
                # visible rather than silent.
                cls2 = classify_stroke(pts, seg, dom_side, off_side, facing_sign, facing_agree,
                                       fps, cfg, dom_speed, off_speed)
                if cls2["stroke_type"] == "serve":
                    # Out of scope by construction: this branch is groundstrokes, and the serve
                    # rules are not being changed. Shifting contact by a few frames moved the toss
                    # lookback enough to trip the serve test, which is a statement about the test's
                    # sensitivity and not evidence that this stroke is a serve. Pass one stands.
                    cls = {**cls, "contact_reclassify_rejected":
                           "the re-measured window classified as serve; the serve rules are out of "
                           "scope for the ball-contact relocation, so the original type stands"}
                else:
                    before = cls["stroke_type"]
                    cls = {**cls2, "type_before_ball_contact_refinement": before,
                           "type_changed_by_ball_contact": before != cls2["stroke_type"]}
        # THE CONFIDENCE GATE CANNOT UNDO A MEASURED SIDE. It exists for a type that was
        # inferred from weak evidence, and under the rule there is no such type any more:
        # either the side of the body the ball was struck on was measured, in which case
        # it decides the label outright, or it was not, in which case classify_stroke has
        # already returned 'unclassified' and there is nothing here to withhold. Leaving
        # the gate in front of a measured side turned 10 of that pipeline's 39 strokes into
        # 'unclassified' on a narrow margin - including a backhand whose direction was
        # independently confirmed correct.
        if not cls.get("side_measured") and cls["stroke_type"] != "serve" \
                and cls["confidence"] < float(cfg["classification"]["min_confidence_to_emit"]):
            cls["stroke_type_withheld"] = cls["stroke_type"]
            cls["stroke_type"] = "unclassified"
        conf_subj = (confirm_subject(tracks, primary, seg, dom_side, cfg)
                     if cfg["subject_confirmation"]["enabled"] else None)

        # Contact speed as a windowed statistic, never the single peak frame.
        #
        # A one-frame difference turns any localisation error straight into
        # speed: at 146 px/m and 60 fps, a 5 px wrist wobble fabricates 2.05 m/s.
        # At contact the wrist is motion-blurred (confidence drops to ~0.40),
        # so that error is largest exactly where the peak is read. Measured on
        # clip B (backhand set), the single-frame peak gave backhands 12.9-18.5 m/s
        # against forehands at 7.6-9.2 for the same athlete - not a real
        # difference, since the median over +-3 frames puts them at 3.2-4.0 and
        # 3.5-4.1 bbox-diagonals/s respectively.
        sw = cfg["detection"]["contact_speed_window_frames"]
        lo_w, hi_w = max(0, peak - sw), min(n - 1, peak + sw)
        win = [dom_speed[j] for j in range(lo_w, hi_w + 1) if dom_speed[j] is not None]
        peak_body = nanpct(win, float(cfg["detection"]["contact_speed_percentile"])) or 0.0
        peak_single = dom_speed[peak] or 0.0
        # A genuine velocity barely changes when the differencing baseline
        # widens; a jitter-dominated one collapses as the noise averages out.
        # Forehands drifted 15% from a 1-frame to a 7-frame baseline while the
        # affected backhands fell 66%.
        wide = speed_over_baseline(pts.joint(f"{dom_side}_wrist"), peak,
                                   int(cfg["detection"]["speed_baseline_frames"]),
                                   dt_s, diag_med)
        jitter_ratio = (peak_single / wide) if wide else None
        max_jr = float(cfg["detection"]["max_speed_baseline_ratio"])
        jitter_suspect = bool(jitter_ratio and jitter_ratio > max_jr)
        if jitter_suspect and wide:
            # Fall back to the wide-baseline estimate: it is the one that does
            # not inherit single-frame localisation error.
            peak_body = min(peak_body, wide)
        peak_px_s = peak_body * diag_med
        # Speed relative to the clip's own fastest stroke. A window holding only
        # one real stroke drags the percentile gate down, letting slow non-stroke
        # motion through: on clip D (serve set) a ball-feed at 2.09 bbox-diag/s
        # passed a 1.94 gate while the genuine serve peaked at 5.21 - a 2.5x
        # difference. Rather than loosen or tighten detection globally, each
        # stroke reports where it sits in that spread so a consumer can require
        # full-speed strokes when it matters.
        ref_peak = det_stats.get("reference_peak_body_per_s") or 0.0
        rel_speed = (peak_body / ref_peak) if ref_peak else None
        # A stroke touching the analysed boundary is cut off: its wind-up or
        # follow-through is missing, so duration and end-of-swing metrics are
        # incomplete. Flag rather than drop - the contact itself is still valid.
        truncated = []
        if seg["start"] <= 0:
            truncated.append("wind_up_cut_by_window_start")
        if seg["end"] >= n - 1:
            truncated.append("follow_through_cut_by_window_end")
        strokes.append({
            "stroke_id": f"{clip_id}_s{si:03d}",
            "stroke_type": cls["stroke_type"],
            "two_handed": cls["two_handed"],
            "type_confidence": cls["confidence"],
            "type_evidence": cls["evidence"],
            # Hoisted out of the cues because a reader deciding whether to trust a
            # forehand/backhand label needs both of these at the top level, and because
            # the folders and the dashboard filter on them.
            "side_measured": cls.get("side_measured", False),
            "struck_side_of_body": struck_side(cls),
            "side_margin_trunk_lengths": (cls["cues"] or {}).get("side_margin_trunk_lengths"),
            "near_midline": cls.get("near_midline", False),
            "_type_rule": "forehand vs backhand is decided by which side of the "
                          "player's own body the ball was struck on: dominant side = "
                          "forehand, non-dominant side = backhand. Reversed "
                          "automatically for a left-hander, because the axis is signed "
                          "by the player's own dominant shoulder. Running, reaching, "
                          "direction changes and one or two hands on the racket do not "
                          "affect it",
            "start_frame": frames[seg["start"]]["frame_idx"],
            "contact_frame": frames[seg["contact"]]["frame_idx"],
            "end_frame": frames[seg["end"]]["frame_idx"],
            "start_time_s": round(ts_ms[seg["start"]] / 1000.0, 3),
            "contact_time_s": round(ts_ms[seg["contact"]] / 1000.0, 3),
            "end_time_s": round(ts_ms[seg["end"]] / 1000.0, 3),
            "phases": {
                PHASE_WIND_UP: [frames[seg["start"]]["frame_idx"],
                                frames[max(seg["start"], seg["contact_start"] - 1)]["frame_idx"]],
                PHASE_CONTACT: [frames[seg["contact_start"]]["frame_idx"],
                                frames[seg["contact_end"]]["frame_idx"]],
                # When the stroke is cut off at contact there is no follow-through
                # to report. min(end, contact_end+1) used to clamp the start back
                # onto contact_end, producing a one-frame window [end, end] that
                # overlapped contact and, in the timeline below, overwrote the
                # contact label on the contact frame itself (observed on two clips
                # during development). An absent phase is null, not a degenerate
                # window - truncation_flags already records why it is missing.
                PHASE_FOLLOW: ([frames[seg["contact_end"] + 1]["frame_idx"],
                                frames[seg["end"]]["frame_idx"]]
                               if seg["contact_end"] < seg["end"] else None),
            },
            "contact_wrist_speed": {
                "bbox_diagonals_per_s": round(peak_body, 3),
                "px_per_s": round(peak_px_s, 1),
                "m_per_s": round(peak_px_s / px_per_m, 2) if px_per_m else None,
                "in_image_plane_only": True,
                "statistic": (f"p{cfg['detection']['contact_speed_percentile']:g}"
                              f" within +-{sw} frames of contact"),
                "single_peak_frame_bbox_diag_per_s": round(peak_single, 3),
                "wide_baseline_bbox_diag_per_s": (round(wide, 3) if wide else None),
                "baseline_frames": int(cfg["detection"]["speed_baseline_frames"]),
                "single_to_wide_ratio": (round(jitter_ratio, 2) if jitter_ratio
                                         else None),
                "speed_jitter_suspect": jitter_suspect,
                "_jitter_note": ("A genuine velocity is nearly baseline-independent "
                                 "over a short window; a jitter-dominated one "
                                 "collapses as the differencing baseline widens. "
                                 "When single_to_wide_ratio exceeds "
                                 f"{max_jr}, the wide-baseline value is used because "
                                 "it does not inherit single-frame localisation "
                                 "error, and this flag is set."),
                "evidence": "body_scale_normalised" if px_per_m else "pixel_only",
                "_unit_note": "the normalising 'body length' is the person's bbox "
                              "diagonal, NOT stature; on this data that diagonal "
                              "measured 1.77-1.85 m against a true 1.80 m stature, "
                              "which independently corroborates the Winter-2009 "
                              "px-per-metre estimate to within 1-3%",
                "_what_this_is_not": "this is WRIST speed projected into the image "
                                     "plane, not racket-head speed and not a 3D "
                                     "speed. The racket extends beyond the wrist so "
                                     "racket speed is higher; motion toward or away "
                                     "from the camera is invisible, so the true 3D "
                                     "speed is higher again. Both make this a LOWER "
                                     "BOUND.",
                "_do_not_benchmark_against_vendor_wrist_speeds": (
                    "Wrist-speed fields published by commercial tracking systems are "
                    "not necessarily the same quantity as this one, and are not a "
                    "safe reference to validate against. Check any such field for "
                    "internal consistency first - against the ball speed recorded on "
                    "the same row, and for a physically impossible upper tail - "
                    "before treating it as ground truth for a swing speed."),
            },
            "dominant_side": dom_side,
            # Why this peak survived detection, carried on the stroke rather than
            # left in stroke_meta keyed by list position: for overhead actions
            # contact_frame is relocated away from the speed peak, so nothing on
            # the stroke record can be used to look the evidence back up.
            "peak_evidence": {
                "speed_peak_frame": frames[peak]["frame_idx"],
                "travel_ratio": det_stats.get("travel_ratios", {}).get(str(peak)),
                "min_travel_ratio_required": det_stats.get("min_travel_ratio"),
                "peak_width_s": det_stats.get("peak_widths_s", {}).get(str(peak)),
                "_width_note": "reported only - width no longer filters, see "
                               "config _min_peak_width_demoted_note",
            },
            "contact_frame_source": contact_source,
            # WHY THIS STROKE'S CONTACT FRAME IS WHERE IT IS, per stroke, including when it did NOT
            # move. A relocated contact and a contact left on the speed peak because no ball was
            # visible are different claims about the same field, and a dashboard showing them side
            # by side with no distinction would present a guess and a measurement identically.
            "contact_on_ball": contact_evidence,
            "type_before_ball_contact_refinement": cls.get("type_before_ball_contact_refinement"),
            "type_changed_by_ball_contact": cls.get("type_changed_by_ball_contact", False),
            "speed_rel_to_clip_reference_peak": round(rel_speed, 2) if rel_speed else None,
            "full_speed_stroke": bool(rel_speed and rel_speed >= float(
                cfg["detection"]["full_speed_frac_of_reference_peak"])),
            "truncated": truncated,
            "span_clamped_to_minimum": seg.get("span_clamped_to_minimum", False),
            "usable_for_duration_metrics": not truncated
                                           and not seg.get("span_clamped_to_minimum"),
            "subject_confirmation": conf_subj,
            "cues": cls["cues"],
        })

    # Overhead contact relocation can collapse two speed peaks onto ONE physical
    # strike: the refractory check runs on raw peaks, before relocation, so two
    # peaks 12 frames apart can both resolve to the same highest-reach frame.
    # Measured on clip E (serve set): s003 (f909-970-984) and s004 (f921-970-995) are
    # one serve counted twice. Keep the wider-spanning / faster of the pair.
    merged, dropped_dup = [], []
    for s, pk in zip(strokes, peaks):
        dup_of = next((m for m, _ in merged
                       if m["contact_frame"] == s["contact_frame"]), None)
        if dup_of is None:
            merged.append((s, pk))
            continue
        keep_new = (s["contact_wrist_speed"]["bbox_diagonals_per_s"]
                    > dup_of["contact_wrist_speed"]["bbox_diagonals_per_s"])
        loser, winner = (dup_of, s) if keep_new else (s, dup_of)
        if keep_new:
            merged = [(s, pk) if m is dup_of else (m, p) for m, p in merged]
        winner.setdefault("merged_duplicate_peaks", []).append({
            "dropped_stroke_id": loser["stroke_id"],
            "dropped_span": [loser["start_frame"], loser["end_frame"]],
            "reason": "same_relocated_contact_frame",
            "_note": "two speed peaks resolved to one highest-reach contact; "
                     "one physical strike, so the slower peak is dropped",
        })
        dropped_dup.append(loser["stroke_id"])
    if dropped_dup:
        strokes = [m for m, _ in merged]
        peaks = [p for _, p in merged]
        for i, s in enumerate(strokes):     # renumber so ids stay contiguous
            s["stroke_id"] = f"{clip_id}_s{i:03d}"

    # Segments that are MEASURABLY not groundstrokes: a racket carried below the hip for the whole
    # span, or a moment inside a continuous run that was published twice. Applied before the reviewed
    # list because these are measurements and that list is human judgement - a segment a rule can
    # explain should not need a person's name on it. Both mechanisms renumber, so they run back to back
    # and the renumbering happens once, below.
    not_strokes = not_a_stroke_reasons(strokes, pts, equip, frames, cfg, fps)
    removed_measured = []
    if not_strokes:
        for s in strokes:
            r = not_strokes.get(s["stroke_id"])
            if r:
                removed_measured.append({
                    "stroke_id": s["stroke_id"],
                    "span": [s["start_frame"], s["end_frame"]],
                    "contact_frame": s["contact_frame"],
                    "published_type_before_removal": s.get("stroke_type"),
                    **r,
                    "_basis": "measured, not reviewed - see not_a_stroke_reasons",
                })
        strokes = [s for s in strokes if s["stroke_id"] not in not_strokes]
        if verbose:
            for r in removed_measured:
                print(f"    not a stroke {r['span']}  was {r['published_type_before_removal']}"
                      f"  ({r['rule']})")

    # Segments a human watched and rejected as not strokes at all. Applied here - after the duplicate
    # merge, before the phase timeline and the counts - so the ids are renumbered exactly once and
    # nothing downstream ever sees the rejected windows.
    strokes, rej = apply_reviewed_rejections(strokes, clip_id, cfg["classification"])
    reviewed_removed, reviewed_unmatched = (rej or [[], []])
    if reviewed_removed:
        # `peaks` is not read past this point (its last use is the duplicate merge above), so it is
        # deliberately NOT re-filtered here - a parallel list trimmed to look aligned when nothing
        # aligns it would be a trap for the next edit.
        for i, s in enumerate(strokes):
            s["stroke_id"] = f"{clip_id}_s{i:03d}"
        if verbose:
            for r in reviewed_removed:
                print(f"    reviewed-rejected {r['span']}  was {r['published_type_before_removal']}"
                      f"  ({r['reason']})")
    for u in reviewed_unmatched:
        print(f"    [WARN] reviewed rejection {u.get('start_frame')}-{u.get('end_frame')} "
              f"matched NO stroke - it did not apply")

    # per-frame phase timeline, read back off each stroke's own phase windows.
    #
    # It must NOT recompute segment_phases from the raw speed peak. For serves and
    # smashes the contact is relocated from the speed peak to the highest reach
    # (see refine_overhead_contact above), and only the stroke record carries the
    # relocated windows. Recomputing put a 60 fps clip's contact phase at f249-253 with
    # follow_through starting at f254 - the stroke's own contact_frame - so every
    # rendered overlay labelled the moment of impact "FOLLOW THROUGH". Deriving
    # the timeline from the windows makes the two agree by construction.
    idx_of = {f["frame_idx"]: j for j, f in enumerate(frames)}
    phase_of = [PHASE_NONE] * n
    for s in strokes:
        for name in (PHASE_WIND_UP, PHASE_CONTACT, PHASE_FOLLOW):
            win = s["phases"][name]
            if win is None:          # phase absent (stroke cut off at contact)
                continue
            a, b = win
            ja, jb = idx_of.get(a), idx_of.get(b)
            if ja is None or jb is None:
                continue
            for j in range(ja, jb + 1):
                phase_of[j] = name

    counts: dict[str, int] = {}
    for s in strokes:
        counts[s["stroke_type"]] = counts.get(s["stroke_type"], 0) + 1

    # held-out filename ground truth
    expected = expected_type(clip_id, cfg)
    gs = [s for s in strokes if s["stroke_type"] != "unclassified"]
    fs = [s for s in gs if s["full_speed_stroke"]]

    def _match(subset):
        # No volley_ prefix to strip any more: the only types are forehand, backhand,
        # serve and unclassified.
        return sum(1 for s in subset if s["stroke_type"] == expected)

    agree = _match(gs) if expected else None
    validation = {
        "expected_type_from_filename": expected,
        "_expected_is_held_out": True,
        "n_classifiable": len(gs),
        "n_matching_expected": agree,
        "accuracy_vs_filename": round(agree / len(gs), 3) if expected and gs else None,
        "n_full_speed": len(fs),
        "n_full_speed_matching": _match(fs) if expected else None,
        "accuracy_full_speed_only": (round(_match(fs) / len(fs), 3)
                                     if expected and fs else None),
        "_full_speed_note": "restricting to full-speed strokes removes soft "
                            "non-stroke motion (ball feeds, practice swings) that "
                            "the detection gate cannot separate on speed alone",
        "_note": "filename labels describe the drill, so a clip of forehand "
                 "drills may still legitimately contain a stray other stroke; "
                 "this is an accuracy indicator, not a hard error count",
    }

    out = {
        "schema": "tennisstroke_strokes_v1",
        "clip_id": clip_id,
        "subject_id": subject_id,
        "dominant_side": dom_side,
        "view_class": pose_meta.get("view_class") or clip.get("view_class"),
        "fps": fps,
        "frames_analysed": n,
        "primary_track_id": primary,
        "n_strokes": len(strokes),
        "stroke_type_counts": counts,
        "not_a_stroke_removals": {
            "n_removed": len(removed_measured),
            "removed": removed_measured,
            "_basis": "measured: a racket carried below the hip line for the whole span, or a moment "
                      "inside a continuous run that was also published as a neighbouring stroke",
            "_rules": "carried_racket_max_frac_of_span_below_hip and unplanted_feet_max_tl_per_s in "
                      "config classification; both scored against every published stroke with the "
                      "false-positive count printed, in the calibration harness and the calibration harness",
        },
        "reviewed_rejections": {
            "n_removed": len(reviewed_removed),
            "removed": reviewed_removed,
            "n_entries_that_matched_nothing": len(reviewed_unmatched),
            "entries_that_matched_nothing": reviewed_unmatched,
            "_basis": "human review of rendered frames; NOT a measured threshold",
            "_why_not_a_threshold": "five measured quantities were tested and none separates these "
                                    "segments from the real strokes - see apply_reviewed_rejections",
        },
        "strokes": strokes,
    }
    meta = {
        "schema": "tennisstroke_stroke_meta_v1",
        "clip_id": clip_id,
        "stage": "S3_stroke_detect",
        "subject_id": subject_id,
        "stature_m": stature,
        "dominant_side": dom_side,
        "handedness_source": subj.get("handedness_source") or subj.get("handedness_measurement", {}).get("method"),
        "detection": det_stats,
        "body_scale": {"median_bbox_diagonal_px": round(diag_med, 1)},
        "spike_masking": {
            "s2_flagged_dominant_wrist": sum(pts.jumps(f"{dom_side}_wrist")),
            "plateau_frames_added_by_s3": n_plateau,
            "two_mode_flip_frames_added_by_s3": n_flip_dom,
            "flip_cross_step_limit_bbox_diagonals": wrist_spike.MIN_CROSS,
            "dominant_wrist_track_unusable": flip_unusable_dom,
            "speed_samples_usable": sum(1 for v in dom_speed if v is not None),
            "_note": "the pose stage flags impossible displacements; the classify stage additionally masks the "
                     "held-wrong-position frames between an out-and-back jump. "
                     "Masked frames produce no speed sample at all rather than a "
                     "fabricated one.",
            "_two_mode_flip_note": (
                "the third filter, and the one that caught the 60 fps reference clip's s004: a wrist "
                "alternating between two positions ~45 px apart at mid confidence with no "
                "the pose stage flag raised, so neither of the other two could see it. Detected as a step "
                "ACROSS the hand's own direction of travel - a mode switch moves the joint "
                "sideways off its path, a real hand moves along it - which is blind to speed, "
                "and speed is what cannot work here because the wrist at contact is the "
                "fastest thing in the clip. The stretch between the step off the path and the "
                "step back is withheld whole, because inside the wrong mode the frames are "
                "smooth and agree with each other exactly as a real path would. Both the "
                "position and the speed sample are withheld. Calibration, the measured "
                "populations, and why confidence, forearm length, speed and "
                "agreement-with-neighbours each fail to separate them, are in "
                "scripts/lib/wrist_spike.py"),
        },
        "metric_scale": {"px_per_m": round(px_per_m, 2) if px_per_m else None, **scale_info},
        "facing": {"clip_facing_sign": facing_sign, "frame_agreement": round(facing_agree, 3),
                   "_note": "sign of right_shoulder.x - left_shoulder.x over the clip; "
                            "low agreement means a near-side-on view where the "
                            "forehand/backhand axis is genuinely ambiguous"},
        "tracks": {"n_tracks": len(tracks), "flicker_tracks_discarded": flicker,
                   "min_track_lifetime_frames": min_life},
        "racket_track": {
            **racket_info,
            "_why_published": (
                "the side cue prefers the racket over the wrist, so whether the racket was "
                "actually available has to be readable from the output. If the equipment stage has not run, "
                "assignments is absent or zero and every stroke silently falls back to the "
                "wrist - which would reproduce the exact bug the racket cue exists to fix "
                "while every published number still looked reasonable. Count this, do not "
                "trust it."),
        },
        "phase_frame_counts": {p: phase_of.count(p) for p in
                               (PHASE_NONE, PHASE_WIND_UP, PHASE_CONTACT, PHASE_FOLLOW)},
        "validation": validation,
        "quality": {
            "n_truncated_by_window": sum(1 for s in strokes if s["truncated"]),
            "n_span_clamped": sum(1 for s in strokes if s["span_clamped_to_minimum"]),
            "n_usable_for_duration_metrics": sum(1 for s in strokes
                                                 if s["usable_for_duration_metrics"]),
            "n_contested_subject": sum(1 for s in strokes
                                       if (s.get("subject_confirmation") or {}).get("contested")),
            "pose_window": pose_meta.get("window"),
        },
        "config_used": str((CONFIG / "tennis_strokes.json").relative_to(ROOT)),
    }
    phases_doc = {
        "schema": "tennisstroke_phases_v1",
        "clip_id": clip_id,
        "phases": list((PHASE_NONE, PHASE_WIND_UP, PHASE_CONTACT, PHASE_FOLLOW)),
        "frame_idx": [fr["frame_idx"] for fr in frames],
        "phase": phase_of,
        "dominant_wrist_speed_body_per_s": [round(v, 4) if v is not None else None
                                            for v in dom_speed],
    }

    (cdir / "strokes.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (cdir / "stroke_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    (cdir / "phases.json").write_text(json.dumps(phases_doc, indent=1), encoding="utf-8")

    if verbose:
        for s in strokes:
            c = s["subject_confirmation"] or {}
            print(f"      {s['stroke_id'][-4:]}  {s['stroke_type']:16s} "
                  f"conf={s['type_confidence']:.2f}  "
                  f"f{s['start_frame']}-{s['contact_frame']}-{s['end_frame']}  "
                  f"{s['contact_wrist_speed']['bbox_diagonals_per_s']:.2f} bd/s"
                  f"{'  [CONTESTED]' if c.get('contested') else ''}")
    return {**out, "_meta": meta}


def expected_type(clip_id: str, cfg: dict) -> str | None:
    low = clip_id.lower()
    for token, label in cfg["validation"]["filename_label_map"].items():
        if token in low:
            return label
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(OUT / "manifest.json"))
    ap.add_argument("--config", default=str(CONFIG / "thresholds.json"))
    ap.add_argument("--subjects", default=str(CONFIG / "subjects.json"))
    ap.add_argument("--sportconfig", default=str(CONFIG / "anthropometrics.json"))
    ap.add_argument("--clip", action="append", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--two-handed-backhand", action="store_true",
                    help="let a two-handed grip decide the side when the racket is on the midline. "
                         "Only set this if the player plays a TWO-handed backhand and a ONE-handed "
                         "forehand - see _two_handed_override_is_opt_in in the config")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    cfg = load_json(Path(args.config))
    # A CLI FLAG MAY ONLY TURN THIS ON, NEVER OFF. Written into the in-memory config so the rule
    # reads it from one place, and one-directionally so that a config file which has deliberately
    # enabled the override is not silently disabled by the absence of a flag.
    if args.two_handed_backhand:
        cfg["classification"]["two_handed_backhand_side_override_enabled"] = True
    subjects = load_json(Path(args.subjects))
    manifest = load_json(Path(args.manifest))
    anthro = load_json(Path(args.sportconfig))["anthropometrics"]

    print("tennisstroke.classify - stroke detection + phase segmentation")
    print(f"  taxonomy : {cfg['canonical_stroke_types']}")
    print(f"  phases   : {cfg['phases']}")
    print(f"  anthro   : Winter 2009 via {Path(args.sportconfig).name} "
          f"({len(anthro['segments'])} segments, read-only)")

    by_id = {c["clip_id"]: c for c in manifest["clips"]}
    if args.all:
        clips = [c for c in manifest["clips"] if (OUT / c["clip_id"] / "joints.json").exists()]
    else:
        clips = [by_id[c] for c in args.clip if c in by_id]
    if not clips:
        print("  no clip has a joints.json - run `python -m tennisstroke.pose` first")
        return 1
    print(f"  clips    : {len(clips)} with the pose stage pose output\n")

    results, t0 = [], time.time()
    for i, clip in enumerate(clips, 1):
        print(f"  [{i}/{len(clips)}] {clip['clip_id']}", flush=True)
        try:
            r = process_clip(clip, cfg, subjects, anthro, verbose=args.verbose)
        except Exception as exc:  # keep going; report honestly at the end
            print(f"      FAILED: {type(exc).__name__}: {exc}", flush=True)
            results.append({"clip_id": clip["clip_id"], "error": f"{type(exc).__name__}: {exc}"})
            continue
        if r is None:
            print("      skipped (no joints.json)", flush=True)
            continue
        if "error" in r:
            print(f"      {r['error']}", flush=True)
            results.append(r)
            continue
        m = r["_meta"]
        v = m["validation"]
        print(f"      {r['n_strokes']} strokes  {r['stroke_type_counts']}", flush=True)
        print(f"      gate={m['detection']['speed_gate_body_per_s']} bl/s  "
              f"rejected={m['detection']['rejected_peaks']}  "
              f"px/m={m['metric_scale']['px_per_m']}", flush=True)
        if v["accuracy_vs_filename"] is not None:
            extra = ""
            if v["accuracy_full_speed_only"] is not None:
                extra = (f"  |  full-speed only: {v['n_full_speed_matching']}/"
                         f"{v['n_full_speed']} ({v['accuracy_full_speed_only']:.0%})")
            print(f"      vs filename '{v['expected_type_from_filename']}': "
                  f"{v['n_matching_expected']}/{v['n_classifiable']} "
                  f"({v['accuracy_vs_filename']:.0%}){extra}", flush=True)
        results.append(r)

    ok = [r for r in results if "error" not in r]
    print(f"\n  done in {time.time() - t0:.1f}s - {len(ok)}/{len(results)} clips, "
          f"{sum(r['n_strokes'] for r in ok)} strokes total")
    for r in ok:
        contested = sum(1 for s in r["strokes"]
                        if (s.get("subject_confirmation") or {}).get("contested"))
        if contested:
            print(f"  ! {r['clip_id']}: {contested} stroke(s) contested by another "
                  f"tracked person - review before trusting their metrics")
    return 0


if __name__ == "__main__":
    sys.exit(main())
