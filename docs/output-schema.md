# Output schema

Everything lands in `out/data/outputs/<clip>/`. This page describes the two files you'll actually
read: `strokes.json` (the answer) and `joints.json` (the body track).

---

## `strokes.json`

```json
{
  "schema": "tennisstroke_strokes_v1",
  "clip_id": "my_video",
  "subject_id": "subject",
  "dominant_side": "right",          // echoed back from --handedness, so the output states its own assumption
  "view_class": "unverified",
  "fps": 59.94,
  "frames_analysed": 1200,
  "primary_track_id": 1,
  "n_strokes": 6,
  "stroke_type_counts": { "forehand": 6 },
  "strokes": [ { ... } ]
}
```

`dominant_side` is worth checking first on any surprising result: if it doesn't match the player, every
forehand and backhand in the file is inverted.

### Per stroke — the fields to read first

| Field | Type | Meaning |
|---|---|---|
| `stroke_id` | str | `<clip>_s000`, `_s001`, … **Renumbered on every run.** Join on frame spans, not on this |
| `stroke_type` | str | `forehand` \| `backhand` \| `serve` \| `unclassified` |
| `type_confidence` | float | 0.25–1.0. See [Confidence](#confidence) — a low value is not a failure |
| `start_frame` / `contact_frame` / `end_frame` | int | frame indices into the source video |
| `start_time_s` / `contact_time_s` / `end_time_s` | float | the same, in seconds, from decoder timestamps |
| `two_handed` | bool | both hands on the racket through the swing into the ball |
| `phases` | dict | `wind_up` / `contact` / `follow_through`, each `[first_frame, last_frame]` |

### Per stroke — the fields that tell you whether to believe it

| Field | Meaning |
|---|---|
| `side_measured` | **`false` means the side was not measured.** For `unclassified`, always false |
| `struck_side_of_body` | `dominant` / `non_dominant` / `null` — the raw finding, before handedness is applied |
| `side_margin_trunk_lengths` | how far from the body midline the strike was. Under 0.35 = the tool is genuinely unsure |
| `near_midline` | true when that margin is inside 0.35 |
| `full_speed_stroke` | false = a ball feed or a practice swing, not a played stroke |
| `truncated` | the stroke was cut off by the start or end of the clip |
| `contact_frame_source` | `ball_at_racket` (best) / `wrist_speed_peak` / `highest_reach` (serves) |
| `usable_for_duration_metrics` | false when the span was clamped, so don't time it |
| `_type_rule` | the rule that produced the label, in words, in the file |

### `cues` — every measured value behind the label

The interesting ones:

| Cue | Meaning |
|---|---|
| `side_offset_source` | **which cue decided the side.** Present on every stroke: `racket_lateral_at_strike` (strong) / `lateral_at_strike_wrist_fallback` (weak — no racket detected) / `not_applicable_serve` / `none_measurable` |
| `side_offset_used` | the signed number that decided it, in trunk lengths. Positive = dominant side |
| `side_by_racket` / `side_by_wrist` | **both cues, even when they agree.** A pipeline that records only the winner can't be audited |
| `racket_lateral_at_strike` | racket-box offset from the midline. Forehands +0.49…+2.03, backhands −0.49…−1.38 |
| `lateral_at_strike` | the same for the wrist. Weaker: backhands read only −0.003…−0.32 |
| `lateral_axis_source` | `unavailable` means no shoulder axis, which is why a stroke is `unclassified` |
| `two_handed_frac_of_takeback` | fraction of the swing into the ball with both hands on the handle |
| `two_handed_confident` | false = the fraction landed in the 0.40–0.60 gap where it isn't evidence of either grip |
| `_grip_override_available_but_off` | present when `--two-handed-backhand` would have changed this label |
| fields starting `_` | prose explaining the neighbouring number, written for a human |

### Confidence

```
type_confidence = min(1, side_margin / 0.35) × axis_trust     floor 0.25
```

Serves are fixed at **0.85** — the toss-arm test is a two-condition boolean, not a margin, so there is
no distance to scale by.

A low confidence means **the strike was taken close to the body midline**, where the side genuinely is
close to a coin-flip. The label is still published, because withholding it would be less informative
than publishing it with an honest number attached. `unclassified` at 0.0 is the different case: nothing
was measurable at all.

---

## `joints.json` — the 2D body track

```json
{
  "schema": "tennisstroke_joints_v1",
  "clip_id": "my_video",
  "source_video": "my_video.mp4",
  "fps": 59.94,
  "frame_count": 1200,
  "keypoint_format": "coco_wholebody_133",
  "primary_track_id": 1,
  "frames": [
    {
      "frame_idx": 0,
      "timestamp_ms": 0.0,
      "persons": [
        {
          "track_id": 1,
          "bbox": [x0, y0, x1, y1],
          "keypoints": {
            "right_wrist": {
              "x": 0.63, "y": 0.41,          // normalised 0..1
              "x_px": 680, "y_px": 787,      // pixels in the DELIVERED frame
              "confidence": 0.91,
              "visible": true
            }
          }
        }
      ]
    }
  ]
}
```

Three things to know:

**`timestamp_ms` comes from the decoder, not from `frame_idx / fps`.** Phone clips record at
59.94–59.97 fps, not 60. Velocity is a derivative, so a timing assumption is a velocity error.

**`visible: false` can mean "measured, then rejected".** Keypoints that moved impossibly fast between
frames are flagged and masked. This matters: a wrist can teleport 254 px in one frame *while
confidence stays at 0.45*, so no confidence threshold catches it — only kinematics do. Without the
filter, `max()` over velocity returns the artefact rather than the real peak, which is the exact shape
of the "racket velocity 130+ m/s" class of bug in commercial systems.

**`primary_track_id` is the player being analysed.** The tracker is IoU-first with a centroid
fallback. Without a stable ID, "the player" silently swaps to the hitting partner mid-clip and the
segmentation is nonsense.

Pixels are in the **delivered** frame — after any rotation the container asked for. A portrait phone
clip stores 1920×1080 and delivers 1080×1920; these coordinates are in the latter.

---

## `stroke_meta.json` — read this when the answer surprises you

Records what was rejected and why: the speed gate that was used and whether it hit its floor, counts
per rejection reason (`refractory`, `prominence`, `implausible_jump`, `snap_back_trajectory`), the
pose coverage, and the per-clip validation block if the expected type was known.

It also carries `travel_ratios` — the measured net-travel-over-largest-step value for each accepted
peak (real strikes 2.01–5.15, pose artefacts 0.39–1.16) — and `min_travel_ratio`, the bar they were
held to. This is a clip-level diagnostic, not a per-stroke cue, which is why it lives here.

**When you get 0 strokes, this is the first file to open.**

## `ball_track.json`

Per frame inside the stroke windows: ball `cx/cy/r/conf/state` and the racket box.

`state` is `detected` (a real detection was accepted), `predicted` (**extrapolated, not observed**) or
`none`. The distinction is kept explicit so nothing downstream mistakes an extrapolation for a
measurement. Positions are **image-plane pixels only** — there is no metric scale here, because that
would need a court homography, which this package does not compute.
