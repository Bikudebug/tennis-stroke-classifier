# tennis-stroke-classifier

Give it a video of someone playing tennis. It gives you back **which strokes they played, when, and
what type each one was** — plus the **2D body track** (every joint, every frame) it measured them from.

That is the whole scope. No 3D, no mesh, no court detection, no camera calibration.

```bash
python -m tennisstroke.run my_video.mp4 --handedness right
```

```
tennisstroke - my_video.mp4
  1080x1920 delivered, 59.94 fps, 1200 frames
  right-handed, height not given (speeds will be indicative)

pose        ████████████ 1200 frames
classify (pass 1 - no racket yet, so the wrist decides the side)
equipment   (racket + ball, inside the stroke windows only)
classify (pass 2 - the racket decides the side; THIS is the output that ships)

==================================================================
6 stroke(s)
     6  forehand

  side decided by:
     6  racket_box_centre
==================================================================
```

---

## What it can tell you

| Output | Meaning |
|---|---|
| `forehand` | the racket was on the player's **dominant** side of their own body at contact |
| `backhand` | it was on the **other** side |
| `serve` | the dominant wrist went **above the head** *and* the other arm went up first (the toss) |
| `unclassified` | **no body axis was measurable.** This is a real answer, not a crash — see below |

Plus, per stroke: start / contact / end frame, a 4-phase segmentation
(`wind_up` → `contact` → `follow_through`), a confidence, whether both hands were on the racket, and
the measured feature values that produced the label.

Plus, for every frame of the video: 2D keypoints with confidence, a stable person track ID, and
`--annotate` writes a video with the skeleton drawn on so you can *watch* it rather than trust it.

## There is no model to train

The classifier is **rules over measured kinematic features**. No training set, no weights, no fitting.
Every threshold lives in [`tennisstroke/config/thresholds.json`](tennisstroke/config/thresholds.json)
and every one of them carries, *in the file, next to the value*, the measurement it came from and the
alternatives that were tried and rejected. That is the part of this repo worth reading.

Two public pretrained models do the *perception* (not the classification):

- **RTMPose** (via [`rtmlib`](https://github.com/Tau-J/rtmlib), ONNX) — the 2D skeleton
- **RT-DETR-L** (via [`ultralytics`](https://github.com/ultralytics/ultralytics)) — the racket and ball

Both download themselves on first run.

---

## Install

```bash
git clone https://github.com/Bikudebug/tennis-stroke-classifier
cd tennis-stroke-classifier
pip install -r requirements.txt
```

CPU is fine. `--device cuda` if you have a GPU and `onnxruntime-gpu` installed.

## Use

```bash
# the normal case
python -m tennisstroke.run clip.mp4 --handedness right

# left-handed player
python -m tennisstroke.run clip.mp4 --handedness left

# add real-world units (m/s speeds); needs the player's standing height
python -m tennisstroke.run clip.mp4 --handedness right --height 1.80

# watch the skeleton it measured
python -m tennisstroke.run clip.mp4 --handedness right --annotate

# ~20x faster, worse at forehand-vs-backhand (see below)
python -m tennisstroke.run clip.mp4 --handedness right --no-equipment
```

Results land in `out/data/outputs/<clip>/`:

| File | What's in it |
|---|---|
| `strokes.json` | **the answer** — one entry per stroke, with type, frames, phases, confidence, features |
| `joints.json` | the 2D body track: every joint, every frame, with confidence |
| `phases.json` | per-frame phase label |
| `stroke_meta.json` | provenance: which gate rejected what, and why |
| `ball_track.json` | racket + ball boxes inside the stroke windows |
| `annotated.mp4` | the skeleton overlay (with `--annotate`) |

### `--handedness` is required, on purpose

Forehand and backhand are decided by **which side of their own body** the racket was on, signed by the
dominant shoulder. So a wrong handedness doesn't blur the answer — it **inverts every groundstroke
label while leaving the confidence untouched**. Wrong *and* indistinguishable from right is the worst
failure available, so the tool refuses to start rather than assume. (Serves are unaffected: the
toss-arm test is symmetric. Which is exactly why the error is easy to miss.)

---

## How it decides — and how each threshold was set

**1. Find the candidate swings.** Dominant-wrist speed, normalised by the player's own bounding-box
diagonal so one threshold holds at any resolution or camera distance. The gate is **half the clip's own
98th-percentile peak speed** — relative, not absolute. A percentile of *all frames* is the wrong tool:
a rally clip is mostly recovery and waiting, and p80 of all frames measured 1.28 while real strokes
peaked at 4.3–7.9 body-lengths/s. An absolute floor of 1.8 stops a clip with no stroke in it from
manufacturing one.

**2. Reject pose artefacts, by trajectory.** A keypoint that teleports out and snaps back looks fast
but doesn't *travel*. **Travel ratio** = net wrist displacement over ±3 frames ÷ the largest single
step in that window. Measured on 16 peaks labelled by eye: genuine strikes **2.01–5.15**, pose
artefacts **0.39–1.16** — an empty gap of 0.85, no overlap.

> This replaced peak width (FWHM), which was **rejecting real strokes**. FWHM measures width at half
> the peak's *own* height, so the faster the strike the higher the bar: a genuine backhand at 8.71
> body-lengths/s was rejected as "too narrow", and the detector fell back to the *takeback* — racket
> still behind the head, ball not yet struck. A scale-dependent threshold on a scale-varying quantity.

**3. Serve, or groundstroke?** Serve needs **both**: the dominant wrist above the nose by ≥0.10 trunk
lengths on ≥3 frames, **and** the off-hand above the nose within a 1.5 s lookback. The **toss arm is
the discriminator** — a high forehand is overhead too. Overhead-ness is tested across the whole swing
window, not at the speed peak, because the peak lands *after* impact with the arm already dropping
(measured: the wrist sat 0.13 trunk lengths *below* head height at the peak, though fully extended
10 frames earlier).

**4. Forehand or backhand: measured on the racket, not the wrist.** Signed offset of the racket-box
centre from the body midline, on the dominant-shoulder axis, median over the contact window.

| Cue | Forehands | Backhands | Verdict |
|---|---|---|---|
| **racket** box centre | +0.49 … +2.03 TL | −0.49 … −1.38 TL | clean separation → **used** |
| wrist | — | only −0.003 … −0.32 TL | 15 of 37 strokes flip label if the window moves 2 frames → **fallback only** |

Every stroke records `side_offset_source`, so a wrist-decided label is never mistaken for a
racket-decided one.

**5. Contact is where the ball meets the racket** — the ball's direction reversal at the racket box —
not the speed peak. They differ by a **median of 5 frames** (83 ms at 60 fps). Measured box-to-box, not
centre-to-centre, because a racket box is long and thin, and gated on a fraction of the box diagonal
rather than absolute pixels.

**6. Things that are not strokes get removed.** A segment where the racket never rose above the hip is
someone *walking* (measured 0.96 of the span below the hip; the next highest of 33 real strokes was
0.36). Two overlapping detections of one continuous run are one event, not two.

**Confidence** = `min(1, margin / 0.35) × axis_trust`, floored at 0.25. A strike taken close to the
midline gets a **low confidence, not a withdrawn answer** — published as the honest coin-flip it is.

### Why `classify` runs twice

The racket detector is expensive, so it's pointed only at the stroke windows — which means the windows
have to exist first, which means `classify` has to have already run. Pass 1 has no racket and falls
back to the weaker wrist cue; pass 2 has the racket and is the output that ships. `--no-equipment`
skips both racket passes: much faster, and honestly worse at forehand-vs-backhand.

---

## How well does it work

Held out from the code: six clips whose stroke type was known but never shown to the classifier.

| Clip | Expected | Classified correctly |
|---|---|---|
| forehand drill | forehand | **6 / 6** |
| backhand drill | backhand | **6 / 6** |
| serve drill (first serves, ad) | serve | 6 / 8 |
| serve drill (first serves, deuce) | serve | **1 / 1** |
| serve drill (second serves, ad) | serve | **2 / 2** |
| forehand drill (short clip) | forehand | 0 / 1 |
| **Total** | | **21 / 24 (87.5%)** |

Restricted to **full-speed strokes** — excluding ball feeds and practice swings, which the speed gate
cannot separate from soft real strokes — it is **21 / 21**. Both numbers are in the table because the
second one is a narrower claim, not a better result: it is the accuracy *on the strokes that are
unambiguously strokes*.

### Read this before trusting it on your video

The validation set is **2 players, 6 clips, all filmed face-on, mostly 1080p60, static camera**. That
is a real result on a narrow set. Specifically not yet tested:

- **camera angles other than face-on.** The side-of-body measurement is an image-plane projection; a
  camera behind or along the baseline compresses the axis it depends on.
- **a moving or handheld camera.** Assumed static.
- **players other than the two it was calibrated on.**
- **low frame rates.** Calibrated at ~60 fps. At 30 fps the contact frame is half as well localised.
- **more than one player hitting.** There's a tracker, and it picks a primary subject, but a doubles
  clip has not been tested.

### Volleys and smashes were removed, deliberately

Earlier versions emitted `volley_forehand`, `volley_backhand` and `smash`. The dataset contained none
of the three, so their thresholds were set from the strokes that *were* present rather than from a
positive example — and when run, they mislabelled 1 groundstroke as a forehand volley and 3 as smashes.
Every firing was a false positive.

An unverifiable type that only ever misfires is worse than an absent one, because nobody reading the
output can tell the two apart. The thresholds are still in the config, marked as read-by-nothing, so
that whoever gets volley footage can see what was tried. An overhead stroke with no ball toss is now
judged by the same side-of-body rule as any other stroke.

### `--two-handed-backhand` is off by default

There's a rule that reads "both hands on the handle → therefore a backhand", used only when the racket
sits so close to the midline that it can't call the side. On the calibration player the grip
measurement is beautifully clean — 23 strokes at ≤0.40, 14 at ≥0.60, **nothing in between**.

But it is a fact about *a player*, not about tennis: it holds for someone with a two-handed backhand
and a one-handed forehand. For a one-handed backhand it says nothing, and for a **two-handed forehand
it points exactly the wrong way** — inside the one band where nothing downstream could catch it. So
it's opt-in. When it's off and it *would* have fired, the stroke says so in
`_grip_override_available_but_off`.

---

## When it finds nothing

`0 strokes` is a legitimate output. Usual causes, in order of likelihood:

1. the player is small in the frame, so pose confidence never clears the gate
2. no full-speed stroke in the clip, so the speed gate hit its absolute floor
3. the camera moves
4. the player is cut off by the frame edge

`stroke_meta.json` records which gate rejected what. It's the first place to look.

## Design principle

The thing this code tries hardest to do is **refuse to guess**. `unclassified` when no axis is
measurable, a hard stop when handedness is unknown, `predicted` marked distinctly from `detected` in
the ball track, low confidence rather than a withdrawn label near the midline, and every threshold
annotated with the measurement that set it and the alternatives that failed.

A confident wrong answer is the expensive failure. That's what the annotations, the `_why` fields and
the opt-in gates are all for.

## Licence

MIT — see [LICENSE](LICENSE).

Cite the upstream models if you use this in work you publish: RTMPose (Jiang et al.) and RT-DETR
(Zhao et al.). Body-segment proportions are Winter, *Biomechanics and Motor Control of Human Movement*
(4th ed., 2009), Table 4.1.
