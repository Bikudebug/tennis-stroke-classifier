# Interpretable Tennis Stroke Classification from Monocular 2D Pose

Official code release for the paper *(title TBD — manuscript in preparation)*.

> **This code now lives with the tennis dashboard.** Apollo keeps one repository per sport, so the
> pipeline and the dashboard that displays its results were brought together:
> **https://github.com/Bikudebug/apollo-sports-tennis-dashboard** — the pipeline is under
> `pipeline/`, and this method write-up travels with it as `pipeline/README.md`. This repository is
> kept as it stands because the paper cites it; new work happens in the other one.

> **Status.** Code is released and runnable. The formal benchmark, ablations and comparison
> against published baselines are **in preparation** and are not yet in this repository. The
> numbers reported in [Preliminary results](#5-preliminary-results) are a held-out development
> evaluation on a small private corpus, reported here so the release is not silent about its own
> evidence. They are **not** the paper's evaluation. Treat them as a scope statement, not a result.

---

## Abstract

We classify tennis strokes — **forehand**, **backhand**, **serve** — from a single uncalibrated
monocular video, using only 2D human pose and a racket detection. The classifier contains **no
learned parameters**: it is a small set of decision rules over kinematic features, each feature
normalised by the athlete's own body scale, and each threshold placed inside an empirically measured
gap between the two populations it separates.

This design is deliberate rather than a limitation of resources. A learned classifier over the same
inputs would need a labelled stroke corpus per camera setup, would not state which measurement
produced a given label, and would fail silently under distribution shift. The rule set here is
auditable per stroke: every emitted label carries the measured feature values that produced it, the
competing cue that was overruled, and a confidence derived from the measurement margin. Where the
required measurement is unavailable the system emits `unclassified` rather than a low-confidence
guess.

The system also abstains structurally in two places where a conventional implementation would
silently assume: player handedness is a required input rather than a default, because the
forehand/backhand rule is signed by the dominant shoulder and an assumed handedness inverts every
groundstroke label at unchanged confidence; and a grip-based tiebreaker that encodes one athlete's
stroke repertoire is disabled by default rather than shipped as a general rule.

---

## 1. Contributions

**C1 — A parameter-free, per-stroke-auditable stroke classifier.** Three stroke classes plus an
explicit abstention, decided by rules over body-scale-normalised 2D kinematics. Every threshold is
declared in a single configuration file alongside the measurement that set it and the alternatives
that were tested and rejected.

**C2 — Body-relative rather than absolute feature normalisation.** All features are expressed in
trunk lengths or bounding-box diagonals, and the detection gate is relative to the clip's own speed
distribution. The classifier is therefore invariant to resolution, camera distance and athlete size
without calibration, a court model, or camera intrinsics.

**C3 — Racket-referenced rather than wrist-referenced laterality.** We show that the standard
wrist-relative cue for forehand/backhand is unstable — on our development corpus 15 of 37 strokes
change label under a 2-frame shift of the measurement window — and that the racket-box centroid
separates the same two classes with no overlap (§3.4).

**C4 — Ball-referenced contact localisation.** Contact is placed at the ball's direction reversal
at the racket box rather than at the wrist-speed peak. The two differ by a median of 5 frames
(83 ms at 60 fps), which is large relative to the phase windows any downstream biomechanical
measurement is computed over (§3.5).

**C5 — Reported negative results.** We document three approaches that failed and why, including one
that was actively harmful: a peak-width criterion that rejected the *fastest* genuine strikes
because it measures width at a fraction of the peak's own height (§6). We also document the removal
of three stroke classes we could not calibrate (§5.3).

---

## 2. Problem setting

**Input.** One video of one primarily-hitting athlete. Static camera. No calibration, no court
annotation, no intrinsics, no depth. Athlete handedness. Optionally standing height, required only
to express speeds in SI units — classification itself is dimensionless.

**Output.** A set of strokes, each with a class label in
{`forehand`, `backhand`, `serve`, `unclassified`}, a temporal span, a contact frame, a three-phase
segmentation (wind-up / contact / follow-through), a confidence, and the measured feature values
behind the label. Additionally, the full per-frame 2D pose track.

**Explicitly out of scope.** 3D reconstruction, mesh recovery, court registration, ball trajectory
in world coordinates, rally or point structure, shot placement, spin.

---

## 3. Method

Perception is delegated to two off-the-shelf public models; the contribution is everything after
them.

| Component | Model | Role |
|---|---|---|
| 2D pose | RTMPose (COCO-WholeBody-133), ONNX | per-frame keypoints, per-person |
| Object detection | RT-DETR-L, COCO classes 32/38 | racket and ball boxes |

Notation: $T_i$ is trunk length at frame $i$ (shoulder-midpoint to hip-midpoint, in pixels), used as
the body-scale unit; $D$ is the athlete's median bounding-box diagonal; $w_i$ is the dominant-wrist
position.

### 3.1 Candidate detection with a distribution-relative gate

Dominant-wrist speed is normalised by $D$, giving units of body lengths per second. Candidate peaks
are gated at

$$\tau = \max\left(0.5 \cdot P_{98}\left(\{\text{candidate peak speeds}\}\right),\ \tau_{\min}\right), \qquad \tau_{\min} = 1.8$$

The gate is a fraction of the clip's **own** 98th-percentile candidate peak, not a percentile over
all frames. This matters: a rally clip is predominantly recovery and waiting, so an all-frame
percentile lands below the stroke band entirely — on our development corpus $P_{80}$ over all frames
was 1.28 body lengths/s while genuine strokes peaked at 4.3–7.9. The outcome was insensitive to the
fraction (0.45 / 0.50 / 0.55 all yielded the same detections). The absolute floor $\tau_{\min}$
prevents a clip containing no stroke from manufacturing one, since a purely relative gate always
returns something; when the floor binds, the output records `gate_floor_applied`.

### 3.2 Artefact rejection by trajectory coherence

Pose estimators produce brief keypoint displacements that are fast but not sustained. We reject them
with a **travel ratio**: net wrist displacement across a window divided by the largest single-frame
step within it,

$$R_i = \frac{\lVert w_{i+h} - w_{i-h} \rVert}{\max_{j \in [i-h,\,i+h)} \lVert w_{j+1} - w_j \rVert}, \qquad h = 3$$

A wrist accelerating through contact keeps travelling, so $R \gg 1$; a keypoint that jumps out and
snaps back has net displacement no larger than the step itself, so $R \approx 1$. Measured on 16
peaks labelled by inspection of rendered frame strips: **genuine strikes 2.01–5.15, pose artefacts
0.39–1.16**. The threshold 1.6 is the midpoint of the empty interval.

This replaced a peak-width criterion that was rejecting real strokes; see §6.

### 3.3 Serve: overhead contact **conjoined with** a toss

A serve requires both conditions, over the whole swing window:

1. dominant wrist above the nose by $\geq 0.10\,T$ on $\geq 3$ frames, **and**
2. the off-hand above the nose by $\geq 0.05\,T$ within a 1.5 s lookback.

Condition 2 is the discriminator. Overhead contact alone does not identify a serve — a high forehand,
a jump shot and an incidental racket raise all satisfy it. The toss arm is what distinguishes a
service motion.

Condition 1 is evaluated across the swing window rather than at the speed peak, because the peak
occurs *after* impact with the arm already descending: we measured the wrist $0.13\,T$ **below** head
height at the speed peak on a stroke that was fully extended 10 frames earlier. Serve contact is
therefore relocated to the frame of highest wrist reach.

### 3.4 Laterality: measured on the racket, not the wrist

Forehand and backhand are separated by which side of the athlete's own midline the ball was struck
on. We compute the signed offset of the racket-box centroid from the body midline, projected onto the
dominant-shoulder axis, as a median over the contact window. The axis is signed by the athlete's own
dominant shoulder, so one comparison covers both handednesses.

| Cue | Forehand range | Backhand range | Stability |
|---|---|---|---|
| **Racket centroid** | $+0.49$ to $+2.03\,T$ | $-0.49$ to $-1.38\,T$ | **no overlap** |
| Wrist | — | $-0.003$ to $-0.32\,T$ | **15 / 37 strokes flip label** under a 2-frame window shift |

The wrist offset sweeps through zero *inside* the window it is averaged over, so its sign is
determined by where the window landed. The racket cue is roughly $5\times$ larger on the same windows
and does not sit on the midline. The racket therefore decides when tracked; the wrist is a recorded
fallback. Every stroke reports `side_offset_source`, so a fallback-decided label is never
indistinguishable from a racket-decided one, and both cues are published even when they agree.

**Confidence** scales with the measurement margin rather than gating on it:

$$c = \max\left(0.25,\ \min\left(1, \frac{|\text{margin}|}{0.35}\right) \cdot a\right)$$

where $a$ is an axis-trust term. A strike taken near the midline yields a low confidence, not a
withheld label: the ambiguity is real and is reported as such. Serves take a fixed $c = 0.85$, as the
toss test is a conjunction of booleans with no margin to scale.

### 3.5 Contact localisation at the ball

For groundstrokes, contact is relocated from the wrist-speed peak to the frame at which the tracked
ball reverses direction at the racket box. Proximity is measured **box-to-box**, not centre-to-centre,
because a racket box is long and thin, and is gated at a fraction (0.28) of the box diagonal rather
than an absolute pixel distance.

On the development corpus, of 9 groundstrokes with an observed ball within $\pm 12$ frames of the
speed peak, 8 placed the ball within 30 px of the racket box, at a frame a **median of 5 frames**
from the peak. Each stroke records `contact_frame_source`.

### 3.6 Rejection of non-strokes

Two rules remove detections that clear the speed gate without being strokes.

**Carried racket.** Fraction of the span with the racket centroid below the hip line. An athlete
walking with the racket at the hip measured 0.96; the highest of 33 genuine strokes measured 0.36.
Threshold 0.60, placed at the midpoint of that gap rather than adjacent to either edge.

**Unplanted feet, conjoined with span overlap.** Ankle-midpoint speed over contact $\pm 4$ frames
exceeding $3.5\,T$/s, *and* overlap with another published stroke. Neither condition is sufficient
alone: a genuine stroke
in our corpus reads 8.41 $T$/s at contact because the athlete ran to the ball before planting, so the
foot-speed rule alone has a false positive. Conjoined: 2 of 2 caught, 0 false positives.

### 3.7 Two-pass execution

The racket detector is applied only within stroke windows, which must therefore already exist. The
pipeline is consequently:

```
pose ──▶ classify (pass 1, wrist cue) ──▶ equipment ──▶ classify (pass 2, racket cue)
                                              ▲                        │
                                    stroke windows only          shipped output
```

`--no-equipment` skips both racket stages: substantially faster, and honestly weaker at laterality
per §3.4. The mode is recorded in the output rather than being silent.

---

## 4. Reproducing

```bash
git clone https://github.com/Bikudebug/tennis-stroke-classifier
cd tennis-stroke-classifier
pip install -r requirements.txt
```

Both perception models download on first invocation. CPU is sufficient; `--device cuda` requires
`onnxruntime-gpu`.

```bash
# full pipeline (§3.7)
python -m tennisstroke.run VIDEO.mp4 --handedness right

# with SI units; height is used only for metric conversion, never for classification
python -m tennisstroke.run VIDEO.mp4 --handedness right --height 1.80

# single-pass ablation (wrist-referenced laterality, §3.4)
python -m tennisstroke.run VIDEO.mp4 --handedness right --no-equipment

# render the pose track for visual verification
python -m tennisstroke.run VIDEO.mp4 --handedness right --annotate
```

Individual stages are separately addressable for ablation:

```bash
python -m tennisstroke.pose      --clip ID [--format coco_17|coco_wholebody_133] [--mode ...]
python -m tennisstroke.classify  --clip ID [--config path] [--two-handed-backhand]
python -m tennisstroke.equipment --clip ID [--conf 0.10] [--pad 0.5]
```

`--config` accepts a modified threshold file, so any threshold in §3 can be swept without touching
code. Unit tests: `python -m pytest tests/ -v` (or `python tests/test_smoke.py`).

### Repository structure

```
tennisstroke/
  run.py                    pipeline driver (§3.7); the entry point
  classify.py               the rule set (§3.1–3.6)
  pose.py                   RTMPose wrapper, tracking, artefact flagging
  equipment.py              RT-DETR wrapper, ball tracking
  spike.py                  keypoint implausibility filter
  schema.py                 keypoint-name mapping across pose formats
  config/
    thresholds.json         EVERY threshold, each with its calibration provenance
    anthropometrics.json    segment proportions (Winter 2009, Table 4.1)
    rtmpose_to_tennis_schema.json
docs/output-schema.md       full output field reference
tests/test_smoke.py         invariant tests, incl. the abstention guards
```

`config/thresholds.json` is the intended companion to §3. Each threshold is adjacent to the
measurement that set it, the sample size, and the alternatives rejected. No threshold is hardcoded;
a missing key raises rather than defaulting, since a silent default is an uncalibrated threshold.

---

## 5. Preliminary results

**Development evaluation only. Not the paper's benchmark.** Six clips whose stroke class was known
from acquisition but withheld from the classifier at every stage of development.

| Clip | Class | Correct |
|---|---|---|
| Forehand drill | forehand | **6 / 6** |
| Backhand drill | backhand | **6 / 6** |
| First serves (ad) | serve | 6 / 8 |
| First serves (deuce) | serve | **1 / 1** |
| Second serves (ad) | serve | **2 / 2** |
| Forehand drill (short) | forehand | 0 / 1 |
| **Total** | | **21 / 24 (87.5 %)** |

Restricted to strokes flagged `full_speed_stroke` — excluding ball feeds and practice swings, which
the speed gate cannot separate from softly-hit genuine strokes — accuracy is **21 / 21**. Both
figures are reported because the second is a narrower claim, not a better result.

### 5.1 Corpus scope

Two athletes, six clips, all face-on, predominantly 1080p60, static camera. This is a small
single-view corpus and the reported figures should be read accordingly.

### 5.2 Untested conditions

Not evaluated, and expected to degrade: **non-face-on viewpoints** (§3.4's offset is an image-plane
projection; a baseline-parallel camera compresses the discriminating axis), **moving or handheld
cameras**, **athletes outside the development pair**, **frame rates near 30 fps** (contact
localisation in §3.5 is half as well resolved), and **multiple simultaneous hitters**.

### 5.3 Removed classes (negative result)

Earlier revisions emitted `volley_forehand`, `volley_backhand` and `smash`. The corpus contained no
instance of any of the three, so their thresholds were necessarily set from the classes that *were*
present rather than from positive examples. When evaluated they fired 4 times: 1 groundstroke
labelled a forehand volley, 3 labelled smashes. **Every firing was a false positive.**

We removed all three as output classes. An unverifiable class that only ever misfires is worse than
an absent one, because a consumer of the output cannot distinguish the two. The thresholds remain in
the configuration, marked as read by nothing, so that the attempt is documented. Overhead contact
without a toss is now classified by the ordinary laterality rule.

### 5.4 Athlete-specific rule, disabled by default

A grip cue — both hands within $0.35\,T$ for a fraction of the takeback-to-contact interval — is
strikingly clean on our development athlete: **23 strokes at $\leq 0.40$, 14 at $\geq 0.60$, none
between**. Used as a tiebreaker where the racket sits inside the midline band, it resolves cases the
racket cannot.

It is nevertheless **off by default**, because it encodes a fact about an athlete rather than about
tennis: it presumes a two-handed backhand and a one-handed forehand. For a one-handed backhand it is
uninformative; for a two-handed forehand it is **anti-correlated**, and it fires only inside the band
where no other cue can contradict it. Enable with `--two-handed-backhand` where the repertoire is
known. When disabled but applicable, the stroke records
`_grip_override_available_but_off`.

---

## 6. Negative results in method design

Recorded because each cost real effort and each is a plausible design choice.

**Peak width (FWHM) as an artefact filter — actively harmful.** FWHM measures width at half the
peak's *own* height, making the acceptance bar scale with the signal being tested; the fastest
genuine strikes therefore measure narrowest. A genuine backhand peaking at 8.71 body lengths/s was
rejected as too narrow, and detection fell back to an earlier peak that rendered frames show is the
**takeback** — racket still behind the head, ball unstruck. Replaced by the scale-free travel ratio
(§3.2).

**Path straightness as an artefact filter — rejects true positives.** Net-displacement-over-path-length
rejects genuine contacts, because the wrist rotates about the body through the strike. A frame with
the ball visibly on the strings measured 0.33.

**Any "how much did the athlete move" statistic for non-stroke rejection — fails by construction.**
Ankle travel, net hip displacement, body-path ratio and clip-relative speed all place a genuine
stroke above a known non-stroke, because genuine strokes also involve running. The separating
question is not how far the athlete travelled but whether they were **still travelling at the frame
called contact** (§3.6).

**Absolute speed percentiles over all frames as a detection gate** — §3.1.

**Wrist-referenced laterality** — §3.4.

---

## 7. Design commitment: abstention over silent assumption

Two guards are stricter here than in the pipeline this code was extracted from, and both are
load-bearing for the interpretability claim.

**Handedness is required, with no default.** The laterality rule is signed by the dominant shoulder.
An incorrect handedness does not degrade the output — it **inverts every groundstroke label while
leaving confidence unchanged**, and serves are unaffected because the toss test is symmetric, so the
error is not locally detectable. The implementation raises rather than assuming.

**`unclassified` is an output, not a failure.** Where no shoulder axis is measurable there is no
side, hence no class. An earlier revision returned `forehand` at a low confidence in this case, which
is how a non-stroke could be published with a class, a span and a full phase segmentation.

Correspondingly, `predicted` ball positions are marked distinctly from `detected` ones; the overruled
cue is published alongside the winning one; and `stroke_meta.json` records which gate rejected what.

---

## 8. Citation

A BibTeX entry will be added on preprint. Until then, cite the repository:

```bibtex
@software{tennis_stroke_classifier,
  title  = {Interpretable Tennis Stroke Classification from Monocular 2D Pose},
  year   = {2026},
  url    = {https://github.com/Bikudebug/tennis-stroke-classifier},
  note   = {Manuscript in preparation}
}
```

Please also cite the upstream components: **RTMPose** (Jiang et al.), **RT-DETR** (Zhao et al.), and
**Winter**, *Biomechanics and Motor Control of Human Movement*, 4th ed., 2009, Table 4.1, for the
segment proportions.

## Licence

MIT — see [LICENSE](LICENSE). The development corpus is not redistributable and is not included.
