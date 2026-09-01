"""Detect the two-mode keypoint flip that neither the pose stage's jump gate nor a confidence
threshold can see.

THE DEFECT THIS EXISTS FOR
  On the 60 fps reference clip the hitting wrist alternates between two positions about 45 px apart -
  roughly a seventh of the bounding-box diagonal - on consecutive frames, at 0.35-0.66
  confidence, with ``visible: True`` and no ``implausible_jump`` flag. Frames 740-751 read
  y = 399, 358, 357, 358, 364, 411, 367, 421, 427, 430, 433, 373. The hand does not do
  that; the estimator is switching between two candidate hypotheses for the same joint.

  It is not a cosmetic problem. Those frames are the ones the swing axis takes its SIGN
  from, so the flip inverted the axis on the 60 fps reference clip's s004, which then published a takeback
  excursion of -0.322 trunk lengths - arithmetically impossible - and lost its four-phase
  split. The same track also produced that stroke's 8.85 body-lengths/s "strike", the
  highest in the clip, from a hand that was not moving at all.

  Every gate already in the pipeline misses it, and each for a reason worth stating,
  because the same reasons rule out the obvious repairs:

    * the pose stage's consecutive-displacement gate. Each single step is 40-55 px against a
      threshold set for a genuine teleport, so no step is impossible on its own. The
      flags list is empty across the whole window.
    * Confidence. 0.44-0.66 through the flips, against 0.77-0.91 on the clean drive four
      frames later. Lower, but well inside the band real fast motion occupies - this
      clip's own contact frames sit at 0.50-0.66 routinely, which is the finding already
      recorded as "keypoints teleport at mid confidence".
    * suspect_plateau(). It needs two of the pose stage's flags to bracket the run. With no flags
      raised there is nothing to bracket.
    * Forearm length. The flipped wrist gives 0.163 of the bbox diagonal against a p99 of
      0.158 over 6566 well-tracked frames - a 3% margin, which is not a separation. The
      second mode sits roughly an elbow-to-hand away from the elbow, so it stays anatomic.
    * Speed. This is the one that cannot work in principle: a wrist at contact is the
      fastest thing in the clip, so no speed threshold can separate a fast hand from a
      keypoint that moved while the hand did not. It is why the flip read as a strike.

THE DEAD END, recorded so it is not tried again
  The obvious quantity is how far the joint sits from where its own neighbouring frames say
  it should be, as a fraction of the bbox diagonal, with the frame under test left out of the
  prediction. It is blind to speed by construction, which is what the existing gates are not,
  and it looked right on synthetic spikes.

  Calibrated on the 60 fps reference clip's real track by scripts/_dbg_spike_calib.py, IT DOES NOT SEPARATE.
  Corrupt f748 measured 0.0055 and f749 0.0073, both BELOW the genuine full-speed drive's
  maximum of 0.0133 over f2737-2750. The calibrator's own verdict was "a threshold is only
  defensible inside (0.0133, 0.0055)" - an empty interval.

  The reason is structural, not a bad constant, and it rules out the whole family: any measure
  that lets a frame be vouched for by its neighbours will vouch for a RUN of corrupt frames,
  because they vouch for each other. f747-750 read 420.8, 426.8, 429.7, 433.2 - a perfectly
  smooth progression that happens to be in the wrong mode. Tightening the threshold cannot fix
  it; the corrupt frames are on the wrong side of the clean ones.

  Two earlier variants failed earlier and more cheaply, both caught by the behaviour check
  rather than by reasoning: the midpoint of the two adjacent frames flagged three frames for
  every one bad frame, and a least-squares line over a 5-frame window with the centre excluded
  still scored a good frame beside a 2-frame run at 0.0703 against a 0.045 limit.

THE QUANTITY THAT DOES SEPARATE: A JUMP ACROSS THE PATH
  What a mode switch does is displace the joint SIDEWAYS - off the line the hand is travelling
  along - and then, one or several frames later, put it back. On the 60 fps reference clip f744-747 the steps
  are +47 px, -44 px, +53 px across the direction of travel while the hand keeps advancing
  along it.

  So the measured quantity is the component of a single step PERPENDICULAR to the local
  direction of travel, in bbox diagonals, where "local direction" comes from the frames
  outside the step itself. A real hand's step is almost all along its own path: it has
  momentum, and at 60 fps it cannot move sideways as far as it moves forwards. A mode switch
  is almost all across it.

  Why perpendicular and not a turn angle. A turn angle was tried and it FAILED the case that
  matters, in the behaviour check: because the hand keeps advancing along its path while
  offset sideways, the turn at the entry to a 4-frame flip run is about 105 degrees, and any
  cosine threshold loose enough to catch that also catches real strokes. The sideways
  component is the signal; the forwards component is the hand doing its job, and mixing the
  two into one angle buries the first under the second.

  It stays blind to speed, which is the non-negotiable property here - the wrist at contact is
  the fastest thing in the clip, so anything that keys on speed flags the contact frames of
  every real stroke. Travelling fast in a consistent direction produces a perpendicular
  component of nearly zero however fast it is: f2737-2750, a genuine drive at 17-19 px per
  frame, scores essentially nothing.

  BOUNDARIES, NOT FRAMES. A crossing marks where the track ENTERS or LEAVES a mode, and the
  frames between two crossings cannot be adjudicated locally at all - inside the wrong mode
  the corrupt frames are smooth and agree with each other exactly as a real path would, which
  is what refuted the residual. So the span between a crossing out and the next crossing back
  is quarantined whole. This is the same shape as the existing suspect_plateau(), which
  brackets a run between two of the pose stage's flags; the difference is that the pose stage raises no flags here at
  all, while a crossing fires exactly on this defect.

WHAT THIS DOES NOT DO
  It does not repair anything. A flagged frame becomes absent, exactly as an untracked
  frame is absent, and every consumer already treats absence as absence: nothing here
  interpolates a position, because an invented position becomes an invented velocity.
"""
from __future__ import annotations

import math

# How far ACROSS its own direction of travel the joint must move in a single frame for that step
# to be a mode boundary rather than the hand moving, in bounding-box diagonals.
#
# MEASURED on the 60 fps reference clip by scripts/_dbg_spike_calib.py, not assumed:
#   genuine full-speed drive f2737-2750, 17-19 px/frame at 0.76-0.91 confidence:  max 0.0233
#   the flip window's two boundary steps (f740->741, f750->751):                  0.1168, 0.1485
# a 6.4x gap with nothing in it. 0.060 sits inside that gap, closer to the clean population.
#
# It is the BOUNDARY steps this has to catch, not every step of a flip: the within-mode steps
# inside the window are small (0.0007-0.0587) because the wrong mode moves smoothly, and they do
# not need to clear anything - the span between two boundaries is quarantined whole. Requiring
# every flip step to exceed the clean maximum would demand a threshold under 0.0321, which would
# flag 1.6% of the track instead of 0.7% for no gain.
#
# Erring high rather than low is the deliberate direction: a missed flip publishes a wrong
# measurement, but so does a threshold so low that real strokes get quarantined and nothing is
# measurable at all. 0.060 keeps the clean drive fully intact (0 of 14 frames touched) while
# taking the whole flip window (12 of 12).
MIN_CROSS = 0.060

# Frames of margin kept either side of a quarantined span. The frame entering or leaving a mode
# switch is usually itself a blend of the two, and it is cheaper to lose a frame at the edge
# than to keep one that is half in the wrong mode.
PAD = 1

# Longest span between two reversals that will be quarantined as one stretch. Beyond this the
# two reversals are not the same event and joining them would blank good motion in between; each
# is then treated on its own. At 60 fps this is 0.2 s, comfortably longer than the observed
# flip stretches (6-11 frames) and shorter than a stroke.
MAX_SPAN = 12

# Fraction of a track's measurable frames above which the track is reported as unusable rather
# than cleaned. This is a REPORTING threshold only - it never reduces what gets flagged, since
# withholding a flag can only keep a frame already concluded to be corrupt. Its job is to make
# a caller say "this track is unusable" instead of "some frames were cleaned", which are
# different findings about the measurement.
MAX_FLAGGED_FRACTION = 0.08

# Floor on that reporting threshold, in frames. A bare fraction is meaningless on short input:
# int(0.08 * 12) = 0 would call any 12-frame excerpt unusable. Set to a plausible flip-stretch
# length - the the 60 fps reference clip flip runs 6-11 frames - so a single quarantined stretch is a cleaned
# track and several are an unusable one.
MIN_FLAG_BUDGET = 8


def _step(series: list, diag: list, i: int, j: int) -> tuple | None:
    """The move from frame i to frame j as (dx, dy, length in bbox diagonals), or None.

    Uses whichever diagonal is available so a frame with no bbox does not silently score
    zero length, which would read as "did not move".
    """
    a, b = series[i], series[j]
    if a is None or b is None:
        return None
    d = None
    for k in (i, j):
        if k < len(diag) and diag[k] and diag[k] > 0:
            d = diag[k]
            break
    if not d:
        return None
    dx, dy = b[0] - a[0], b[1] - a[1]
    return dx, dy, math.hypot(dx, dy) / d


def _heading(series: list, i: int, j: int) -> tuple | None:
    """Unit direction of travel measured OUTSIDE the step from i to j, or None.

    Taken from the frames flanking the step - i-1 to i on the left, j to j+1 on the right -
    and whichever is available is used, preferring the longer of the two so the direction
    comes from real motion rather than from a frame that happened to sit still. The step
    itself is excluded on purpose: if the step under test contributed to the heading, a
    sideways jump would rotate the very axis it is being measured against and hide itself.
    """
    best = None
    for a, b in ((i - 1, i), (j, j + 1)):
        if a < 0 or b >= len(series):
            continue
        p, q = series[a], series[b]
        if p is None or q is None:
            continue
        dx, dy = q[0] - p[0], q[1] - p[1]
        n = math.hypot(dx, dy)
        if n <= 0:
            continue
        if best is None or n > best[2]:
            best = (dx / n, dy / n, n)
    return None if best is None else (best[0], best[1])


def crossings(series: list, diag: list, min_cross: float = MIN_CROSS) -> list:
    """Steps that move the joint across its own path. Returns a list of (i, j) frame pairs.

    A crossing means the joint moved from frame i to frame j mostly SIDEWAYS relative to the
    direction it is travelling in - the signature of the estimator switching between two
    candidate positions for the same joint, and of very little else. The returned pair
    brackets the boundary: the track was in one mode at i and another at j.

    Speed-free by construction. The forward component is discarded entirely, so a hand moving
    fast along its own path scores zero however fast it goes; only motion across the path
    counts. This is the property that matters most here, because the wrist at contact is the
    fastest thing in the clip and any speed-keyed test flags every real stroke.
    """
    out = []
    for i in range(len(series) - 1):
        j = i + 1
        st = _step(series, diag, i, j)
        if st is None:
            continue
        h = _heading(series, i, j)
        if h is None:
            continue
        d = None
        for k in (i, j):
            if k < len(diag) and diag[k] and diag[k] > 0:
                d = diag[k]
                break
        if not d:
            continue
        # Component of the step perpendicular to the heading, in bbox diagonals.
        cross = abs(st[0] * h[1] - st[1] * h[0]) / d
        if cross >= min_cross:
            out.append((i, j))
    return out


def reversals(series: list, diag: list, min_cross: float = MIN_CROSS) -> list:
    """Frames adjacent to a mode boundary. Kept for reporting and for the behaviour check."""
    seen = set()
    for i, j in crossings(series, diag, min_cross):
        seen.add(i)
        seen.add(j)
    return sorted(seen)


def _spans(series: list, diag: list, min_cross: float) -> list:
    """Frame ranges the track spends off its own path, as inclusive [lo, hi] pairs.

    A crossing takes the track OFF the path and a later one brings it back, so crossings are
    paired: the span runs from the frame after the outward crossing to the frame before the
    return. Everything between is quarantined without being adjudicated, because inside the
    wrong mode the frames are smooth and agree with each other exactly as a real path would -
    the property that refuted the per-frame residual.

    An unpaired crossing - one with no return inside MAX_SPAN - is treated as a boundary in
    its own right and only its two frames are taken. That is the honest reading: something
    discontinuous happened there, but there is no evidence for how long it lasted, and
    blanking to the end of the track on that basis would be inventing a finding.
    """
    cr = crossings(series, diag, min_cross)
    spans, k = [], 0
    while k < len(cr):
        i, j = cr[k]
        if k + 1 < len(cr) and cr[k + 1][0] - j <= MAX_SPAN:
            spans.append([j, cr[k + 1][0]])
            k += 2
        else:
            spans.append([i, j])
            k += 1
    return spans


def flag_flips(series: list, diag: list, min_cross: float = MIN_CROSS) -> list:
    """Frames where this joint's position cannot be trusted. Bool list, same length.

    ``series`` is a list of (x, y) or None, indexed the same way ``diag`` is. Both are
    positional - the neighbours are index +/- 1, so the caller must not hand in a list with
    its gaps closed up: a closed gap would make two frames five apart look adjacent and
    fabricate a crossing out of the missing time.

    NO BUDGET IS APPLIED HERE, deliberately, and two versions of this module got that wrong
    before: every quarantine the detector finds is returned, however much of the track it
    covers. A cap on flagging can only ever do one thing - keep a frame this module has
    already concluded is corrupt - and a kept corrupt frame publishes a wrong measurement,
    while a blanked one costs a measurement and says so. The failures were not hypothetical:
    int(0.08 * 12) = 0 turned the filter off entirely on a short input, and a later "keep the
    strongest spans up to the cap" version returned NOTHING on the real 12-frame corrupt
    excerpt because its one span exceeded the budget. Both read as a clean pass.

    How much was removed is a FINDING, not something to suppress: ask
    flagged_fraction_exceeded() and report it.
    """
    n = len(series)
    flag = [False] * n
    for lo, hi in _spans(series, diag, min_cross):
        for k in range(max(0, lo - PAD), min(n, hi + PAD + 1)):
            flag[k] = True
    return flag


def flagged_fraction_exceeded(series: list, diag: list,
                              min_cross: float = MIN_CROSS) -> bool:
    """True when the quarantine hit its cap, i.e. the track is worse than isolated flips.

    Separate from flag_flips so a caller can report "this track is unusable" rather than
    "some frames were cleaned", which are different findings about the measurement.
    """
    n = len(series)
    raw = set()
    for lo, hi in _spans(series, diag, min_cross):
        raw.update(range(max(0, lo - PAD), min(n, hi + PAD + 1)))
    if not raw:
        return False
    n_measurable = sum(1 for s in series if s is not None)
    return len(raw) > max(MIN_FLAG_BUDGET, MAX_FLAGGED_FRACTION * n_measurable)
