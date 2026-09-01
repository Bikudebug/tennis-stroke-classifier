"""Smoke tests: the things that must hold before a stranger's first run.

    python -m pytest tests/ -v          (or: python tests/test_smoke.py)

WHAT THESE DO NOT DO. They do not run the models, because that needs a video and ~100 MB of weights.
They test the parts that break silently instead: that the config a threshold is read from actually
contains it, that the refusals refuse, and that the opt-in gate is genuinely off. Every one of these
was a real bug in this package at some point, which is the only reason it is a test.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tennisstroke
from tennisstroke import classify, equipment, pose, run, schema, spike

CFG = Path(__file__).resolve().parents[1] / "tennisstroke" / "config"


def test_package_imports():
    assert tennisstroke.__version__
    for m in (classify, pose, equipment, spike, schema, run):
        assert m.__doc__, f"{m.__name__} has no docstring"


def test_configs_parse():
    for name in ("thresholds.json", "anthropometrics.json", "rtmpose_to_tennis_schema.json"):
        p = CFG / name
        assert p.exists(), f"{name} is missing - it ships inside the package"
        json.loads(p.read_text(encoding="utf-8"))


def test_every_threshold_the_code_reads_exists():
    """A MISSING KEY IS A CRASH MID-CLIP, NOT AT STARTUP.

    The stages read thresholds with cl["name"], deliberately - no .get() with a default, because a
    silent default is a threshold nobody calibrated. The cost is that a key missing from the config
    raises only when that code path is first reached, which on a long video is minutes in. So the
    keys are checked here instead, up front.
    """
    cl = json.loads((CFG / "thresholds.json").read_text(encoding="utf-8"))["classification"]
    required = [
        "shoulder_separation_min_frac_of_trunk",
        "serve_wrist_above_head_frac_of_trunk", "serve_min_overhead_frames",
        "serve_contact_search_s", "serve_toss_arm_above_head_frac_of_trunk",
        "serve_toss_lookback_s",
        "contact_on_ball_search_s", "contact_on_ball_max_gap_frac_of_racket_box",
        "clear_side_margin_trunk_lengths",
        "two_handed_wrist_gap_max_frac_of_trunk", "two_handed_frac_of_takeback_min",
        "one_handed_frac_of_takeback_max", "two_handed_min_frames_measured",
        "carried_racket_max_frac_of_span_below_hip",
        "unplanted_feet_max_tl_per_s", "unplanted_feet_half_window_frames",
        "min_confidence_to_emit", "low_confidence_threshold",
    ]
    missing = [k for k in required if k not in cl]
    assert not missing, f"thresholds.json is missing {missing}"


def test_taxonomy_is_the_three_verified_types():
    """Volley and smash must stay out. They fired 4 times and were wrong 4 times."""
    cfg = json.loads((CFG / "thresholds.json").read_text(encoding="utf-8"))
    assert cfg["canonical_stroke_types"] == ["forehand", "backhand", "serve"]


def test_two_handed_override_ships_off():
    """OPT-IN MEANS OFF IN THE SHIPPED FILE, not merely documented as opt-in.

    This is the assertion that would have caught the difference between 'we decided it should be
    off' and 'it is off'. Enabled, it would silently invert the side call for a player with a
    two-handed forehand, inside the one band where nothing downstream can check it.
    """
    cl = json.loads((CFG / "thresholds.json").read_text(encoding="utf-8"))["classification"]
    assert cl.get("two_handed_backhand_side_override_enabled") is False


def test_classify_refuses_unknown_handedness():
    """A NEGATIVE TEST THAT PROVES IT RAN: assert the refusal fires, not just that nothing broke.

    Handedness has no default, because a wrong one inverts every groundstroke label at full
    confidence. This drives process_clip with a subject whose handedness is absent and requires a
    SystemExit whose message names the problem. A test that merely called it and passed would be
    green whether or not the guard existed.
    """
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        cdir = Path(td) / "data" / "outputs" / "c"
        cdir.mkdir(parents=True)
        # A minimally valid joints.json: real shape, no strokes in it. The guard is reached before
        # any stroke logic, so an empty frame list is enough to get there and no further.
        (cdir / "joints.json").write_text(json.dumps({
            "fps": 60.0, "primary_track_id": 0,
            "frames": [{"frame_idx": 0, "timestamp_ms": 0.0, "persons": []}],
        }), encoding="utf-8")

        cfg = json.loads((CFG / "thresholds.json").read_text(encoding="utf-8"))
        anthro = json.loads((CFG / "anthropometrics.json").read_text(encoding="utf-8"))["anthropometrics"]
        clip = {"clip_id": "c", "fps": 60.0, "subject_id": "s", "view_class": "unverified"}
        subjects = {"subjects": {"s": {"stature_m": 1.80}}}          # handedness ABSENT on purpose

        classify.OUT = Path(td) / "data" / "outputs"
        raised = None
        try:
            classify.process_clip(clip, cfg, subjects, anthro)
        except SystemExit as e:
            raised = str(e)
        assert raised is not None, (
            "process_clip accepted a subject with no handedness. The guard is gone, and every "
            "forehand/backhand it emits from now on may be inverted at full confidence.")
        assert "handedness" in raised.lower(), f"raised, but not about handedness: {raised!r}"


def test_anthropometrics_has_the_segments_metres_need():
    a = json.loads((CFG / "anthropometrics.json").read_text(encoding="utf-8"))["anthropometrics"]
    assert a["segments"], "no segment table - metric conversion would have nothing to scale by"
    assert a.get("reference_stature_m")


if __name__ == "__main__":
    fns = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    bad = 0
    for n, f in fns:
        try:
            f()
            print(f"  PASS  {n}")
        except Exception as e:
            bad += 1
            print(f"  FAIL  {n}: {type(e).__name__}: {e}")
    print(f"\n{len(fns) - bad}/{len(fns)} passed")
    sys.exit(1 if bad else 0)
