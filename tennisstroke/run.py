#!/usr/bin/env python3
"""ONE VIDEO IN, STROKE TYPES AND A BODY TRACK OUT. This is the only entry point most users need.

    python -m tennisstroke.run match.mp4 --handedness right --height 1.80

WHY A RUNNER EXISTS AT ALL, rather than three commands. The three stages have a dependency that is
not obvious and gets the wrong answer silently when it is done in the wrong order:

    pose        video          -> joints.json          2D skeleton, per frame, per person
    classify    joints.json    -> strokes.json         WITHOUT the racket: wrist offset decides
    equipment   strokes.json   -> ball_track.json      racket+ball, ONLY inside the stroke windows
    classify    both           -> strokes.json         WITH the racket: racket offset decides

CLASSIFY RUNS TWICE, AND THAT IS NOT A MISTAKE. The equipment detector is expensive (~0.6 s/frame on
CPU), so it is pointed only at the stroke windows - which means the windows must already exist, which
means classify must already have run. The first pass therefore has no racket and falls back to the
WRIST offset, which is the weaker cue by a factor of about five (see classify.py, _racket_lateral_means).
The second pass has the racket and is the one whose output ships.

A ONE-PASS RUN IS A SUPPORTED, DOCUMENTED, WORSE ANSWER. --no-equipment skips the detector entirely,
which is roughly 20x faster and still finds every stroke; what degrades is forehand-vs-backhand, because
the wrist offset sits within a whisker of the body midline on backhands. The output records
side_offset_source on every stroke, so a wrist-decided label is never mistaken for a racket-decided one.
It is not a hidden mode: the summary prints which pass produced the labels.

WHAT THIS DOES NOT DO. No 3D, no mesh, no court, no metres unless you pass --height. Stroke
classification is dimensionless by construction - it works in trunk lengths and bbox diagonals - so it
needs no calibration, no court lines and no camera intrinsics.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG_CONFIG = HERE / "config"


def die(msg: str, code: int = 1) -> "NoReturn":  # noqa: F821
    print(f"\nERROR: {msg}", file=sys.stderr)
    sys.exit(code)


def probe(video: Path) -> dict:
    """Frame size, fps and rotation AS THE DECODER WILL DELIVER THEM, not as the container declares.

    A PHONE CLIP'S CONTAINER LIES ABOUT ITS ORIENTATION AND THIS COSTS REAL ACCURACY. A portrait
    iPhone clip stores 1920x1080 plus a rotation flag; OpenCV applies the flag and hands back
    1080x1920. Every threshold here is normalised by trunk length or bbox diagonal so the SCALE
    survives that, but a stage that trusts the container writes keypoints against the wrong axis.

    So the delivered size is measured by decoding one frame rather than read from metadata. That is
    one frame of cost to remove a whole class of silent error.
    """
    import cv2

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        die(f"cannot open {video}. Is it a video file, and is OpenCV built with the right codec?")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        die(f"{video} opened but the first frame did not decode")
    h, w = frame.shape[:2]
    if fps <= 0:
        die(f"{video} reports fps={fps}. Every threshold here is per-second, so an unknown frame "
            "rate cannot be worked around - remux the file with a valid rate.")
    return {"fps": fps, "n_frames": n, "width": int(w), "height": int(h)}


def build_manifest(video: Path, info: dict, workdir: Path, clip_id: str,
                   handedness: str, height_m: float | None) -> Path:
    """Write the one-clip manifest and subject registry the stages read.

    THE STAGES ARE UNCHANGED FROM THE VALIDATED PIPELINE ON PURPOSE. They take a manifest of clips
    and a registry of subjects, so this synthesises a one-entry version of each rather than editing
    the stages to accept a bare path. That way the code that produced the published accuracy figures
    is byte-for-byte the code that runs here, and this runner is only a shim.
    """
    out = workdir / "data" / "outputs"
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema": "tennisstroke_manifest_v1",
        "_what_this_is": "One clip, synthesised by tennisstroke.run. The stages accept a list, so a "
                         "single video is a list of one.",
        "clips": [{
            "clip_id": clip_id,
            "abs_path": str(video.resolve()),
            "rel_path": video.name,
            "fps": info["fps"],
            "n_frames_declared": info["n_frames"],
            "delivered_width": info["width"],
            "delivered_height": info["height"],
            "_delivered_dims_are": "measured by decoding one frame, NOT read from the container - a "
                                   "rotated phone clip declares the transpose of what it delivers",
            "view_class": "unverified",
            "subject_id": "subject",
            "subject_display_name": "subject",
            "stature_m": height_m,
            "filename_labels": {},
        }],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")

    subjects = {
        "schema": "tennisstroke_subjects_v1",
        "_handedness_is_load_bearing": (
            "FOREHAND AND BACKHAND INVERT IF THIS IS WRONG. The rule is 'struck on the dominant "
            "side = forehand', signed by the player's own dominant shoulder, so a left-hander "
            "labelled right-handed gets every groundstroke backwards. Serve is unaffected: the "
            "toss-arm test is symmetric. This is why --handedness is required and has no default."),
        "subjects": {"subject": {
            "display_name": "subject",
            "handedness": handedness,
            "handedness_source": "supplied on the command line by the caller",
            "stature_m": height_m,
        }},
        "_reference_fallback": {
            "stature_m": 1.75,
            "_note": "Population-average standing height, used ONLY to turn pixels into metres when "
                     "--height is absent. Classification never reads it: types are decided in trunk "
                     "lengths, which are dimensionless. Any speed in m/s is proportional to this "
                     "number, so an unstated height makes speeds indicative, not measured.",
        },
    }
    (workdir / "subjects.json").write_text(json.dumps(subjects, indent=1), encoding="utf-8")
    return out / "manifest.json"


def stage(name: str, args: list[str], workdir: Path, quiet: bool) -> None:
    """Run one stage as a subprocess and FAIL LOUDLY.

    A stage that exits non-zero stops the run. The alternative - carry on and let the next stage read
    a file that was never written - produces a confident empty result, which is the worst possible
    output for a tool whose whole claim is that it refuses to guess.
    """
    env = {**os.environ, "TENNISSTROKE_WORKDIR": str(workdir)}
    cmd = [sys.executable, "-m", f"tennisstroke.{name}", *args]
    t = time.time()
    if not quiet:
        print(f"  [{name}] {' '.join(args)}", flush=True)
    r = subprocess.run(cmd, env=env, cwd=str(Path(__file__).resolve().parents[1]),
                       capture_output=quiet, text=True)
    if r.returncode != 0:
        if quiet:
            print(r.stdout or "", file=sys.stderr)
            print(r.stderr or "", file=sys.stderr)
        die(f"stage '{name}' exited {r.returncode}. Nothing downstream was run.", r.returncode)
    if not quiet:
        print(f"  [{name}] done in {time.time() - t:.1f}s", flush=True)


def summarise(clip_dir: Path, two_pass: bool) -> dict:
    strokes_p = clip_dir / "strokes.json"
    if not strokes_p.exists():
        die(f"no strokes.json at {strokes_p} - the classify stage did not write its output")
    doc = json.loads(strokes_p.read_text(encoding="utf-8"))
    strokes = doc.get("strokes") or []
    by_type: dict[str, int] = {}
    by_source: dict[str, int] = {}
    for s in strokes:
        by_type[s.get("stroke_type", "?")] = by_type.get(s.get("stroke_type", "?"), 0) + 1
        src = ((s.get("classification_cues") or s.get("cues") or {})
               .get("side_offset_source") or "n/a")
        by_source[src] = by_source.get(src, 0) + 1
    return {"n": len(strokes), "by_type": by_type, "by_source": by_source,
            "racket_pass_ran": two_pass, "doc": doc}


def main() -> int:
    ap = argparse.ArgumentParser(
        prog="python -m tennisstroke.run",
        description="Classify tennis strokes in one video from 2D pose. No 3D, no court, no calibration.")
    ap.add_argument("video", type=Path)
    # REQUIRED, NOT DEFAULTED. See _handedness_is_load_bearing above: a wrong default silently
    # inverts every groundstroke label, and a silent inversion is worse than a refusal to start.
    ap.add_argument("--handedness", required=True, choices=["right", "left"],
                    help="the player's racket hand. REQUIRED: forehand and backhand invert if wrong")
    ap.add_argument("--height", type=float, default=None, metavar="M",
                    help="standing height in metres. Optional - only speeds in m/s need it; "
                         "classification is dimensionless")
    ap.add_argument("--out", type=Path, default=Path("out"),
                    help="output directory (default: ./out)")
    ap.add_argument("--no-equipment", action="store_true",
                    help="skip racket/ball detection: ~20x faster, but forehand/backhand falls back "
                         "to the wrist offset, which is about 5x weaker")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--stride", type=int, default=1, help="process every Nth frame")
    ap.add_argument("--max-frames", type=int, default=0, help="0 = all")
    ap.add_argument("--annotate", action="store_true", help="also write an annotated video")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()

    if not a.video.exists():
        die(f"{a.video} does not exist")
    if a.height is not None and not (1.0 <= a.height <= 2.3):
        die(f"--height {a.height} is outside 1.0-2.3 m. It is metres, not centimetres.")

    workdir = a.out.resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    clip_id = "".join(c if (c.isalnum() or c in "-_") else "_" for c in a.video.stem) or "clip"

    info = probe(a.video)
    print(f"tennisstroke - {a.video.name}")
    print(f"  {info['width']}x{info['height']} delivered, {info['fps']:.2f} fps, "
          f"{info['n_frames']} frames")
    print(f"  {a.handedness}-handed"
          + (f", {a.height} m" if a.height else ", height not given (speeds will be indicative)"))
    print(f"  workdir {workdir}")

    build_manifest(a.video, info, workdir, clip_id, a.handedness, a.height)
    # The package's own configs travel with the package, so a checkout is self-sufficient.
    for j in ("thresholds.json", "anthropometrics.json", "rtmpose_to_tennis_schema.json"):
        shutil.copy(PKG_CONFIG / j, workdir / j)

    cfg = ["--config", str(workdir / "thresholds.json"),
           "--subjects", str(workdir / "subjects.json"),
           "--sportconfig", str(workdir / "anthropometrics.json")]

    print("\npose")
    pose_args = ["--clip", clip_id, "--device", a.device, "--stride", str(a.stride),
                 "--mapping", str(workdir / "rtmpose_to_tennis_schema.json")]
    if a.max_frames:
        pose_args += ["--max-frames", str(a.max_frames)]
    if a.annotate:
        pose_args += ["--annotate"]
    stage("pose", pose_args, workdir, a.quiet)

    print("\nclassify (pass 1 - no racket yet, so the wrist decides the side)")
    stage("classify", ["--clip", clip_id, *cfg], workdir, a.quiet)

    two_pass = not a.no_equipment
    if two_pass:
        print("\nequipment (racket + ball, inside the stroke windows only)")
        stage("equipment", ["--clip", clip_id], workdir, a.quiet)
        print("\nclassify (pass 2 - the racket decides the side; THIS is the output that ships)")
        stage("classify", ["--clip", clip_id, *cfg], workdir, a.quiet)
    else:
        print("\nequipment SKIPPED (--no-equipment): forehand/backhand rests on the wrist offset, "
              "which is about 5x weaker. side_offset_source records this on every stroke.")

    clip_dir = workdir / "data" / "outputs" / clip_id
    s = summarise(clip_dir, two_pass)

    print("\n" + "=" * 66)
    print(f"{s['n']} stroke(s)")
    for t, c in sorted(s["by_type"].items(), key=lambda kv: -kv[1]):
        print(f"   {c:3d}  {t}")
    if s["by_source"]:
        print("\n  side decided by:")
        for src, c in sorted(s["by_source"].items(), key=lambda kv: -kv[1]):
            print(f"   {c:3d}  {src}")
    print("\n  files:")
    for f in ("strokes.json", "phases.json", "stroke_meta.json", "joints.json",
              "ball_track.json", "annotated.mp4"):
        p = clip_dir / f
        if p.exists():
            print(f"   {p}  ({p.stat().st_size:,} B)")
    print("=" * 66)
    if not s["n"]:
        print("\nNo strokes found. That is a real answer, not a crash. Most common causes:\n"
              "  - the player is small in frame, so pose confidence never clears the gate\n"
              "  - the clip contains no full-speed stroke, so the speed gate hit its floor\n"
              "  - the camera moves (this expects a static camera)\n"
              f"  stroke_meta.json in {clip_dir} records which gate rejected what.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
