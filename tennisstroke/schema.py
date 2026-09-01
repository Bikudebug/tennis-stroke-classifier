#!/usr/bin/env python3
"""RTMPose keypoints -> production joints.json schema adapter (tennis experiment).

PURE mapping logic — no models, no cv2, no AWS, no I/O beyond reading the mapping
config. This is the layer that lets RTMPose feed a copy of the production
the downstream stroke consumer without changing it: it re-expresses an RTMPose frame in the
exact schema that code consumes.

Adapted from an equivalent adapter written for another sport in the same codebase
(read-only reuse; the original is untouched). Changes for tennis:
  * Supports BOTH coco_17 and coco_wholebody_133 so the pose backend is swappable.
  * downstream_required_joints is split stroke_labeler / biomechanics and verified
    against the real tennis consumers.
  * Adds the Hawk-Eye camelCase name bridge for professional-reference comparison.

Target schema (per person, per frame), verified against a real production sample:
    keypoints: { <name>: {x, y, x_px, y_px, confidence, visible} }
    x,y = normalized 0..1 ; x_px,y_px = pixels ; confidence = float ; visible = bool

Design rules:
  * Every index comes from config/rtmpose_to_tennis_schema.json — nothing hardcoded.
  * neck / mid_hip are explicit midpoint approximations, flagged as such.
  * Joints the format cannot supply are listed in `unavailable` and OMITTED, never
    synthesized, so no metric silently consumes a fabricated point.
  * visible = (score >= threshold), mirroring the Sapiens2 visible-bool that
    the downstream stroke consumer gates on.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional


class MappingError(ValueError):
    """The keypoint input or mapping config is malformed — fail loud."""


def load_mapping(config_path: str | Path, fmt: str) -> dict[str, Any]:
    """Load the mapping config and select one keypoint format.

    Returns a flattened spec for `fmt` with the shared settings merged in, so
    callers never have to know the file's nesting.
    """
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    formats = cfg.get("formats") or {}
    if fmt not in formats:
        raise MappingError(
            f"unknown keypoint format {fmt!r}; available: {sorted(formats)}"
        )
    spec = dict(formats[fmt])
    spec["format"] = fmt
    spec["visible_score_threshold"] = cfg.get("visible_score_threshold", 0.3)
    spec["downstream_required_joints"] = cfg.get("downstream_required_joints", {})
    spec["hawkeye_name_map"] = cfg.get("hawkeye_name_map", {})
    return spec


def _kp(x_px: float, y_px: float, score: float, w: int, h: int, thr: float,
        approximated: bool = False) -> dict:
    """Build one production-schema keypoint dict from a pixel coord + score."""
    kp = {
        "x": (x_px / w) if w else 0.0,
        "y": (y_px / h) if h else 0.0,
        "x_px": float(x_px),
        "y_px": float(y_px),
        "confidence": float(score),
        "visible": bool(score >= thr),
    }
    if approximated:
        # Provenance so downstream can tell a measured joint from a derived one.
        kp["approximated"] = True
    return kp


def map_keypoints(
    kpts: list,
    frame_w: int,
    frame_h: int,
    spec: dict[str, Any],
) -> tuple[dict[str, dict], dict[str, Any]]:
    """Map one frame's keypoints into the production schema.

    `kpts`: list of [x_px, y_px, score] triples in the spec's format order.
    Returns (schema_keypoints, extras).
    """
    expected = int(spec["expected_num_keypoints"])
    if len(kpts) != expected:
        raise MappingError(
            f"expected {expected} keypoints for format {spec['format']}, got {len(kpts)}"
        )
    thr = float(spec.get("visible_score_threshold", 0.3))

    def triple(i: int) -> tuple[float, float, float]:
        row = kpts[i]
        return float(row[0]), float(row[1]), float(row[2])

    out: dict[str, dict] = {}

    # --- direct 1:1 joints ---
    for name, idx in spec.get("direct", {}).items():
        if name.startswith("_"):
            continue
        x, y, s = triple(int(idx))
        out[name] = _kp(x, y, s, frame_w, frame_h, thr)

    # --- approximate (midpoint) joints ---
    for name, sp in spec.get("approximate", {}).items():
        if name.startswith("_"):
            continue
        if sp.get("op") != "midpoint":
            raise MappingError(f"unsupported approximate op for {name}: {sp.get('op')}")
        a, b = (int(i) for i in sp["from"])
        ax, ay, as_ = triple(a)
        bx, by, bs = triple(b)
        out[name] = _kp((ax + bx) / 2.0, (ay + by) / 2.0,
                        min(as_, bs), frame_w, frame_h, thr, approximated=True)

    # --- extras sidecar (rich keypoints; kept OUT of the detector schema) ---
    extras: dict[str, Any] = {}
    for group, span in (spec.get("extras_sidecar") or {}).items():
        if group.startswith("_"):
            continue
        lo, hi = int(span[0]), int(span[1])
        extras[group] = [
            _kp(kpts[i][0], kpts[i][1], kpts[i][2], frame_w, frame_h, thr)
            for i in range(lo, hi + 1)
        ]
    return out, extras


def build_frame(
    frame_idx: int,
    timestamp_ms: float,
    fps: float,
    persons: list[dict],
    frame_w: int,
    frame_h: int,
    spec: dict[str, Any],
    ball: Optional[dict] = None,
    racket: Optional[dict] = None,
) -> tuple[dict, dict]:
    """Assemble one production-schema frame from N detected persons.

    `persons`: [{"track_id": int, "keypoints": [[x,y,score], ...], "bbox": [...]}]
    Multi-person is required for tennis: the WTA clips and the primary subject the serve set have a second
    person in frame, and the downstream consumer's primary-person selection needs them all
    to pick the player by swing energy.

    `ball` / `racket` are optional per-frame object detections, matching the real
    production frames (verified against a production sample, in which the ball is
    present on only some frames and the racket appears as an explicit null). Shape:
    ``{"x_px", "y_px", "x", "y", "confidence", "box": [x0,y0,x1,y1]}``. Emitted
    as explicit ``None`` when absent so the key is always present and downstream
    never has to distinguish "missing key" from "not detected".

    Returns (frame_dict, extras_entry).
    """
    mapped_persons = []
    extras_persons = []
    for p in persons:
        kp, extras = map_keypoints(p["keypoints"], frame_w, frame_h, spec)
        person = {"track_id": int(p.get("track_id", 0)), "keypoints": kp}
        if p.get("bbox") is not None:
            person["bbox"] = [float(v) for v in p["bbox"]]
        if p.get("det_score") is not None:
            person["det_score"] = float(p["det_score"])
        mapped_persons.append(person)
        if extras:
            extras_persons.append(
                {"track_id": int(p.get("track_id", 0)), "extras": extras}
            )

    frame = {
        "frame_idx": int(frame_idx),
        "timestamp_ms": float(timestamp_ms),
        "fps": float(fps),
        "persons": mapped_persons,
        "ball": ball,
        "racket": racket,
    }
    extras_entry = {"frame_idx": int(frame_idx), "persons": extras_persons}
    return frame, extras_entry


def verify_downstream_coverage(spec: dict[str, Any]) -> dict[str, list]:
    """Static check: every joint the tennis consumers require is produced.

    Returns {'ok', 'missing', 'approximated', 'unavailable'}. A non-empty
    'missing' must abort the run — a downstream metric would otherwise read a
    joint that never exists and silently degrade.
    """
    req = spec.get("downstream_required_joints", {})
    direct = {k for k in spec.get("direct", {}) if not k.startswith("_")}
    approx = {k for k in spec.get("approximate", {}) if not k.startswith("_")}
    produced = direct | approx

    need: list[str] = []
    for group, joints in req.items():
        if group.startswith("_"):
            continue
        need.extend(joints)
    # Preserve order, drop duplicates across groups.
    seen: set[str] = set()
    need = [j for j in need if not (j in seen or seen.add(j))]

    return {
        "ok": [j for j in need if j in produced],
        "missing": [j for j in need if j not in produced],
        "approximated": sorted(approx),
        "unavailable": list((spec.get("unavailable") or {}).get("joints", [])),
    }


def to_hawkeye_name(joint: str, spec: dict[str, Any]) -> Optional[str]:
    """production snake_case -> Hawk-Eye camelCase, or None if no equivalent."""
    return (spec.get("hawkeye_name_map") or {}).get(joint)


def from_hawkeye_name(joint: str, spec: dict[str, Any]) -> Optional[str]:
    """Hawk-Eye camelCase -> production snake_case, or None if no equivalent."""
    for snake, camel in (spec.get("hawkeye_name_map") or {}).items():
        if camel == joint:
            return snake
    return None
