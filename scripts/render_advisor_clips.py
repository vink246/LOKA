#!/usr/bin/env python3
"""Render advisor-deck third-person clips + copy ego stills from stored episodes.

Nav: walls/ceiling fully hidden; optional light dimming for photoreal washout.
Curb/stairs: fixed free camera from the side (elevation profile of the geometry).
Gap: tracking oblique (unchanged).
"""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from loka.harness.config import RecordingSpec
from loka.harness import render as render_mod


MASTER = Path("results/g1_master/pace_20261202_master")
OUT = Path("results/advisor_deck")

# Photoreal nav washout: dim headlight + room lights for presentation clips.
NAV_LIGHT_SCALE = 0.42


@dataclass(frozen=True)
class Clip:
    key: str
    unit: str
    kind: str  # nav | side_elevation | terrain
    ego: str  # mid | start
    note: str = ""


CLIPS = (
    Clip(
        "nav_object_goal_success",
        "nav_object_goal__nominal__loka_vision_gpt62_sol__trial_07",
        "nav",
        "mid",
        "deeper left / table-side path vs route corridor",
    ),
    Clip(
        "nav_route_success",
        "nav_route__nominal__loka_vision_gpt62_sol__trial_01",
        "nav",
        "mid",
        "route_followed; shorter clean success",
    ),
    Clip(
        "curb_success",
        "curb__nominal__loka_vision_gpt62_sol__trial_00",
        "side_elevation",
        "start",
        "fixed side view of curb geometry",
    ),
    Clip(
        "stairs_success",
        "stairs_regular__nominal__loka_vision_gpt62_sol__trial_00",
        "side_elevation",
        "start",
        "fixed side view of stair geometry",
    ),
    Clip(
        "gap_success",
        "platform_gap__nominal__loka_vision_gpt62_sol__trial_00",
        "terrain",
        "start",
    ),
)


def _recording(kind: str) -> RecordingSpec:
    if kind == "nav":
        return RecordingSpec(
            enabled=False,
            fps=30.0,
            width=1280,
            height=720,
            azimuth=100.0,
            elevation=-28.0,
            distance=5.0,
        )
    if kind == "side_elevation":
        # True side elevation: azimuth 90 looks from -y (matches scene.xml
        # side_follow). Low elevation so risers read as steps, not a slab.
        return RecordingSpec(
            enabled=False,
            fps=30.0,
            width=1280,
            height=720,
            azimuth=90.0,
            elevation=-8.0,
            distance=3.8,
        )
    return RecordingSpec(
        enabled=False,
        fps=30.0,
        width=1280,
        height=720,
        azimuth=135.0,
        elevation=-25.0,
        distance=3.5,
    )


def _terrain_side_lookat(meta: dict) -> tuple[float, float, float]:
    """World point at the middle of the raised flight, for a fixed side camera."""
    terrain = list(meta.get("terrain") or [])
    flights = [f for f in terrain if str(f.get("kind", "stairs")).lower() != "wall"]
    if not flights:
        return (1.5, 0.0, 0.25)
    f0 = flights[0]
    x0 = float(f0.get("x", 1.0))
    steps = int(f0.get("steps", 1))
    tread = float(f0.get("tread", 0.3))
    landing = float(f0.get("landing", 1.0))
    riser = f0.get("riser", 0.1)
    if isinstance(riser, (list, tuple)):
        height = float(sum(float(r) for r in riser))
    else:
        height = float(riser) * max(steps, 1)
    # Flight climbs along +x from x0; look at mid-flight, mid-height.
    x_mid = x0 + 0.5 * (steps * tread + 0.35 * landing)
    z_mid = 0.5 * height + 0.08
    return (x_mid, 0.0, z_mid)


def _model_path(meta: dict) -> str:
    model_path = "models/g1/scene.xml"
    scene = meta.get("scene")
    if scene:
        from loka.scene_props import load_scene_meta

        scene_meta = load_scene_meta(str(scene))
        if scene_meta.get("model_path"):
            model_path = scene_meta["model_path"]
    return model_path


def render_one(
    clip: Clip,
    *,
    master: Path,
    out_dir: Path,
    until_s: float | None = None,
    out_name: str | None = None,
) -> Path:
    unit = master / clip.unit
    if not (unit / "render.npz").is_file():
        raise FileNotFoundError(unit / "render.npz")
    meta = json.loads((unit / "metadata.json").read_text(encoding="utf-8"))
    model_path = _model_path(meta)
    recording = _recording(clip.kind)

    fixed_lookat = None
    light_scale = None
    if clip.kind == "side_elevation":
        fixed_lookat = _terrain_side_lookat(meta)
    if clip.kind == "nav":
        light_scale = NAV_LIGHT_SCALE

    out_mp4 = render_mod.render_episode_dir(
        unit,
        recording=recording,
        model_path=str(model_path),
        wall_alpha=0.0 if clip.kind == "nav" else None,
        fixed_lookat=fixed_lookat,
        light_scale=light_scale,
        until_s=until_s,
    )

    dest_name = out_name or f"{clip.key}.mp4"
    dest = out_dir / dest_name
    shutil.copy2(out_mp4, dest)
    if until_s is None:
        sidecar = unit / f"advisor_{clip.key}.mp4"
        if out_mp4.resolve() != sidecar.resolve():
            shutil.copy2(out_mp4, sidecar)
    return dest


def copy_ego(clip: Clip, *, master: Path, out_dir: Path) -> Path:
    frames = sorted((master / clip.unit / "frames").glob("turn_*.png"))
    if not frames:
        raise FileNotFoundError(f"no ego frames in {clip.unit}/frames")
    if clip.ego == "start":
        src = frames[0]
        tag = "ego_start"
    else:
        src = frames[len(frames) // 2]
        tag = "ego_mid"
    dest = out_dir / f"{clip.key}_{tag}.png"
    shutil.copy2(src, dest)
    return dest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--master", type=Path, default=MASTER)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument(
        "--only",
        default=None,
        help="Comma-separated clip keys to render (default: all).",
    )
    parser.add_argument(
        "--preview-s",
        type=float,
        default=None,
        help="If set, only encode [0, preview-s] and write <key>_preview.mp4.",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    wanted = None
    if args.only:
        wanted = {p.strip() for p in args.only.split(",") if p.strip()}

    manifest = []
    for clip in CLIPS:
        if wanted is not None and clip.key not in wanted:
            continue
        print(f"== {clip.key}  {clip.unit}  ({clip.note or clip.kind})", flush=True)
        if args.preview_s is None:
            ego = copy_ego(clip, master=args.master, out_dir=args.out)
            print(f"   ego -> {ego}", flush=True)
        out_name = (
            f"{clip.key}_preview.mp4" if args.preview_s is not None else None
        )
        mp4 = render_one(
            clip,
            master=args.master,
            out_dir=args.out,
            until_s=args.preview_s,
            out_name=out_name,
        )
        print(f"   mp4 -> {mp4}", flush=True)
        if args.preview_s is None:
            manifest.append(
                {
                    "key": clip.key,
                    "unit": clip.unit,
                    "note": clip.note,
                    "mp4": str(mp4),
                    "ego": str(args.out / f"{clip.key}_{'ego_start' if clip.ego == 'start' else 'ego_mid'}.png"),
                }
            )

    if manifest:
        (args.out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"Wrote {args.out / 'MANIFEST.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
