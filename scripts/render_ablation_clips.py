#!/usr/bin/env python3
"""Render weak-knee seed where LOKA succeeds and all three ablations fail."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from loka.harness import render as render_mod
from loka.harness.config import RecordingSpec

MASTER = Path("results/g1_master/pace_20261202_master")
OUT = Path("results/advisor_deck")
SEED = 1
PERT = "weak_right_knee"
BASES = {
    "loka": "ablation_loka_success",
    "loka_raw_telemetry": "ablation_raw_telemetry_fail",
    "loka_cost_detector": "ablation_cost_detector_fail",
    "loka_raw_and_cost": "ablation_raw_and_cost_fail",
}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    recording = RecordingSpec(
        enabled=False,
        fps=30.0,
        width=1280,
        height=720,
        azimuth=135.0,
        elevation=-25.0,
        distance=3.5,
    )
    manifest_rows = []
    for base, key in BASES.items():
        unit = MASTER / f"goto_goal__{PERT}__{base}__trial_{SEED:02d}"
        if not (unit / "render.npz").is_file():
            raise FileNotFoundError(unit / "render.npz")
        done = json.loads((unit / "done.json").read_text(encoding="utf-8"))
        print(f"== {key}  {unit.name}  outcome={done.get('outcome')}", flush=True)
        mp4 = render_mod.render_episode_dir(
            unit,
            recording=recording,
            model_path="models/g1/scene.xml",
        )
        dest = OUT / f"{key}.mp4"
        shutil.copy2(mp4, dest)
        shutil.copy2(mp4, unit / f"advisor_{key}.mp4")
        print(f"   -> {dest}", flush=True)
        manifest_rows.append(
            {
                "key": key,
                "unit": unit.name,
                "outcome": done.get("outcome"),
                "seed": SEED,
                "perturbation": PERT,
                "baseline": base,
                "mp4": str(dest),
                "note": (
                    "Shared seed: full LOKA succeeds; compressor ablation "
                    "(raw telemetry), detector ablation (cost), and both fail."
                ),
            }
        )

    man_path = OUT / "MANIFEST.json"
    existing = []
    if man_path.is_file():
        existing = json.loads(man_path.read_text(encoding="utf-8"))
        existing = [e for e in existing if not str(e.get("key", "")).startswith("ablation_")]
    existing.extend(manifest_rows)
    man_path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {man_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
