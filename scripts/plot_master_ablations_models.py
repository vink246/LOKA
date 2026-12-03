#!/usr/bin/env python3
"""Overview plots from the assembled G1 master summary (12_02_summary.csv).

Produces:
  1. Ablations × metrics × tasks (goto_goal perturbations + stand_push)
  2. Flat model ladder × metrics × tasks
  3. Vision model ladder × metrics × tasks
  4. Per-task vision terrain metrics (curb / stairs / gap)
  5. Photoreal nav comparison (object goal + route)
  6. Photoreal nav path traces (object goal + route)

Usage:
  python scripts/plot_master_ablations_models.py
  python scripts/plot_master_ablations_models.py \\
      --summary results/g1_master/12_02_summary.csv \\
      --out-dir results/g1_master/plots
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SUMMARY = ROOT / "results/g1_master/12_02_summary.csv"
DEFAULT_OUT = ROOT / "results/g1_master/plots"
DEFAULT_MASTER_RUN = ROOT / "results/g1_master/pace_20261202_master"

ABLATIONS = (
    "loka",
    "loka_raw_telemetry",
    "loka_cost_detector",
    "loka_raw_and_cost",
)
ABLATION_LABELS = {
    "loka": "LOKA (full)",
    "loka_raw_telemetry": "raw telemetry",
    "loka_cost_detector": "cost detector",
    "loka_raw_and_cost": "raw + cost",
}
ABLATION_COLORS = {
    "loka": "#1f77b4",
    "loka_raw_telemetry": "#ff7f0e",
    "loka_cost_detector": "#d62728",
    "loka_raw_and_cost": "#9467bd",
}

FLAT_MODELS = (
    "loka",
    "loka_gpt61_sol",
    "loka_claude_haiku",
    "loka_claude_sonnet",
)
VISION_MODELS = (
    "loka_vision",
    "loka_vision_gpt62_sol",
)
MODEL_LABELS = {
    "loka": "gpt-6-luna",
    "loka_gpt61_sol": "gpt-6.1-sol",
    "loka_claude_haiku": "Claude Haiku 5.5",
    "loka_claude_sonnet": "Claude Sonnet 5.5",
    "loka_vision": "gpt-6-luna",
    "loka_vision_gpt62_sol": "gpt-6.2-sol",
}
MODEL_COLORS = {
    "loka": "#1f77b4",
    "loka_gpt61_sol": "#2ca02c",
    "loka_claude_haiku": "#ff7f0e",
    "loka_claude_sonnet": "#9467bd",
    "loka_vision": "#1f77b4",
    "loka_vision_gpt62_sol": "#2ca02c",
}

GOTO_PERTS = (
    "nominal",
    "torso_mass",
    "shoulder_mass",
    "weak_right_knee",
    "low_friction",
    "shove",
)
GOTO_LABELS = {
    "nominal": "nominal",
    "torso_mass": "torso\nmass",
    "shoulder_mass": "shoulder\nmass",
    "weak_right_knee": "weak\nknee",
    "low_friction": "low\nfriction",
    "shove": "shove",
}
VISION_TASKS = (
    "curb",
    "stairs_regular",
    "platform_gap",
    "nav_object_goal",
    "nav_route",
)
VISION_LABELS = {
    "curb": "curb",
    "stairs_regular": "stairs",
    "platform_gap": "platform\ngap",
    "nav_object_goal": "nav\nobject",
    "nav_route": "nav\nroute",
}
NAV_TASKS = (
    "nav_object_goal",
    "nav_route",
)
NAV_LABELS = {
    "nav_object_goal": "object goal",
    "nav_route": "route",
}
NAV_MODEL_LABELS = {
    "loka_vision": "gpt-6-luna",
    "loka_vision_gpt62_sol": "gpt-6.2-sol",
}
TERRAIN_TASKS = (
    "curb",
    "stairs_regular",
    "platform_gap",
)
TERRAIN_TITLES = {
    "curb": "Curb",
    "stairs_regular": "Stairs",
    "platform_gap": "Gap",
}
TERRAIN_FILENAMES = {
    "curb": "master_curb_metrics.png",
    "stairs_regular": "master_stairs_metrics.png",
    "platform_gap": "master_gap_metrics.png",
}


def _f(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _mean_sem(values: list[float]) -> tuple[float | None, float]:
    if not values:
        return None, 0.0
    arr = np.asarray(values, dtype=float)
    mean = float(arr.mean())
    if arr.size < 2:
        return mean, 0.0
    return mean, float(arr.std(ddof=1) / math.sqrt(arr.size))


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def goto_metric(
    rows: list[dict[str, str]],
    baseline: str,
    perturbation: str,
    metric: str,
) -> tuple[float | None, float]:
    group = [
        row
        for row in rows
        if row.get("task") == "goto_goal"
        and row.get("baseline") == baseline
        and row.get("perturbation") == perturbation
    ]
    if metric == "successes":
        return float(sum(1 for row in group if (_f(row.get("num_successes")) or 0.0) > 0.5)), 0.0
    if metric == "falls":
        return float(sum(1 for row in group if (_f(row.get("num_falls")) or 0.0) > 0.5)), 0.0
    if metric == "time_to_goal_s":
        values = [
            value
            for row in group
            if (_f(row.get("num_successes")) or 0.0) > 0.5
            for value in [_f(row.get("time_to_goal_s"))]
            if value is not None
        ]
        return _mean_sem(values)
    if metric == "path_efficiency":
        values = [
            value
            for row in group
            if (_f(row.get("num_successes")) or 0.0) > 0.5
            for value in [_f(row.get("path_efficiency"))]
            if value is not None
        ]
        return _mean_sem(values)
    raise KeyError(metric)


def stand_push_force(
    rows: list[dict[str, str]], baseline: str
) -> tuple[float | None, float]:
    values = [
        value
        for row in rows
        if row.get("task") == "stand_push" and row.get("baseline") == baseline
        for value in [_f(row.get("max_push_force_n"))]
        if value is not None
    ]
    return _mean_sem(values)


def vision_metric(
    rows: list[dict[str, str]],
    baseline: str,
    task: str,
    metric: str,
) -> tuple[float | None, float]:
    group = [
        row
        for row in rows
        if row.get("task") == task and row.get("baseline") == baseline
    ]
    if metric == "successes":
        return float(sum(1 for row in group if (_f(row.get("num_successes")) or 0.0) > 0.5)), 0.0
    if metric == "falls":
        return float(sum(1 for row in group if (_f(row.get("num_falls")) or 0.0) > 0.5)), 0.0
    if metric == "time_to_goal_s":
        values = [
            value
            for row in group
            if (_f(row.get("num_successes")) or 0.0) > 0.5
            for value in [_f(row.get("time_to_goal_s"))]
            if value is not None
        ]
        return _mean_sem(values)
    if metric == "path_efficiency":
        values = [
            value
            for row in group
            if (_f(row.get("num_successes")) or 0.0) > 0.5
            for value in [_f(row.get("path_efficiency"))]
            if value is not None
        ]
        return _mean_sem(values)
    if metric == "highest_step_m":
        values = [
            value
            for row in group
            for value in [_f(row.get("highest_step_m"))]
            if value is not None
        ]
        return _mean_sem(values)
    if metric == "route_followed":
        # Count of route-followed successes (nav_route only).
        total = 0.0
        for row in group:
            value = _f(row.get("route_followed"))
            if value is not None:
                total += value
        return total, 0.0
    raise KeyError(metric)


def _style_axes(ax, ylabel: str, title: str, ymax: float | None = None) -> None:
    ax.set_ylabel(ylabel, fontsize=12, fontweight="semibold")
    ax.set_title(title, fontsize=13, fontweight="bold", pad=8)
    ax.tick_params(axis="both", labelsize=11)
    ax.grid(True, axis="y", alpha=0.28, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    if ymax is not None:
        ax.set_ylim(0.0, ymax)


def _grouped_bars(
    ax,
    categories: list[str],
    category_labels: list[str],
    series: list[str],
    series_labels: dict[str, str],
    colors: dict[str, str],
    values_fn,
    *,
    annotate: bool = False,
    fmt: str = "{:.0f}",
    err: bool = False,
    annotate_fontsize: float = 9.0,
    max_width: float = 0.2,
) -> None:
    n_cat = len(categories)
    n_ser = len(series)
    x = np.arange(n_cat, dtype=float)
    width = min(0.82 / max(n_ser, 1), max_width)
    for index, name in enumerate(series):
        heights = []
        errors = []
        for category in categories:
            mean, sem = values_fn(name, category)
            heights.append(np.nan if mean is None else mean)
            errors.append(0.0 if mean is None else sem)
        offset = (index - (n_ser - 1) / 2.0) * width
        finite = [h for h in heights if not math.isnan(h)]
        pad = 0.0 if not finite else max(0.08, 0.018 * max(finite))
        bars = ax.bar(
            x + offset,
            [0.0 if math.isnan(h) else h for h in heights],
            width=width * 0.92,
            color=colors[name],
            edgecolor="white",
            linewidth=0.6,
            label=series_labels[name],
            yerr=errors if err else None,
            capsize=2.5 if err else 0.0,
            error_kw={"elinewidth": 1.0, "ecolor": "#333333"},
        )
        if annotate:
            for bar, height, sem in zip(bars, heights, errors):
                if math.isnan(height):
                    continue
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    height + (sem if err else 0.0) + pad,
                    fmt.format(height),
                    ha="center",
                    va="bottom",
                    fontsize=annotate_fontsize,
                    color="#222222",
                    clip_on=False,
                )
    ax.set_xticks(x, category_labels)


def _single_category_bars(
    ax,
    series: list[str],
    series_labels: dict[str, str],
    colors: dict[str, str],
    values_fn,
    *,
    fmt: str = "{:.0f}",
    err: bool = True,
    ylabel: str = "",
    title: str = "",
) -> None:
    """Wide horizontal-ish vertical bars for a one-category metric (stand-push)."""
    means = []
    errors = []
    for name in series:
        mean, sem = values_fn(name, "stand_push")
        means.append(np.nan if mean is None else mean)
        errors.append(0.0 if mean is None else sem)
    x = np.arange(len(series), dtype=float)
    bars = ax.bar(
        x,
        [0.0 if math.isnan(h) else h for h in means],
        width=0.62,
        color=[colors[name] for name in series],
        edgecolor="white",
        linewidth=0.8,
        yerr=errors if err else None,
        capsize=4.0 if err else 0.0,
        error_kw={"elinewidth": 1.2, "ecolor": "#333333"},
    )
    for bar, height, sem, name in zip(bars, means, errors, series):
        if math.isnan(height):
            continue
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            height + (sem if err else 0.0) + max(abs(height) * 0.02, 4.0),
            fmt.format(height),
            ha="center",
            va="bottom",
            fontsize=12,
            fontweight="semibold",
            color="#222222",
            clip_on=False,
        )
        # Keep series identity under each bar (legend also present).
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            -0.02,
            series_labels[name].replace(" ", "\n"),
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=11,
            linespacing=1.15,
            color="#222222",
        )
    ax.set_xticks([])
    finite = [h + e for h, e in zip(means, errors) if not math.isnan(h)]
    top = max(finite) * 1.18 if finite else 1.0
    _style_axes(ax, ylabel, title, ymax=top)


def _new_figure_body(figsize: tuple[float, float], body_rows: int, body_cols: int = 2):
    """Body grid with room at the top for a tightly packed title + legend."""
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=figsize)
    # Leave a modest top strip for title+legend; pack charts below.
    # Fewer rows → taller panels → titles sit higher, so reserve more headroom.
    if body_rows <= 1:
        top, bottom = 0.82, 0.16
    elif body_rows == 2:
        top, bottom = 0.88, 0.08
    else:
        top, bottom = 0.893, 0.06
    body = fig.add_gridspec(
        body_rows,
        body_cols,
        left=0.06,
        right=0.99,
        top=top,
        bottom=bottom,
        hspace=0.32 if body_rows >= 3 else 0.28,
        wspace=0.18,
        height_ratios=[1.0] * (body_rows - 1) + ([0.95] if body_rows >= 3 else [1.0]),
    )
    return fig, body


def _finish_figure(fig, title: str, handles, labels, *, ncol: int, out_path: Path) -> Path:
    # Short/wide figures need more figure-fraction gap between title and legend.
    short = fig.get_figheight() < 7.0
    title_y = 0.99 if short else 0.985
    legend_y = 0.93 if short else 0.955
    fig.text(
        0.5,
        title_y,
        title,
        ha="center",
        va="top",
        fontsize=16,
        fontweight="bold",
    )
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, legend_y),
        ncol=ncol,
        fontsize=12,
        frameon=False,
        handlelength=1.4,
        columnspacing=1.4,
        borderaxespad=0.0,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    import matplotlib.pyplot as plt

    plt.close(fig)
    return out_path


def plot_ablations(rows: list[dict[str, str]], out_path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.titlesize": 13,
            "axes.labelsize": 12,
            "figure.dpi": 160,
            "savefig.dpi": 220,
        }
    )

    fig, gs = _new_figure_body((16.0, 10.8), body_rows=3)
    ax_succ = fig.add_subplot(gs[0, 0])
    ax_fall = fig.add_subplot(gs[0, 1])
    ax_ttg = fig.add_subplot(gs[1, 0])
    ax_pe = fig.add_subplot(gs[1, 1])
    ax_push = fig.add_subplot(gs[2, :])

    cats = list(GOTO_PERTS)
    cat_labels = [GOTO_LABELS[c] for c in cats]

    def goto_fn(metric: str):
        def _fn(baseline: str, pert: str):
            return goto_metric(rows, baseline, pert, metric)

        return _fn

    _grouped_bars(
        ax_succ,
        cats,
        cat_labels,
        list(ABLATIONS),
        ABLATION_LABELS,
        ABLATION_COLORS,
        goto_fn("successes"),
        annotate=True,
    )
    _style_axes(ax_succ, "Count / 10", "Successes", ymax=11.5)

    _grouped_bars(
        ax_fall,
        cats,
        cat_labels,
        list(ABLATIONS),
        ABLATION_LABELS,
        ABLATION_COLORS,
        goto_fn("falls"),
        annotate=True,
    )
    _style_axes(ax_fall, "Count / 10", "Falls", ymax=11.5)

    _grouped_bars(
        ax_ttg,
        cats,
        cat_labels,
        list(ABLATIONS),
        ABLATION_LABELS,
        ABLATION_COLORS,
        goto_fn("time_to_goal_s"),
        annotate=True,
        fmt="{:.0f}",
        err=True,
    )
    _style_axes(ax_ttg, "Seconds (successes only)", "Time to goal (sim)")

    _grouped_bars(
        ax_pe,
        cats,
        cat_labels,
        list(ABLATIONS),
        ABLATION_LABELS,
        ABLATION_COLORS,
        goto_fn("path_efficiency"),
        annotate=True,
        fmt="{:.2f}",
        err=True,
        annotate_fontsize=8.0,
    )
    _style_axes(ax_pe, "Efficiency (successes only)", "Path efficiency", ymax=1.22)

    def push_fn(baseline: str, _category: str):
        return stand_push_force(rows, baseline)

    _single_category_bars(
        ax_push,
        list(ABLATIONS),
        ABLATION_LABELS,
        ABLATION_COLORS,
        push_fn,
        ylabel="Newtons",
        title="Stand-push: max survived force (shoulder mass)",
    )

    handles, labels = ax_succ.get_legend_handles_labels()
    return _finish_figure(
        fig,
        "Detector / compressor ablations",
        handles,
        labels,
        ncol=4,
        out_path=out_path,
    )


def plot_models_flat(rows: list[dict[str, str]], out_path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.titlesize": 13,
            "axes.labelsize": 12,
            "figure.dpi": 160,
            "savefig.dpi": 220,
        }
    )

    fig, gs = _new_figure_body((16.0, 10.8), body_rows=3)
    ax_succ = fig.add_subplot(gs[0, 0])
    ax_fall = fig.add_subplot(gs[0, 1])
    ax_ttg = fig.add_subplot(gs[1, 0])
    ax_pe = fig.add_subplot(gs[1, 1])
    ax_push = fig.add_subplot(gs[2, :])

    cats = list(GOTO_PERTS)
    cat_labels = [GOTO_LABELS[c] for c in cats]

    def goto_fn(metric: str):
        def _fn(baseline: str, pert: str):
            return goto_metric(rows, baseline, pert, metric)

        return _fn

    _grouped_bars(
        ax_succ,
        cats,
        cat_labels,
        list(FLAT_MODELS),
        MODEL_LABELS,
        MODEL_COLORS,
        goto_fn("successes"),
        annotate=True,
    )
    _style_axes(ax_succ, "Count / 10", "goto_goal successes", ymax=11.5)

    _grouped_bars(
        ax_fall,
        cats,
        cat_labels,
        list(FLAT_MODELS),
        MODEL_LABELS,
        MODEL_COLORS,
        goto_fn("falls"),
        annotate=True,
    )
    _style_axes(ax_fall, "Count / 10", "goto_goal falls", ymax=11.5)

    _grouped_bars(
        ax_ttg,
        cats,
        cat_labels,
        list(FLAT_MODELS),
        MODEL_LABELS,
        MODEL_COLORS,
        goto_fn("time_to_goal_s"),
        annotate=True,
        fmt="{:.0f}",
        err=True,
    )
    _style_axes(ax_ttg, "Seconds (successes only)", "goto_goal time to goal (sim)")

    _grouped_bars(
        ax_pe,
        cats,
        cat_labels,
        list(FLAT_MODELS),
        MODEL_LABELS,
        MODEL_COLORS,
        goto_fn("path_efficiency"),
        annotate=True,
        fmt="{:.2f}",
        err=True,
        annotate_fontsize=8.0,
    )
    _style_axes(ax_pe, "Efficiency (successes only)", "goto_goal path efficiency", ymax=1.22)

    def push_fn(baseline: str, _category: str):
        return stand_push_force(rows, baseline)

    _single_category_bars(
        ax_push,
        list(FLAT_MODELS),
        MODEL_LABELS,
        MODEL_COLORS,
        push_fn,
        ylabel="Newtons",
        title="Stand-push: max survived force (shoulder mass)",
    )

    handles, labels = ax_succ.get_legend_handles_labels()
    return _finish_figure(
        fig,
        "Orchestrator model ladder (flat)",
        handles,
        labels,
        ncol=4,
        out_path=out_path,
    )


def plot_models_vision(rows: list[dict[str, str]], out_path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.titlesize": 13,
            "axes.labelsize": 12,
            "figure.dpi": 160,
            "savefig.dpi": 220,
        }
    )

    fig, gs = _new_figure_body((16.5, 5.8), body_rows=1, body_cols=3)
    ax_succ = fig.add_subplot(gs[0, 0])
    ax_fall = fig.add_subplot(gs[0, 1])
    ax_ttg = fig.add_subplot(gs[0, 2])

    vis_cats = list(VISION_TASKS)
    vis_labels = [VISION_LABELS[c] for c in vis_cats]
    vision_labels = {
        "loka_vision": "gpt-6-luna",
        "loka_vision_gpt62_sol": "gpt-6.2-sol",
    }

    def vis_fn(metric: str):
        def _fn(baseline: str, task: str):
            return vision_metric(rows, baseline, task, metric)

        return _fn

    _grouped_bars(
        ax_succ,
        vis_cats,
        vis_labels,
        list(VISION_MODELS),
        vision_labels,
        MODEL_COLORS,
        vis_fn("successes"),
        annotate=True,
        max_width=0.32,
    )
    _style_axes(ax_succ, "Count / 10", "Successes", ymax=11.5)

    _grouped_bars(
        ax_fall,
        vis_cats,
        vis_labels,
        list(VISION_MODELS),
        vision_labels,
        MODEL_COLORS,
        vis_fn("falls"),
        annotate=True,
        max_width=0.32,
    )
    _style_axes(ax_fall, "Count / 10", "Falls", ymax=11.5)

    _grouped_bars(
        ax_ttg,
        vis_cats,
        vis_labels,
        list(VISION_MODELS),
        vision_labels,
        MODEL_COLORS,
        vis_fn("time_to_goal_s"),
        annotate=True,
        fmt="{:.0f}",
        err=True,
        max_width=0.32,
    )
    _style_axes(ax_ttg, "Seconds (successes only)", "Time to goal (sim)")

    handles, labels = ax_succ.get_legend_handles_labels()
    return _finish_figure(
        fig,
        "Orchestrator model ladder (vision)",
        handles,
        labels,
        ncol=2,
        out_path=out_path,
    )


def _nav_metric(
    rows: list[dict[str, str]],
    baseline: str,
    task: str,
    metric: str,
) -> tuple[float | None, float]:
    return vision_metric(rows, baseline, task, metric)


def plot_terrain_task_metrics(
    rows: list[dict[str, str]],
    task: str,
    out_path: Path,
) -> Path:
    """One terrain task: successes / falls / time-to-goal (no highest-step)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.titlesize": 13,
            "axes.labelsize": 12,
            "figure.dpi": 160,
            "savefig.dpi": 220,
        }
    )

    vision_labels = {
        "loka_vision": "gpt-6-luna",
        "loka_vision_gpt62_sol": "gpt-6.2-sol",
    }
    models = list(VISION_MODELS)
    x = np.arange(len(models), dtype=float)
    panels = (
        ("successes", "Count / 10", "Successes", "{:.0f}", False, 11.5),
        ("falls", "Count / 10", "Falls", "{:.0f}", False, 11.5),
        ("time_to_goal_s", "Seconds", "Time to goal", "{:.1f}", True, None),
    )

    fig, axes = plt.subplots(1, 3, figsize=(10.0, 4.0))
    fig.subplots_adjust(left=0.08, right=0.99, top=0.84, bottom=0.16, wspace=0.36)
    fig.suptitle(TERRAIN_TITLES[task], fontsize=15, fontweight="bold", y=0.99)

    for ax, (metric, ylabel, title, fmt, use_err, ymax) in zip(axes, panels):
        heights = []
        errors = []
        for name in models:
            mean, sem = vision_metric(rows, name, task, metric)
            heights.append(np.nan if mean is None else mean)
            errors.append(0.0 if mean is None else sem)
        bars = ax.bar(
            x,
            [0.0 if math.isnan(h) else h for h in heights],
            width=0.70,
            color=[MODEL_COLORS[name] for name in models],
            edgecolor="white",
            linewidth=0.7,
            yerr=errors if use_err else None,
            capsize=3.0 if use_err else 0.0,
            error_kw={"elinewidth": 1.0, "ecolor": "#333333"},
        )
        finite = [
            h + (e if use_err else 0.0) for h, e in zip(heights, errors) if not math.isnan(h)
        ]
        top = ymax if ymax is not None else (max(finite) * 1.28 if finite else 1.0)
        pad = max(0.18, 0.028 * top)
        for bar, height, sem in zip(bars, heights, errors):
            xc = bar.get_x() + bar.get_width() / 2.0
            if math.isnan(height):
                ax.text(xc, pad, "n/a", ha="center", va="bottom", fontsize=11, color="#666666")
                continue
            ax.text(
                xc,
                height + (sem if use_err else 0.0) + pad,
                fmt.format(height),
                ha="center",
                va="bottom",
                fontsize=11,
                color="#222222",
                clip_on=False,
            )
        ax.set_xticks(x, [vision_labels[name] for name in models], fontsize=10.5)
        ax.set_xlim(-0.55, len(models) - 0.45)
        ax.tick_params(axis="y", labelsize=10)
        ax.set_ylabel(ylabel, fontsize=11, fontweight="semibold")
        ax.set_title(title, fontsize=12, fontweight="bold", pad=8)
        ax.grid(True, axis="y", alpha=0.28, linewidth=0.8)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        ax.set_ylim(0.0, top)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    return out_path


def plot_terrain_metrics(rows: list[dict[str, str]], out_dir: Path) -> list[Path]:
    written: list[Path] = []
    for task in TERRAIN_TASKS:
        written.append(
            plot_terrain_task_metrics(rows, task, out_dir / TERRAIN_FILENAMES[task])
        )
    return written


def plot_nav_comparison(rows: list[dict[str, str]], out_path: Path) -> Path:
    """Side-by-side metrics for photoreal object-goal and route navigation."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.titlesize": 13,
            "axes.labelsize": 12,
            "figure.dpi": 160,
            "savefig.dpi": 220,
        }
    )

    fig, gs = _new_figure_body((15.5, 8.4), body_rows=2, body_cols=3)
    axes = [
        fig.add_subplot(gs[0, 0]),
        fig.add_subplot(gs[0, 1]),
        fig.add_subplot(gs[0, 2]),
        fig.add_subplot(gs[1, 0]),
        fig.add_subplot(gs[1, 1]),
        fig.add_subplot(gs[1, 2]),
    ]
    cats = list(NAV_TASKS)
    cat_labels = [NAV_LABELS[c] for c in cats]

    def nav_fn(metric: str):
        def _fn(baseline: str, task: str):
            if metric == "route_followed" and task != "nav_route":
                return None, 0.0
            if metric == "prop_collisions":
                group = [
                    row
                    for row in rows
                    if row.get("task") == task and row.get("baseline") == baseline
                ]
                values = [
                    value
                    for row in group
                    for value in [_f(row.get("prop_collisions"))]
                    if value is not None
                ]
                return _mean_sem(values)
            return _nav_metric(rows, baseline, task, metric)

        return _fn

    panels = (
        (axes[0], "successes", "Count / 10", "Successes", True, "{:.0f}", False, 11.5),
        (axes[1], "falls", "Count / 10", "Falls", True, "{:.0f}", False, 11.5),
        (axes[2], "time_to_goal_s", "Seconds (successes only)", "Time to goal (sim)", True, "{:.0f}", True, None),
        (axes[3], "path_efficiency", "Efficiency (successes only)", "Path efficiency", True, "{:.2f}", True, 1.15),
        (axes[4], "prop_collisions", "Mean per trial", "Prop collisions", True, "{:.1f}", True, None),
        (axes[5], "route_followed", "Count / 10", "Route followed", True, "{:.0f}", False, 11.5),
    )
    for ax, metric, ylabel, title, annotate, fmt, err, ymax in panels:
        _grouped_bars(
            ax,
            cats,
            cat_labels,
            list(VISION_MODELS),
            NAV_MODEL_LABELS,
            MODEL_COLORS,
            nav_fn(metric),
            annotate=annotate,
            fmt=fmt,
            err=err,
            max_width=0.28,
        )
        _style_axes(ax, ylabel, title, ymax=ymax)
        if metric == "route_followed":
            ax.text(
                0.02,
                0.98,
                "route task only",
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=9,
                color="#555555",
            )

    handles, labels = axes[0].get_legend_handles_labels()
    return _finish_figure(
        fig,
        "Photoreal navigation",
        handles,
        labels,
        ncol=2,
        out_path=out_path,
    )


#: Floor footprint of each prop kind (centre offset, half-sizes) [m].
_PROP_FOOTPRINTS = {
    "box": ((0.0, 0.0), (0.2, 0.1)),
    "chair": ((-0.01, 0.0), (0.24, 0.21)),
    "table": ((0.0, 0.0), (0.5, 0.5)),
    "shelf": ((0.025, 0.0), (0.325, 0.45)),
    "cube": ((0.0, 0.0), (0.1, 0.1)),
}


def _draw_prop(ax, plt, kind: str, x: float, y: float, yaw: float) -> None:
    offset, half = _PROP_FOOTPRINTS.get(kind, ((0.0, 0.0), (0.2, 0.2)))
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, -s], [s, c]])
    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=float) * np.asarray(half)
    world = (corners + np.asarray(offset)) @ rot.T + np.array([x, y])
    ax.add_patch(plt.Polygon(world, closed=True, facecolor="0.85", edgecolor="0.45", zorder=1))
    ax.annotate(kind, (x, y), ha="center", va="center", fontsize=8, color="0.3", zorder=2)


def _load_pelvis(episode_dir: Path) -> np.ndarray | None:
    path = episode_dir / "timeseries.npz"
    if not path.is_file():
        return None
    with np.load(path) as blob:
        if "pelvis_xyz" not in blob.files:
            return None
        return np.asarray(blob["pelvis_xyz"], dtype=float)


def plot_nav_paths(master_run: Path, out_dir: Path) -> list[Path]:
    """Pelvis XY path overlays for photoreal nav tasks from the master pack."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    written: list[Path] = []
    out_dir.mkdir(parents=True, exist_ok=True)
    for task in NAV_TASKS:
        episodes = sorted(master_run.glob(f"{task}__nominal__*__trial_*"))
        if not episodes:
            continue
        sample = json.loads((episodes[0] / "done.json").read_text(encoding="utf-8"))
        goal = np.asarray(sample["goal_xy"], dtype=float)
        radius = float(sample.get("goal_radius") or 0.75)
        props = sample.get("props") or []
        route = sample.get("route") or []

        fig, ax = plt.subplots(figsize=(7.2, 6.4))
        for baseline in VISION_MODELS:
            color = MODEL_COLORS[baseline]
            label = NAV_MODEL_LABELS[baseline]
            first = True
            for ep in sorted(master_run.glob(f"{task}__nominal__{baseline}__trial_*")):
                pelvis = _load_pelvis(ep)
                if pelvis is None or pelvis.size == 0:
                    continue
                ax.plot(
                    pelvis[:, 0],
                    pelvis[:, 1],
                    color=color,
                    alpha=0.45,
                    linewidth=1.15,
                    label=label if first else None,
                )
                first = False
        for prop in props:
            kind, px, py, yaw = prop[0], float(prop[1]), float(prop[2]), float(prop[3])
            _draw_prop(ax, plt, str(kind), px, py, yaw)
        for waypoint in route:
            xy = waypoint.get("xy") if isinstance(waypoint, dict) else None
            if not xy:
                continue
            ax.scatter([float(xy[0])], [float(xy[1])], c="#333333", s=28, marker="x", zorder=4)
        ax.add_patch(plt.Circle(goal, radius, fill=False, linestyle="--", color="black", linewidth=1.2))
        ax.scatter([goal[0]], [goal[1]], c="black", s=28, zorder=5)
        ax.scatter([0.0], [0.0], c="0.45", s=28, zorder=5)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel("x [m]", fontsize=12)
        ax.set_ylabel("y [m]", fontsize=12)
        ax.set_title(NAV_LABELS[task], fontsize=14, fontweight="bold")
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=False, fontsize=11, loc="best")
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        fig.tight_layout()
        path = out_dir / f"master_{task}_paths.png"
        fig.savefig(path, dpi=220)
        plt.close(fig)
        written.append(path)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--master-run", type=Path, default=DEFAULT_MASTER_RUN)
    args = parser.parse_args()

    rows = load_rows(args.summary)
    out_dir = args.out_dir
    ablation_path = out_dir / "master_ablations_overview.png"
    flat_path = out_dir / "master_models_flat_overview.png"
    vision_path = out_dir / "master_models_vision_overview.png"
    nav_path = out_dir / "master_nav_comparison.png"
    plot_ablations(rows, ablation_path)
    plot_models_flat(rows, flat_path)
    plot_models_vision(rows, vision_path)
    terrain_paths = plot_terrain_metrics(rows, out_dir)
    plot_nav_comparison(rows, nav_path)
    path_traces = plot_nav_paths(args.master_run, out_dir)
    print(f"wrote {ablation_path}")
    print(f"wrote {flat_path}")
    print(f"wrote {vision_path}")
    for path in terrain_paths:
        print(f"wrote {path}")
    print(f"wrote {nav_path}")
    for path in path_traces:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()

