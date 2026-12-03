#!/usr/bin/env python3
"""Generate vector / composite figures for the IROS paper."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "paper" / "figures"
MASTER = ROOT / "results" / "g1_master" / "pace_20261202_master"
PY = "/home/vineet/miniconda3/envs/mjpc/bin/python"

mpl.rcParams.update(
    {
        "font.size": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.6,
    }
)


def _box(ax, xy, wh, text, fc, ec="#333333", fontsize=8):
    x, y = xy
    w, h = wh
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        linewidth=0.8,
        facecolor=fc,
        edgecolor=ec,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        wrap=True,
    )


def _arrow(ax, p0, p1, color="#444444", *, head: bool = True):
    ax.add_patch(
        FancyArrowPatch(
            p0,
            p1,
            arrowstyle="-|>" if head else "-",
            mutation_scale=8,
            linewidth=0.9,
            color=color,
            shrinkA=1,
            shrinkB=1,
        )
    )


def make_architecture() -> Path:
    """Embed the authored high-res architecture.png into architecture.pdf losslessly."""
    png = FIG / "architecture.png"
    if not png.is_file():
        raise FileNotFoundError(f"Missing authored diagram: {png}")
    out = FIG / "architecture.pdf"
    tex = FIG / "_architecture_embed.tex"
    tex.write_text(
        "\\documentclass{standalone}\n"
        "\\usepackage{graphicx}\n"
        "\\begin{document}\n"
        f"\\includegraphics{{{png.name}}}\n"
        "\\end{document}\n"
    )
    proc = subprocess.run(
        ["pdflatex", "-interaction=nonstopmode", "-jobname=architecture", tex.name],
        cwd=FIG,
        capture_output=True,
        text=True,
        check=False,
    )
    for aux in FIG.glob("_architecture_embed.*"):
        if aux.suffix != ".tex":
            aux.unlink(missing_ok=True)
    for aux in (FIG / "architecture.aux", FIG / "architecture.log"):
        aux.unlink(missing_ok=True)
    tex.unlink(missing_ok=True)
    if proc.returncode != 0 or not out.is_file():
        raise RuntimeError(proc.stderr[-1500:] or proc.stdout[-1500:] or "architecture embed failed")
    return out


def _episode_mp4(unit: Path) -> Path | None:
    cands = sorted(unit.glob("episode_*.mp4"), key=lambda p: p.stat().st_size, reverse=True)
    return cands[0] if cands else None


def _render_hz(unit: Path, default: float = 30.0) -> float:
    """Master-pack overview mp4s pack render.npz samples (~30 Hz) at 12 fps."""
    rpath = unit / "render.npz"
    if not rpath.is_file():
        return default
    times = np.asarray(np.load(rpath)["times"], dtype=float)
    if len(times) < 2:
        return default
    return float(1.0 / np.median(np.diff(times)))


def _extract_still(mp4: Path, sim_t: float, dest: Path, render_hz: float = 30.0) -> Path:
    """Seek by render-frame index so sim time matches (not wall-clock -ss)."""
    frame_n = int(round(sim_t * render_hz))
    subprocess.check_call(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(mp4),
            "-vf",
            f"select=eq(n\\,{frame_n})",
            "-vsync",
            "vfr",
            "-frames:v",
            "1",
            str(dest),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return dest


def _center_crop(
    img: np.ndarray,
    side_frac: float = 0.24,
    *,
    left_frac: float | None = None,
    right_frac: float | None = None,
    top_frac: float = 0.0,
    bottom_frac: float = 0.0,
) -> np.ndarray:
    """Crop empty margins so the G1 / obstacle fills the panel."""
    h, w = img.shape[:2]
    lo = int(round((left_frac if left_frac is not None else side_frac) * w))
    hi = int(round((1.0 - (right_frac if right_frac is not None else side_frac)) * w))
    top = int(round(top_frac * h))
    bot = int(round((1.0 - bottom_frac) * h))
    return img[top:bot, lo:hi]


def _subject_bbox(img: np.ndarray) -> tuple[int, int, int, int] | None:
    """Axis-aligned bbox of beige obstacle + white/black G1 (overview cameras)."""
    rgb = img[..., :3].astype(np.float32)
    if rgb.max() <= 1.5:
        rgb = rgb * 255.0
    h, w = rgb.shape[:2]
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    # Obstacle (include lighter top faces: r≈214,g≈200,b≈179).
    beige = (r > 125) & (g > 105) & (b < 190) & (r > b + 10) & (g > b + 5)
    white = (r > 190) & (g > 190) & (b > 190) & (np.abs(r - g) < 20) & (np.abs(g - b) < 20)
    # Black head / joint housings above the torso (missed by white mask alone).
    dark = (r < 55) & (g < 55) & (b < 55)
    yy = np.arange(h)[:, None]
    white &= yy < int(0.78 * h)
    dark &= (yy > int(0.02 * h)) & (yy < int(0.55 * h))
    ys, xs = np.where(beige | white | dark)
    if len(xs) < 50:
        return None
    x_lo, x_hi = int(xs.min()), int(xs.max())
    y_lo, y_hi = int(ys.min()), int(ys.max())
    # Restrict dark pixels to near the white torso so floor shadows don't expand.
    wys, wxs = np.where(white)
    if len(wxs) >= 30:
        wx0, wx1 = int(wxs.min()) - 20, int(wxs.max()) + 20
        wy0 = int(wys.min())
        dys, dxs = np.where(dark)
        near = (
            (dxs >= wx0)
            & (dxs <= wx1)
            & (dys <= wy0 + 10)
            & (dys >= max(0, wy0 - int(0.22 * h)))
        )
        if near.any():
            y_lo = min(y_lo, int(dys[near].min()))
            x_lo = min(x_lo, int(dxs[near].min()))
            x_hi = max(x_hi, int(dxs[near].max()))
    bys, _ = np.where(beige)
    if len(bys) >= 30:
        y_hi = min(h - 1, max(y_hi, int(bys.max() + 0.03 * h)))
    return x_lo, x_hi, y_lo, y_hi


def _pad_sky_top(img: np.ndarray, pad_px: int) -> np.ndarray:
    """Extend the frame upward with sky pixels so square crops can keep headroom."""
    if pad_px <= 0:
        return img
    sky = np.median(img[: max(2, img.shape[0] // 40)], axis=0)
    strip = np.repeat(sky[None, ...], pad_px, axis=0)
    return np.concatenate([strip, img], axis=0)


def _square_subject_crop(
    img: np.ndarray,
    *,
    headroom: float = 0.18,
    footroom: float = 0.10,
    side_pad: float = 0.08,
    right_bias: float = 0.06,
    sky_pad: int = 80,
) -> np.ndarray:
    """1:1 crop with guaranteed headroom above the G1 head."""
    # Overview cameras often put the head near the top of the raw frame; pad
    # sky so a square crop can keep comfortable margin above the black head.
    img = _pad_sky_top(img, sky_pad)
    h, w = img.shape[:2]
    box = _subject_bbox(img)
    if box is None:
        side = min(h, w)
        x0 = max(0, (w - side) // 2 + int(0.06 * w))
        y0 = max(0, (h - side) // 2 - int(0.04 * h))
        return img[y0 : y0 + side, x0 : x0 + side]

    x_lo, x_hi, y_lo, y_hi = box
    bw = max(1, x_hi - x_lo)
    bh = max(1, y_hi - y_lo)
    # Side pads: a bit more on the left recenters robot+volume in the square.
    pad_x_left = int(0.10 * bw + max(0.0, -right_bias) * bw)
    pad_x_right = int(side_pad * bw + max(0.0, right_bias) * bw)
    pad_y_top = max(int(headroom * bh), int(0.10 * h), 48)
    pad_y_bot = max(int(footroom * bh), 16)
    sub_x0, sub_x1 = x_lo - pad_x_left, x_hi + pad_x_right
    sub_y0, sub_y1 = y_lo - pad_y_top, y_hi + pad_y_bot
    side = max(sub_x1 - sub_x0, sub_y1 - sub_y0, 64)
    side = min(side, h, w)
    cx = 0.5 * (sub_x0 + sub_x1)
    y0 = int(round(sub_y0))
    x0 = int(round(cx - 0.5 * side))
    x0 = int(np.clip(x0, 0, w - side))
    y0 = int(np.clip(y0, 0, h - side))
    if y_lo - y0 < pad_y_top and y0 > 0:
        y0 = int(np.clip(y_lo - pad_y_top, 0, h - side))
    return img[y0 : y0 + side, x0 : x0 + side]


def _subject_crop(img: np.ndarray, pad: float = 0.05) -> np.ndarray:
    """Backward-compatible wrapper: square subject crop for overview panels."""
    del pad
    return _square_subject_crop(img)


def _render_stills(unit: Path, times: list[float], out_dir: Path) -> list[Path]:
    """Extract stills from an existing episode mp4 at correct sim-time indices."""
    out_dir.mkdir(parents=True, exist_ok=True)
    mp4 = _episode_mp4(unit)
    if mp4 is None:
        raise FileNotFoundError(f"No episode_*.mp4 under {unit}")
    hz = _render_hz(unit)
    stills = []
    for t in times:
        dest = out_dir / f"t_{t:.1f}.png"
        _extract_still(mp4, t, dest, render_hz=hz)
        stills.append(dest)
    return stills


def make_shoulder_rollout() -> Path:
    unit = MASTER / "goto_goal__shoulder_mass__loka__trial_00"
    npz = np.load(unit / "timeseries.npz", allow_pickle=True)
    t = np.asarray(npz["t"], dtype=float)
    bias = np.asarray(npz["bias_nm"], dtype=float)
    rpy = np.asarray(npz["rpy"], dtype=float)
    # timeseries rpy[:,0] is pelvis roll [rad] (matches brief "attitude roll=y").
    roll_deg = np.rad2deg(rpy[:, 0])

    # Belief step from logged accepted values
    mass_nom, mass_hat = 9.598, 16.7965
    comy_nom, comy_hat = 0.0002615, 0.065261533
    delta_cy_star = comy_hat - comy_nom  # 0.065 m = 6.5 cm
    t_mass, t_com = 11.61, 14.02
    mass = np.where(t < t_mass, mass_nom, mass_hat)
    comy = np.where(t < t_com, comy_nom, comy_hat)

    # (a) pre-payload walk, (b) lean after +7 kg, (c) quiet-stand search, (d) walk recovery
    times = [2.0, 5.5, 11.0, 22.0]
    with tempfile.TemporaryDirectory(dir=FIG) as tmp:
        stills = _render_stills(unit, times, Path(tmp))
        # Symmetric side margins so the figure content centers on the page.
        # Extra gap between rows leaves room for the belief legend above the axes.
        side = 0.08
        left_m, right_m = side, 1.0 - side
        fig = plt.figure(figsize=(7.2, 5.35))
        gs_top = fig.add_gridspec(
            1, 4, left=left_m, right=right_m, top=0.98, bottom=0.56, wspace=0.06
        )
        gs_bot = fig.add_gridspec(
            1,
            3,
            left=left_m,
            right=right_m,
            top=0.38,
            bottom=0.07,
            width_ratios=[1.15, 1.0, 1.0],
            wspace=0.42,
        )
        labels = [
            r"(a) $t{=}2.0$s nominal",
            r"(b) $t{=}5.5$s lean",
            r"(c) $t{=}11$s search stance",
            r"(d) $t{=}22$s recovery",
        ]
        top_axes = []
        for i, (still, lab) in enumerate(zip(stills, labels)):
            ax = fig.add_subplot(gs_top[0, i])
            img = _center_crop(
                plt.imread(still), side_frac=0.30, left_frac=0.33, right_frac=0.27
            )
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlabel(lab, fontsize=7)
            for spine in ax.spines.values():
                spine.set_linewidth(0.5)
            top_axes.append(ax)

        axb = fig.add_subplot(gs_bot[0, 0])
        axb.plot(t, bias, color="#1f4e79", lw=1.0)
        axb.axhline(6.0, color="#c0392b", ls="--", lw=0.8)
        axb.axvline(5.0, color="#888", ls=":", lw=0.7)
        axb.text(18.0, 10.0, r"$\beta_{th}=6$", color="#c0392b", fontsize=6.5, ha="left", va="bottom")
        axb.set_ylabel(r"Effort bias" "\n" r"$\beta$ [Nm]", fontsize=7)
        axb.set_xlabel("Time [s]")
        axb.set_xlim(0, 33)
        axb.grid(True, alpha=0.25, lw=0.4)

        axr = fig.add_subplot(gs_bot[0, 1])
        axr.plot(t, roll_deg, color="#2e7d32", lw=1.0)
        axr.axvline(5.0, color="#888", ls=":", lw=0.7)
        axr.axvline(19.0, color="#888", ls=":", lw=0.7)
        axr.set_ylabel(r"Pelvis roll" "\n" r"$\phi$ [deg]", fontsize=7)
        axr.set_xlabel("Time [s]")
        axr.set_xlim(0, 33)
        axr.grid(True, alpha=0.25, lw=0.4)

        axm = fig.add_subplot(gs_bot[0, 2])
        axm.plot(
            t,
            mass / mass_nom,
            color="#6a1b9a",
            lw=1.0,
            label=r"Torso mass ($\hat{m}/m_0$)",
        )
        axm.plot(
            t,
            (comy - comy_nom) / delta_cy_star,
            color="#ef6c00",
            lw=1.0,
            label=r"Lateral CoM ($\Delta\hat{c}_y/\Delta c_y^*$)",
        )
        axm.set_ylabel("Belief\n(normalized)", fontsize=7)
        axm.set_xlabel("Time [s]")
        axm.set_xlim(0, 33)
        axm.set_ylim(-0.05, 1.95)
        axm.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=1,
            frameon=False,
            fontsize=5.2,
        )
        axm.grid(True, alpha=0.25, lw=0.4)

        # 1) Align frame strip to the bottom block, then 2) shift the whole
        # figure content so both rows sit on the page centerline.
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        inv = fig.transFigure.inverted()
        bot_axes = [axb, axr, axm]
        bot_boxes = [ax.get_tightbbox(renderer).transformed(inv) for ax in bot_axes]
        bx0 = min(float(b.x0) for b in bot_boxes)
        bx1 = max(float(b.x1) for b in bot_boxes)
        positions = [ax.get_position() for ax in top_axes]
        tx0 = positions[0].x0
        tx1 = positions[-1].x0 + positions[-1].width
        align = 0.5 * ((bx0 + bx1) - (tx0 + tx1))
        for ax, pos in zip(top_axes, positions):
            ax.set_position([pos.x0 + align, pos.y0, pos.width, pos.height])

        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        all_axes = top_axes + bot_axes
        boxes = [ax.get_tightbbox(renderer).transformed(inv) for ax in all_axes]
        x0 = min(float(b.x0) for b in boxes)
        x1 = max(float(b.x1) for b in boxes)
        center_shift = 0.5 - 0.5 * (x0 + x1)
        for ax in all_axes:
            pos = ax.get_position()
            ax.set_position([pos.x0 + center_shift, pos.y0, pos.width, pos.height])

        out = FIG / "shoulder_mass_rollout.pdf"
        fig.savefig(out, bbox_inches="tight", pad_inches=0.04)
        plt.close(fig)
    return out


def _reconstruct_probes(kind: str, start: float, star: float, origin: float | None = None):
    """Run repository UnboundedSearch under a monotone residual calibrated to star."""
    from loka.agent.belief_search import UnboundedSearch

    if kind in ("mass", "gear"):
        search = UnboundedSearch(
            start=start,
            origin=start,
            mode="mul",
            expand=2.0,
            error_tol=0.05 if kind == "gear" else 0.4,
            value_tol=max(0.02, 0.05 * abs(start)) if kind == "gear" else max(0.05, 0.01 * abs(start)),
            unchanged_tol=0.02 if kind == "gear" else 0.2,
            lo=0.0 if kind == "gear" else 0.05,
            hi=max(5.0, 4 * abs(start)) if kind == "gear" else 80.0,
            max_probes=14,
        )

        def residual(theta: float) -> float:
            # Positive => increase parameter (matches mass / -gear_error convention)
            if kind == "mass":
                return float(star - theta)
            return float(star - theta)  # gear: want theta → 0.75 from 1.0
    else:
        # Calibrated in meters (paper figure); runtime residual is waist-roll Nm.
        origin = start if origin is None else origin
        search = UnboundedSearch(
            start=start,
            origin=origin,
            mode="add",
            expand=2.0,
            initial_step=0.04,
            error_tol=0.01,
            value_tol=0.005,
            unchanged_tol=0.005,
            lo=origin - 0.4,
            hi=origin + 0.4,
            max_probes=14,
        )

        def residual(theta: float) -> float:
            return float(star - theta)

    vals = []
    theta = start
    for _ in range(20):
        # Write current probe value then observe
        search.value = theta
        err = residual(theta)
        decision = search.observe(err, abs(err))
        vals.append(theta)
        if decision.done:
            break
        theta = decision.value
    return np.asarray(vals, dtype=float)


def _measure_control_times(n_ticks: int = 500) -> tuple[np.ndarray, np.ndarray]:
    """Instrument standing ticks: pure WBC (non-MPC) vs MPC-refresh ticks."""
    import time

    import mujoco
    from loka.control.locomotion import LocomotionController

    ctrl = LocomotionController()
    plant = mujoco.MjModel.from_xml_path(str(ROOT / "models/g1/scene.xml"))
    pdata = mujoco.MjData(plant)
    # Drop into quiet stand
    for _ in range(100):
        tau = ctrl.compute_torque(pdata.qpos, pdata.qvel)
        pdata.ctrl[: len(tau)] = tau
        mujoco.mj_step(plant, pdata)

    wbc_ms: list[float] = []
    mpc_ms: list[float] = []
    decim = int(getattr(ctrl.config, "mpc_decimation", 10))
    for i in range(n_ticks):
        t0 = time.perf_counter()
        tau = ctrl.compute_torque(pdata.qpos, pdata.qvel)
        dt_ms = (time.perf_counter() - t0) * 1e3
        if i % decim == 0:
            mpc_ms.append(dt_ms)  # tick that also refreshes MPC
        else:
            wbc_ms.append(dt_ms)  # pure WBC-only tick
        pdata.ctrl[: len(tau)] = tau
        mujoco.mj_step(plant, pdata)
    return np.asarray(wbc_ms), np.asarray(mpc_ms)


def make_search_and_timing() -> Path:
    # Logged accepted beliefs (shoulder / torso / weak-knee trials)
    mass_probes = _reconstruct_probes("mass", 9.598, 16.7965)
    torso_probes = _reconstruct_probes("mass", 9.598, 19.196)
    gear_probes = _reconstruct_probes("gear", 1.0, 0.75)
    com_probes = _reconstruct_probes("com", 0.0002615, 0.065261533, origin=0.0002615)

    fig, axes = plt.subplots(1, 2, figsize=(3.65, 2.95))

    ax = axes[0]
    series = [
        (torso_probes, 19.196, r"torso $+10$kg", "#1f4e79", "-", "o", -0.03),
        (mass_probes, 16.7965, r"shoulder $\hat m$", "#6a1b9a", "--", "s", 0.03),
        (com_probes, 0.065261533, r"lateral CoM $y$", "#ef6c00", "-.", "^", -0.015),
        (gear_probes, 0.75, r"knee gear $0.75\times$", "#2e7d32", ":", "D", 0.015),
    ]
    ax.axhline(1.0, color="#555", ls="--", lw=0.9, label="Ground truth", zorder=1)
    for probes, star, label, color, ls, marker, xoff in series:
        y = probes / float(star)
        x = np.arange(len(y), dtype=float) + xoff
        ax.plot(
            x,
            y,
            linestyle=ls,
            marker=marker,
            ms=4.5,
            lw=1.15,
            color=color,
            markerfacecolor=color,
            markeredgecolor="white",
            markeredgewidth=0.6,
            label=label,
            zorder=2,
        )
    ax.set_xlabel("Probe index $k$")
    ax.set_ylabel(r"$\hat\theta_k / \theta^\star$")
    ax.set_ylim(0.0, 2.15)
    ax.set_title("Belief-search probes", fontsize=8, pad=10)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.30),
        ncol=2,
        frameon=False,
        fontsize=5.0,
    )
    ax.grid(True, alpha=0.25, lw=0.4)

    # Prefer a checked-in timing draw so the histogram and caption stay matched
    # across regenerations (live solves vary with host load).
    timing_cache = FIG / "_search_timing_cache.npz"
    if timing_cache.is_file():
        cached = np.load(timing_cache)
        wbc_ms = np.asarray(cached["wbc_ms"], dtype=float)
        mpc_ms = np.asarray(cached["mpc_ms"], dtype=float)
    else:
        wbc_ms, mpc_ms = _measure_control_times(n_ticks=500)
        np.savez(timing_cache, wbc_ms=wbc_ms, mpc_ms=mpc_ms)
    wbc_med = float(np.median(wbc_ms))
    wbc_p99 = float(np.percentile(wbc_ms, 99))
    mpc_med = float(np.median(mpc_ms))
    mpc_p99 = float(np.percentile(mpc_ms, 99))
    ax = axes[1]
    xmax = max(float(np.max(wbc_ms)), float(np.max(mpc_ms)), 2.0) * 1.08
    bins = np.linspace(0.0, xmax, 28)
    wbc_counts, edges = np.histogram(wbc_ms, bins=bins)
    mpc_counts, _ = np.histogram(mpc_ms, bins=bins)
    wbc_share = 100.0 * wbc_counts / max(1, len(wbc_ms))
    mpc_share = 100.0 * mpc_counts / max(1, len(mpc_ms))
    ax.stairs(
        wbc_share,
        edges,
        fill=True,
        color="#2e7d32",
        alpha=0.45,
        label="WBC (500 Hz)",
        linewidth=0.8,
    )
    ax.stairs(
        mpc_share,
        edges,
        fill=True,
        color="#4682b4",
        alpha=0.45,
        label="MPC (50 Hz)",
        linewidth=0.8,
    )
    ax.axvline(2.0, color="#c0392b", ls="--", lw=0.95, label="2 ms budget")
    ax.set_xlabel("Solve time [ms]")
    ax.set_ylabel("Share of ticks [%]")
    ax.set_xlim(0.0, xmax)
    ymax = max(60.0, float(wbc_share.max()), float(mpc_share.max())) * 1.05
    ax.set_ylim(0.0, ymax)
    ax.set_yticks([0, 20, 40, 60])
    ax.set_title("Fast-loop timing", fontsize=8, pad=10)
    ax.grid(True, alpha=0.25, lw=0.4)
    # ncol=3 keeps "2 ms budget" on one legend row; tight bbox + pad avoids crop-box clip.
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.30),
        ncol=3,
        frameon=False,
        fontsize=5.0,
        columnspacing=0.8,
        handlelength=1.5,
        borderaxespad=0.0,
    )
    print(
        f"timing audit: WBC n={len(wbc_ms)} med={wbc_med:.3f} "
        f"p95={np.percentile(wbc_ms,95):.3f} p99={wbc_p99:.3f} | "
        f"MPC n={len(mpc_ms)} med={mpc_med:.3f} "
        f"p95={np.percentile(mpc_ms,95):.3f} p99={mpc_p99:.3f}"
    )
    fig.subplots_adjust(bottom=0.32, wspace=0.35, top=0.90, left=0.12, right=0.98)
    out = FIG / "search_and_timing.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return out


def _project_world_to_uv(
    pts_xyz: np.ndarray,
    cam_xyz: np.ndarray,
    yaw: float,
    pitch_down: float,
    *,
    width: int = 512,
    height: int = 512,
    fovy_deg: float = 70.0,
) -> np.ndarray:
    """Project world points to ego image pixels (u right, v down).

    Heading frame is (X ahead, Y left, Z up). Optical axis is pitched down by
    ``pitch_down``; OpenCV-style camera axes are (right, down, forward).
    """
    fy = (height / 2.0) / np.tan(np.deg2rad(fovy_deg) / 2.0)
    fx = fy
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    p = float(pitch_down)
    c, s = np.cos(yaw), np.sin(yaw)
    d = pts_xyz - cam_xyz[None, :]
    X = c * d[:, 0] + s * d[:, 1]
    Y = -s * d[:, 0] + c * d[:, 1]
    Z = d[:, 2]
    cp, sp = np.cos(p), np.sin(p)
    cam_x = -Y  # right
    cam_y = -X * sp - Z * cp  # down
    cam_z = X * cp - Z * sp  # forward (optical)
    u = cx + fx * (cam_x / cam_z)
    v = cy + fy * (cam_y / cam_z)
    return np.stack([u, v], axis=1)


def make_vision_rollout() -> Path:
    stairs_unit = MASTER / "stairs_regular__nominal__loka_vision_gpt62_sol__trial_00"
    curb_unit = MASTER / "curb__nominal__loka_vision_gpt62_sol__trial_00"
    stairs_mp4 = stairs_unit / "advisor_stairs_success.mp4"
    curb_mp4 = curb_unit / "advisor_curb_success.mp4"
    if not stairs_mp4.is_file():
        stairs_mp4 = ROOT / "results" / "advisor_deck" / "stairs_success.mp4"
    if not curb_mp4.is_file():
        curb_mp4 = ROOT / "results" / "advisor_deck" / "curb_success.mp4"
    curb_ego = curb_unit / "frames" / "turn_001.png"

    with tempfile.TemporaryDirectory(dir=FIG) as tmp:
        tmp = Path(tmp)
        p1 = tmp / "stairs.png"
        p2 = tmp / "curb.png"
        # Mid-ascent / on-platform overview frames
        subprocess.check_call(
            ["ffmpeg", "-y", "-ss", "12", "-i", str(stairs_mp4), "-frames:v", "1", str(p1)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        subprocess.check_call(
            ["ffmpeg", "-y", "-ss", "12.5", "-i", str(curb_mp4), "-frames:v", "1", str(p2)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        # Equal square axes: identical pixel size so top/bottom edges align.
        panel_px = 512
        fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.85))
        titles = ["Stairs mid-ascent", "Curb $0.10$m cleared", "Ego + declared volume"]
        cropped: list[np.ndarray] = []
        for panel, subject in zip([p1, p2, curb_ego], [True, True, False]):
            img = plt.imread(panel)
            if subject:
                img = _square_subject_crop(
                    img,
                    headroom=0.32,
                    footroom=0.08,
                    side_pad=0.08,
                    right_bias=0.0,  # balance L/R margins around stairs/curb volumes
                    sky_pad=120,
                )
            else:
                h, w = img.shape[:2]
                side = min(h, w)
                img = img[:side, :side]
            # Resample every panel to the same square resolution.
            try:
                from PIL import Image

                pil = Image.fromarray(
                    (np.clip(img, 0, 1) * 255).astype(np.uint8)
                    if img.dtype != np.uint8 and img.max() <= 1.5
                    else img.astype(np.uint8)
                )
                img = np.asarray(pil.resize((panel_px, panel_px), Image.Resampling.LANCZOS))
            except Exception:
                yy = (np.linspace(0, img.shape[0] - 1, panel_px)).astype(int)
                xx = (np.linspace(0, img.shape[1] - 1, panel_px)).astype(int)
                img = img[yy][:, xx]
            cropped.append(img)

        for ax, img, title in zip(axes, cropped, titles):
            ax.imshow(img, extent=(0, panel_px - 1, panel_px - 1, 0), origin="upper")
            ax.set_xlim(0, panel_px - 1)
            ax.set_ylim(panel_px - 1, 0)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(title, fontsize=8, pad=4)
            ax.set_box_aspect(1)
            for spine in ax.spines.values():
                spine.set_linewidth(0.5)

        # Panel 3: full 3D wireframe of gpt-6.2-sol declared curb volume.
        # YAML: center=[1.75,0], size=[1.50,1.50] FULL extents, top=0.10
        # → x∈[1.00,2.50], y∈[-0.75,0.75], z∈[0,0.10] (NOT MuJoCo half-extents).
        ax = axes[2]
        cam_xyz = np.array([0.071, 0.002, 1.253], dtype=float)
        yaw = -0.003
        pitch = np.deg2rad(30.1)
        cx, cy = 1.75, 0.0
        sx, sy = 1.50, 1.50  # full depth × width
        top_z = 0.10
        hx, hy = 0.5 * sx, 0.5 * sy
        corners = np.array(
            [
                [cx - hx, cy - hy, 0.0],
                [cx + hx, cy - hy, 0.0],
                [cx + hx, cy + hy, 0.0],
                [cx - hx, cy + hy, 0.0],
                [cx - hx, cy - hy, top_z],
                [cx + hx, cy - hy, top_z],
                [cx + hx, cy + hy, top_z],
                [cx - hx, cy + hy, top_z],
            ],
            dtype=float,
        )
        uv = _project_world_to_uv(corners, cam_xyz, yaw, pitch)
        edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),  # bottom
            (4, 5), (5, 6), (6, 7), (7, 4),  # top
            (0, 4), (1, 5), (2, 6), (3, 7),  # verticals
        ]
        # Front riser (x=cx-hx) solid; far top edge emphasized; other occluded edges dashed.
        front = {(0, 3), (3, 7), (7, 4), (4, 0), (0, 4), (3, 7)}
        far_top = {(5, 6), (6, 5)}
        for i, j in edges:
            if (i, j) in front or (j, i) in front:
                style, lw = "-", 1.7
            elif (i, j) in far_top or (j, i) in far_top:
                style, lw = "-", 1.8  # make full depth obvious at the far nosing
            else:
                style, lw = "--", 1.15
            ax.plot(
                [uv[i, 0], uv[j, 0]],
                [uv[i, 1], uv[j, 1]],
                color="#2ecc71",
                lw=lw,
                ls=style,
            )
        h_img, w_img = cropped[2].shape[:2]
        ax.set_xlim(0, w_img - 1)
        ax.set_ylim(h_img - 1, 0)
        ax.text(
            0.02,
            0.98,
            r"Declared: $0.10$ m curb",
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=6.5,
            color="yellow",
            bbox=dict(boxstyle="round,pad=0.2", fc="black", alpha=0.45, lw=0),
        )
        fig.tight_layout(pad=0.25)
        out = FIG / "vision_rollout.pdf"
        fig.savefig(out, bbox_inches="tight", pad_inches=0.03)
        plt.close(fig)
    return out


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    print("architecture:", make_architecture())
    print("search_and_timing:", make_search_and_timing())
    print("vision_rollout:", make_vision_rollout())
    print("shoulder_mass_rollout:", make_shoulder_rollout())


if __name__ == "__main__":
    main()
