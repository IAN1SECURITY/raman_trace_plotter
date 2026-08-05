#!/usr/bin/env python3
"""
Plot Raman along-tube trace scans.

Expected input folder layout:
  trace_folder/
    parameters.json
    spectra/
      step_000000/
        rbm_spectrum.csv
        dg_spectrum.csv
      step_000001/
        ...

Each spectrum CSV should contain:
  raman_shift_cm-1, raw_counts
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw


def lorentzian_unit(x: np.ndarray, center: float, gamma: float) -> np.ndarray:
    return gamma * gamma / ((x - center) ** 2 + gamma * gamma)


def read_spectrum(path: Path) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(path)
    return df["raman_shift_cm-1"].to_numpy(float), df["raw_counts"].to_numpy(float)


def read_params(trace_folder: Path) -> dict:
    path = trace_folder / "parameters.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def step_dirs(spectra_dir: Path) -> list[tuple[int, Path]]:
    out = []
    for p in spectra_dir.iterdir():
        if p.is_dir():
            m = re.search(r"step_(\d+)$", p.name)
            if m:
                out.append((int(m.group(1)), p))
    return sorted(out)


def cosmic_clean(
    shifts: np.ndarray,
    intensity: np.ndarray,
    windows: tuple[tuple[float, float], ...],
    *,
    threshold_counts: float = 80.0,
    z_threshold: float = 12.0,
) -> tuple[np.ndarray, list[dict]]:
    cleaned = intensity.copy()
    replacements: list[dict] = []
    for lo, hi in windows:
        idxs = np.where((shifts >= lo) & (shifts <= hi))[0]
        for idx in idxs:
            a = max(0, idx - 4)
            b = min(len(cleaned), idx + 5)
            neighbors = np.delete(cleaned[a:b], idx - a)
            if len(neighbors) < 5:
                continue
            med = float(np.median(neighbors))
            mad = float(np.median(np.abs(neighbors - med))) + 1e-9
            excess = float(cleaned[idx] - med)
            if excess <= threshold_counts or excess / (1.4826 * mad) <= z_threshold:
                continue
            adj = np.array([cleaned[max(0, idx - 1)], cleaned[min(len(cleaned) - 1, idx + 1)]])
            if np.max(adj - med) < 0.55 * excess:
                replacements.append(
                    {"shift": float(shifts[idx]), "old": float(cleaned[idx]), "new": med, "excess": excess}
                )
                cleaned[idx] = med
    return cleaned, replacements


def fit_band(
    shifts: np.ndarray,
    intensity: np.ndarray,
    fit_window: tuple[float, float],
    center_window: tuple[float, float],
    gamma_range: tuple[float, float, float],
    *,
    positive: bool = True,
    center_step: float | None = None,
) -> dict:
    mask = (shifts >= fit_window[0]) & (shifts <= fit_window[1])
    x = shifts[mask]
    y = intensity[mask]
    if len(y) < 6 or not np.any(np.isfinite(y)):
        return empty_fit()
    center_step = center_step or (0.08 if center_window[1] < 300 else 0.25)
    y_mean = float(np.mean(y))
    sst = float(np.sum((y - y_mean) ** 2))
    best = None
    for center in np.arange(center_window[0], center_window[1] + 1e-9, center_step):
        xc = x - center
        for gamma in np.arange(gamma_range[0], gamma_range[1] + 1e-9, gamma_range[2]):
            lor = lorentzian_unit(x, center, gamma)
            design = np.column_stack([lor, np.ones_like(x), xc])
            coef, *_ = np.linalg.lstsq(design, y, rcond=None)
            if positive and coef[0] < 0:
                continue
            fit = design @ coef
            sse = float(np.sum((y - fit) ** 2))
            if best is None or sse < best["sse"]:
                best = {
                    "x": x,
                    "y": y,
                    "center": float(center),
                    "fwhm": float(2 * gamma),
                    "amp": float(coef[0]),
                    "baseline": coef[1] + coef[2] * xc,
                    "fit": fit,
                    "sse": sse,
                    "r2": float(1 - sse / sst) if sst > 0 else float("nan"),
                    "rmse": float(math.sqrt(sse / len(y))),
                }
    if best is None:
        return empty_fit()
    best["snr"] = best["amp"] / (best["rmse"] + 1e-9)
    return best


def empty_fit() -> dict:
    return {"center": np.nan, "fwhm": np.nan, "amp": np.nan, "r2": np.nan, "rmse": np.nan, "snr": np.nan}


def interp_for_map(shifts: np.ndarray, intensity: np.ndarray, grid: np.ndarray) -> np.ndarray:
    if shifts.min() > grid[0] or shifts.max() < grid[-1]:
        return np.full_like(grid, np.nan, dtype=float)
    order = np.argsort(shifts)
    return np.interp(grid, shifts[order], intensity[order])


def parameter_defaults(params: dict, args: argparse.Namespace) -> dict:
    rbm_cfg = params.get("bands", {}).get("RBM", {})
    d_cfg = params.get("bands", {}).get("D", {})
    g_cfg = params.get("bands", {}).get("G", {})

    rbm_center = args.rbm_center or float(rbm_cfg.get("center_cm-1", params.get("rbm_cm-1", 192.0)))
    rbm_window = args.rbm_window or float(rbm_cfg.get("window_cm-1", 30.0))
    rbm_tol = args.rbm_center_tolerance or float(rbm_cfg.get("center_tolerance_cm-1", 7.0))

    d_center = args.d_center or float(d_cfg.get("center_cm-1", 1350.0))
    d_window = args.d_window or float(d_cfg.get("window_cm-1", 100.0))
    d_tol = args.d_center_tolerance or float(d_cfg.get("center_tolerance_cm-1", 50.0))

    g_center = args.g_center or float(g_cfg.get("center_cm-1", 1575.0))
    g_window = args.g_window or float(g_cfg.get("window_cm-1", 100.0))
    g_tol = args.g_center_tolerance or float(g_cfg.get("center_tolerance_cm-1", 25.0))

    return {
        "axis_step_um": float(params.get("y_step_um", params.get("scan", {}).get("y_step_um", 1.0))),
        "rbm_fit": tuple(args.rbm_fit_range) if args.rbm_fit_range else (rbm_center - rbm_window / 2, rbm_center + rbm_window / 2),
        "rbm_center_window": (rbm_center - rbm_tol, rbm_center + rbm_tol),
        "rbm_gamma": tuple(args.rbm_gamma_range),
        "rbm_min_amp": float(rbm_cfg.get("min_amplitude", 4.0)),
        "rbm_min_snr": float(rbm_cfg.get("min_snr", 1.5)),
        "rbm_min_fwhm": float(rbm_cfg.get("min_fwhm_cm-1", 1.0)),
        "rbm_max_fwhm": float(rbm_cfg.get("max_fwhm_cm-1", 20.0)),
        "d_fit": tuple(args.d_fit_range) if args.d_fit_range else (d_center - d_window / 2, d_center + d_window / 2),
        "d_center_window": (d_center - d_tol, d_center + d_tol),
        "d_keep": tuple(args.d_keep_range) if args.d_keep_range else (d_center - d_tol, d_center + d_tol),
        "d_gamma": tuple(args.d_gamma_range),
        "g_fit": tuple(args.g_fit_range) if args.g_fit_range else (g_center - g_window / 2, g_center + g_window / 2),
        "g_center_window": (g_center - g_tol, g_center + g_tol),
        "g_gamma": tuple(args.g_gamma_range),
        "g_min_amp": float(g_cfg.get("min_amplitude", 20.0)),
    }


def analyze(trace_folder: Path, out_dir: Path, cfg: dict) -> tuple[list[dict], list[dict], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    spectra = trace_folder / "spectra"
    rows: list[dict] = []
    cosmic_rows: list[dict] = []
    rbm_grid = np.linspace(cfg["rbm_fit"][0], cfg["rbm_fit"][1], 220)
    dg_grid = np.linspace(min(cfg["d_fit"][0], cfg["g_fit"][0]), max(cfg["d_fit"][1], cfg["g_fit"][1]), 360)
    rbm_matrix = []
    dg_matrix = []

    for step, folder in step_dirs(spectra):
        rbm_path = folder / "rbm_spectrum.csv"
        dg_path = folder / "dg_spectrum.csv"
        if not rbm_path.exists() and not dg_path.exists():
            continue
        if rbm_path.exists():
            r_shift, r_raw = read_spectrum(rbm_path)
            r_clean, r_repl = cosmic_clean(r_shift, r_raw, (cfg["rbm_fit"],))
            rbm = fit_band(r_shift, r_clean, cfg["rbm_fit"], cfg["rbm_center_window"], cfg["rbm_gamma"], positive=True)
            rbm_matrix.append(interp_for_map(r_shift, r_raw, rbm_grid))
        else:
            rbm = empty_fit()
            r_repl = []
            rbm_matrix.append(np.full_like(rbm_grid, np.nan))
        if dg_path.exists():
            d_shift, d_raw = read_spectrum(dg_path)
            d_clean, d_repl = cosmic_clean(d_shift, d_raw, (cfg["d_fit"], cfg["g_fit"]))
            dfit = fit_band(d_shift, d_clean, cfg["d_fit"], cfg["d_center_window"], cfg["d_gamma"], positive=True)
            gfit = fit_band(d_shift, d_clean, cfg["g_fit"], cfg["g_center_window"], cfg["g_gamma"], positive=True)
            dg_matrix.append(interp_for_map(d_shift, d_raw, dg_grid))
        else:
            dfit = empty_fit()
            gfit = empty_fit()
            d_repl = []
            dg_matrix.append(np.full_like(dg_grid, np.nan))

        rbm_good = (
            np.isfinite(rbm["center"])
            and rbm["amp"] >= cfg["rbm_min_amp"]
            and rbm["snr"] >= cfg["rbm_min_snr"]
            and cfg["rbm_min_fwhm"] <= rbm["fwhm"] <= cfg["rbm_max_fwhm"]
        )
        d_keep = np.isfinite(dfit["center"]) and cfg["d_keep"][0] <= dfit["center"] <= cfg["d_keep"][1]
        g_good = np.isfinite(gfit["amp"]) and gfit["amp"] > cfg["g_min_amp"]
        ratio = dfit["amp"] / gfit["amp"] if d_keep and g_good and gfit["amp"] > 0 else np.nan

        row = {
            "step": step,
            "tube_axis_um": float(step * cfg["axis_step_um"]),
            "rbm_peak": rbm["center"],
            "rbm_fwhm": rbm["fwhm"],
            "rbm_amp": rbm["amp"],
            "rbm_r2": rbm["r2"],
            "rbm_snr": rbm["snr"],
            "rbm_good": bool(rbm_good),
            "d_center": dfit["center"],
            "d_fwhm": dfit["fwhm"],
            "d_amp": dfit["amp"],
            "d_r2": dfit["r2"],
            "d_snr": dfit["snr"],
            "g_center": gfit["center"],
            "g_fwhm": gfit["fwhm"],
            "g_amp": gfit["amp"],
            "g_r2": gfit["r2"],
            "id_ig": float(ratio) if np.isfinite(ratio) else "",
            "dg_good": bool(np.isfinite(ratio)),
            "cosmic_rbm": len(r_repl),
            "cosmic_dg": len(d_repl),
            "rbm_file": str(rbm_path) if rbm_path.exists() else "",
            "dg_file": str(dg_path) if dg_path.exists() else "",
        }
        rows.append(row)
        for rep in r_repl:
            cosmic_rows.append({"step": step, "band": "RBM", **rep})
        for rep in d_repl:
            cosmic_rows.append({"step": step, "band": "DG", **rep})
    return rows, cosmic_rows, rbm_grid, np.vstack(rbm_matrix), dg_grid, np.vstack(dg_matrix)


def draw_trace(rows: list[dict], key: str, path: Path, title: str, ylabel: str, *, good_key: str | None = None, ylim: tuple[float, float] | None = None) -> None:
    vals = [float(r[key]) for r in rows if r.get(key, "") != "" and np.isfinite(r[key])]
    if not vals:
        return
    if ylim is None:
        lo = float(np.floor(np.nanpercentile(vals, 1) - 0.5))
        hi = float(np.ceil(np.nanpercentile(vals, 99) + 0.5))
        if key.endswith("fwhm"):
            lo = 0.0
            hi = max(8.0, float(np.ceil(np.nanpercentile(vals, 98) + 1)))
        if key == "id_ig":
            lo = 0.0
            hi = max(0.02, float(np.nanpercentile(vals, 98) * 1.25))
        ylim = (lo, hi)

    w, h = 1250, 420
    left, right, top, bottom = 82, 32, 44, 62
    img = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(img)
    d.text((left, 14), title, fill=(0, 0, 0))
    d.rectangle((left, top, w - right, h - bottom), outline=(30, 30, 30))
    ymin, ymax = ylim
    tick_fmt = "{:.2f}" if (ymax - ymin) <= 5 else "{:.3g}"
    for yy in np.linspace(ymin, ymax, 5):
        yp = h - bottom - (yy - ymin) / (ymax - ymin) * (h - top - bottom)
        d.line((left, yp, w - right, yp), fill=(228, 228, 228))
        d.text((left - 70, yp - 7), tick_fmt.format(yy), fill=(0, 0, 0))
    max_axis = max(float(r["tube_axis_um"]) for r in rows)
    for tick in np.linspace(0, max_axis, 7):
        xp = left + tick / max_axis * (w - left - right)
        d.line((xp, h - bottom, xp, h - bottom + 5), fill=(0, 0, 0))
        d.text((xp - 14, h - bottom + 12), f"{tick:.0f}", fill=(0, 0, 0))
    for r in rows:
        val = r.get(key, "")
        if val == "" or not np.isfinite(val):
            continue
        xp = left + float(r["tube_axis_um"]) / max_axis * (w - left - right)
        yp = h - bottom - (min(max(float(val), ymin), ymax) - ymin) / (ymax - ymin) * (h - top - bottom)
        good = True if good_key is None else bool(r[good_key])
        fill = (220, 239, 248) if good else (230, 230, 230)
        outline = (90, 105, 112) if good else (155, 155, 155)
        d.ellipse((xp - 3.4, yp - 3.4, xp + 3.4, yp + 3.4), fill=fill, outline=outline)
    d.text((w // 2 - 48, h - 22), "tube axis (um)", fill=(0, 0, 0))
    d.text((12, top + 128), ylabel, fill=(0, 0, 0))
    img.save(path)


def color_map(value: float, vmin: float, vmax: float) -> tuple[int, int, int]:
    if not np.isfinite(value):
        return (210, 210, 210)
    t = (value - vmin) / (vmax - vmin) if vmax > vmin else 0.5
    t = max(0.0, min(1.0, t))
    stops = [
        (0.0, (250, 250, 250)),
        (0.25, (184, 218, 238)),
        (0.55, (55, 142, 200)),
        (0.80, (255, 207, 75)),
        (1.0, (190, 55, 45)),
    ]
    for (a, ca), (b, cb) in zip(stops[:-1], stops[1:]):
        if a <= t <= b:
            u = (t - a) / (b - a)
            return tuple(int(ca[i] * (1 - u) + cb[i] * u) for i in range(3))
    return stops[-1][1]


def draw_shift_map(shifts: np.ndarray, matrix: np.ndarray, path: Path, title: str, window: tuple[float, float]) -> None:
    mask = (shifts >= window[0]) & (shifts <= window[1])
    sh = shifts[mask]
    mat = matrix[:, mask]
    if mat.size == 0 or np.all(~np.isfinite(mat)):
        return
    mat2 = mat - np.nanpercentile(mat, 10, axis=1)[:, None]
    nstep, nsh = mat2.shape
    cell_w = max(2, int(1200 / nstep))
    cell_h = max(1, int(260 / nsh))
    left, right, top, bottom = 78, 110, 42, 60
    w = left + nstep * cell_w + right
    h = top + nsh * cell_h + bottom
    img = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(img)
    d.text((left, 12), title, fill=(0, 0, 0))
    vmax = float(np.nanpercentile(np.clip(mat2, 0, None), 98)) or 1.0
    for i in range(nstep):
        for j in range(nsh):
            x0 = left + i * cell_w
            y0 = top + (nsh - 1 - j) * cell_h
            value = mat2[i, j]
            d.rectangle((x0, y0, x0 + cell_w, y0 + cell_h), fill=color_map(max(0, value) if np.isfinite(value) else np.nan, 0, vmax))
    d.rectangle((left, top, left + nstep * cell_w, top + nsh * cell_h), outline=(30, 30, 30))
    max_axis = nstep - 1
    for tick in np.linspace(0, max_axis, 7):
        xp = left + tick / max_axis * (nstep - 1) * cell_w
        d.line((xp, top + nsh * cell_h, xp, top + nsh * cell_h + 5), fill=(0, 0, 0))
        d.text((xp - 14, top + nsh * cell_h + 10), f"{tick:.0f}", fill=(0, 0, 0))
    for sv in np.linspace(window[0], window[1], 5):
        yp = top + (nsh - 1 - (sv - window[0]) / (window[1] - window[0]) * (nsh - 1)) * cell_h
        d.line((left - 5, yp, left, yp), fill=(0, 0, 0))
        d.text((left - 55, yp - 7), f"{sv:.0f}", fill=(0, 0, 0))
    d.text((left + nstep * cell_w / 2 - 45, h - 24), "tube axis (um)", fill=(0, 0, 0))
    d.text((10, top + nsh * cell_h / 2 - 8), "shift", fill=(0, 0, 0))
    img.save(path)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def parse_axis_ranges(values: list[str]) -> list[tuple[float, float]]:
    ranges = []
    for value in values:
        lo, hi = value.split(":", 1)
        ranges.append((float(lo), float(hi)))
    return ranges


def select_fit_check_rows(rows: list[dict], args: argparse.Namespace) -> list[dict]:
    df = pd.DataFrame(rows)
    selected = []
    if args.check_axes:
        for axis in args.check_axes:
            idx = (df["tube_axis_um"] - axis).abs().idxmin()
            selected.append(df.loc[idx].to_dict())
    for lo, hi in parse_axis_ranges(args.check_ranges or []):
        sub = df[(df["tube_axis_um"] >= lo) & (df["tube_axis_um"] <= hi)]
        if len(sub):
            if args.random_checks:
                sub = sub.sample(n=min(args.random_checks, len(sub)), random_state=args.seed)
            selected.extend(sub.to_dict("records"))
    if args.random_checks and not args.check_ranges:
        pool = df[df["rbm_good"].astype(bool)] if args.check_band == "RBM" else df[df["dg_good"].astype(bool)]
        if len(pool):
            selected.extend(pool.sample(n=min(args.random_checks, len(pool)), random_state=args.seed).to_dict("records"))
    if args.top_fwhm:
        selected.extend(df.sort_values("rbm_fwhm", ascending=False).head(args.top_fwhm).to_dict("records"))
    seen = set()
    unique = []
    for row in selected:
        step = int(row["step"])
        if step not in seen:
            unique.append(row)
            seen.add(step)
    return unique


def draw_fit_checks(trace_folder: Path, rows: list[dict], cfg: dict, out_path: Path, *, band: str) -> None:
    if not rows:
        return
    spectra = trace_folder / "spectra"
    cols = 4 if band == "DG" else 5
    panel_w = 450 if band == "DG" else 360
    panel_h = 285 if band == "DG" else 250
    nrows = int(math.ceil(len(rows) / cols))
    w = 20 + cols * panel_w
    h = 52 + nrows * panel_h
    img = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(img)
    d.text((24, 12), f"{band} fit checks", fill=(0, 0, 0))
    for i, row in enumerate(rows):
        step = int(row["step"])
        folder = spectra / f"step_{step:06d}"
        if band == "RBM":
            path = folder / "rbm_spectrum.csv"
            if not path.exists():
                continue
            sh, raw = read_spectrum(path)
            clean, _ = cosmic_clean(sh, raw, (cfg["rbm_fit"],))
            fit = fit_band(sh, clean, cfg["rbm_fit"], cfg["rbm_center_window"], cfg["rbm_gamma"], positive=True)
            fits = [(fit, cfg["rbm_fit"])]
            window = cfg["rbm_fit"]
            title = f"axis={row['tube_axis_um']:.0f}, peak={fit['center']:.2f}\nFWHM={fit['fwhm']:.2f}, amp={fit['amp']:.1f}, R2={fit['r2']:.2f}, SNR={fit['snr']:.1f}"
        else:
            path = folder / "dg_spectrum.csv"
            if not path.exists():
                continue
            sh, raw = read_spectrum(path)
            clean, _ = cosmic_clean(sh, raw, (cfg["d_fit"], cfg["g_fit"]))
            dfit = fit_band(sh, clean, cfg["d_fit"], cfg["d_center_window"], cfg["d_gamma"], positive=True)
            gfit = fit_band(sh, clean, cfg["g_fit"], cfg["g_center_window"], cfg["g_gamma"], positive=True)
            fits = [(dfit, cfg["d_fit"]), (gfit, cfg["g_fit"])]
            window = (min(cfg["d_fit"][0], cfg["g_fit"][0]), max(cfg["d_fit"][1], cfg["g_fit"][1]))
            ratio = dfit["amp"] / gfit["amp"] if np.isfinite(dfit["amp"]) and np.isfinite(gfit["amp"]) and gfit["amp"] > 0 else np.nan
            title = f"axis={row['tube_axis_um']:.0f}, D/G={ratio:.4f}\nD {dfit['center']:.1f}, amp={dfit['amp']:.1f}, R2={dfit['r2']:.2f}\nG {gfit['center']:.1f}, amp={gfit['amp']:.0f}, R2={gfit['r2']:.2f}"
        col = i % cols
        rr = i // cols
        box = (20 + col * panel_w, 42 + rr * panel_h, 20 + (col + 1) * panel_w - 10, 42 + (rr + 1) * panel_h - 10)
        draw_single_fit_panel(d, box, sh, raw, fits, window, title)
    img.save(out_path)


def draw_single_fit_panel(
    d: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    shifts: np.ndarray,
    raw: np.ndarray,
    fits: list[tuple[dict, tuple[float, float]]],
    window: tuple[float, float],
    title: str,
) -> None:
    x0, y0, x1, y1 = box
    pad_l, pad_r, pad_t, pad_b = 42, 12, 44, 28
    px0, py0 = x0 + pad_l, y0 + pad_t
    px1, py1 = x1 - pad_r, y1 - pad_b
    mask = (shifts >= window[0]) & (shifts <= window[1])
    xs = shifts[mask]
    ys = raw[mask]
    yvals = list(ys)
    for fit, _ in fits:
        if "fit" in fit:
            yvals += list(fit["fit"]) + list(fit["baseline"])
    ymin = float(np.nanpercentile(yvals, 1))
    ymax = float(np.nanpercentile(yvals, 99.5))
    if ymax <= ymin:
        ymax = ymin + 1
    margin = (ymax - ymin) * 0.06 + 1
    ymin -= margin
    ymax += margin

    def tx(x: float) -> float:
        return px0 + (x - window[0]) / (window[1] - window[0]) * (px1 - px0)

    def ty(y: float) -> float:
        return py1 - (min(max(y, ymin), ymax) - ymin) / (ymax - ymin) * (py1 - py0)

    d.rectangle((px0, py0, px1, py1), fill=(246, 250, 255), outline=(80, 80, 80))
    for yy in np.linspace(ymin, ymax, 3):
        yp = ty(float(yy))
        d.line((px0, yp, px1, yp), fill=(225, 225, 225))
        d.text((x0 + 4, yp - 6), f"{yy:.0f}", fill=(70, 70, 70))

    def poly(xarr, yarr, color, width=1):
        pts = [(tx(float(a)), ty(float(b))) for a, b in zip(xarr, yarr) if np.isfinite(a) and np.isfinite(b)]
        if len(pts) > 1:
            d.line(pts, fill=color, width=width)

    poly(xs, ys, (45, 45, 45), 1)
    for fit, _ in fits:
        if "fit" not in fit:
            continue
        poly(fit["x"], fit["baseline"], (43, 101, 177), 2)
        poly(fit["x"], fit["fit"], (225, 55, 45), 2)
        d.line((tx(fit["center"]), py0, tx(fit["center"]), py1), fill=(225, 55, 45), width=1)
    d.text((x0 + 4, y0 + 3), title, fill=(0, 0, 0))


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Raman along-tube trace scans.")
    parser.add_argument("trace_folder", type=Path, help="Folder containing parameters.json and spectra/")
    parser.add_argument("--out", type=Path, default=None, help="Output folder. Defaults to trace_folder/analysis_plots")
    parser.add_argument("--label", default=None, help="Figure label/title prefix")
    parser.add_argument("--rbm-center", type=float, default=None)
    parser.add_argument("--rbm-window", type=float, default=None)
    parser.add_argument("--rbm-center-tolerance", type=float, default=None)
    parser.add_argument("--rbm-fit-range", type=float, nargs=2, default=None)
    parser.add_argument("--rbm-gamma-range", type=float, nargs=3, default=(0.6, 12.0, 0.2), metavar=("MIN", "MAX", "STEP"))
    parser.add_argument("--d-center", type=float, default=None)
    parser.add_argument("--d-window", type=float, default=None)
    parser.add_argument("--d-center-tolerance", type=float, default=None)
    parser.add_argument("--d-fit-range", type=float, nargs=2, default=None)
    parser.add_argument("--d-keep-range", type=float, nargs=2, default=None)
    parser.add_argument("--d-gamma-range", type=float, nargs=3, default=(8.0, 35.0, 0.5), metavar=("MIN", "MAX", "STEP"))
    parser.add_argument("--g-center", type=float, default=None)
    parser.add_argument("--g-window", type=float, default=None)
    parser.add_argument("--g-center-tolerance", type=float, default=None)
    parser.add_argument("--g-fit-range", type=float, nargs=2, default=None)
    parser.add_argument("--g-gamma-range", type=float, nargs=3, default=(2.0, 25.0, 0.5), metavar=("MIN", "MAX", "STEP"))
    parser.add_argument("--check-band", choices=["RBM", "DG"], default="RBM")
    parser.add_argument("--check-axes", type=float, nargs="*", default=None, help="Specific tube-axis positions to inspect")
    parser.add_argument("--check-ranges", nargs="*", default=None, help="Axis ranges like 20:40 100:130")
    parser.add_argument("--random-checks", type=int, default=0, help="Random fit checks globally or per range")
    parser.add_argument("--top-fwhm", type=int, default=0, help="Add top-N RBM FWHM points to RBM fit checks")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    random.seed(args.seed)
    trace_folder = args.trace_folder.resolve()
    params = read_params(trace_folder)
    cfg = parameter_defaults(params, args)
    out = (args.out or (trace_folder / "analysis_plots")).resolve()
    for sub in ["RBM", "DG_ratio", "fit_checks", "data_tables"]:
        (out / sub).mkdir(parents=True, exist_ok=True)
    label = args.label or trace_folder.name

    rows, cosmic_rows, rbm_shift, rbm_matrix, dg_shift, dg_matrix = analyze(trace_folder, out, cfg)
    draw_trace(rows, "rbm_peak", out / "RBM" / "RBM_peak_along_tube.png", f"{label}: RBM peak along tube", "RBM peak", good_key="rbm_good")
    draw_trace(rows, "rbm_fwhm", out / "RBM" / "RBM_FWHM_along_tube.png", f"{label}: RBM FWHM along tube", "RBM FWHM", good_key="rbm_good")
    draw_trace(rows, "id_ig", out / "DG_ratio" / "ID_IG_along_tube.png", f"{label}: I_D/I_G along tube", "I_D/I_G", good_key="dg_good")
    draw_trace(rows, "d_center", out / "DG_ratio" / "D_center_along_tube.png", f"{label}: D center along tube", "D center", good_key="dg_good")
    draw_shift_map(rbm_shift, rbm_matrix, out / "RBM" / "RBM_intensity_shift_axis_map.png", f"{label}: RBM intensity map", cfg["rbm_fit"])
    draw_shift_map(dg_shift, dg_matrix, out / "DG_ratio" / "DG_intensity_shift_axis_map.png", f"{label}: D/G intensity map", (min(cfg["d_fit"][0], cfg["g_fit"][0]), max(cfg["d_fit"][1], cfg["g_fit"][1])))

    write_csv(out / "data_tables" / "fit_results.csv", rows)
    write_csv(out / "data_tables" / "cosmic_replacements.csv", cosmic_rows)
    good_rbm = [r for r in rows if r["rbm_good"]]
    good_dg = [r for r in rows if r["dg_good"] and r["id_ig"] != ""]
    summary = [{
        "n_steps": len(rows),
        "rbm_good": len(good_rbm),
        "dg_good": len(good_dg),
        "median_rbm_peak": float(np.nanmedian([r["rbm_peak"] for r in good_rbm])) if good_rbm else "",
        "median_rbm_fwhm": float(np.nanmedian([r["rbm_fwhm"] for r in good_rbm])) if good_rbm else "",
        "median_id_ig": float(np.nanmedian([r["id_ig"] for r in good_dg])) if good_dg else "",
        "rbm_fit_window": f"{cfg['rbm_fit'][0]}-{cfg['rbm_fit'][1]} cm^-1",
        "rbm_center_search": f"{cfg['rbm_center_window'][0]}-{cfg['rbm_center_window'][1]} cm^-1",
        "d_fit_window": f"{cfg['d_fit'][0]}-{cfg['d_fit'][1]} cm^-1",
        "g_fit_window": f"{cfg['g_fit'][0]}-{cfg['g_fit'][1]} cm^-1",
        "cosmic_points_removed": len(cosmic_rows),
    }]
    write_csv(out / "data_tables" / "summary.csv", summary)

    checks = select_fit_check_rows(rows, args)
    if checks:
        draw_fit_checks(trace_folder, checks, cfg, out / "fit_checks" / f"{args.check_band}_fit_checks.png", band=args.check_band)
        write_csv(out / "fit_checks" / f"{args.check_band}_fit_check_points.csv", checks)

    (out / "README.md").write_text(
        "Raman trace analysis output\n\n"
        "- RBM/: RBM peak, FWHM, and intensity map.\n"
        "- DG_ratio/: I_D/I_G, D center, and D/G intensity map.\n"
        "- fit_checks/: requested raw spectra with Lorentzian + linear baseline fits.\n"
        "- data_tables/: fit results, cosmic-ray replacements, and summary.\n",
    )
    print(out)
    print(summary[0])


if __name__ == "__main__":
    main()
