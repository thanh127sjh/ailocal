#!/usr/bin/env python3
"""
Cleans, filters, recovers true 360-degree floating joystick vectors via vectorized
NCC golden-knob tracking + robust per-stroke anchor estimation, re-computes calibrated
portrait HP/MP arc aux features, and packages all valid SKP sessions into a clean zip
ready for 1-click Google Colab GPU training.
"""

from __future__ import annotations

import argparse
import json
import math
import zipfile
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image


def rgb_to_hsv_np(rgb: np.ndarray) -> np.ndarray:
    arr = rgb.astype(np.float32) / 255.0
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    cmax = np.max(arr, axis=-1)
    cmin = np.min(arr, axis=-1)
    delta = cmax - cmin

    h = np.zeros_like(cmax)
    mask = delta > 1e-6
    rm = mask & (cmax == r)
    gm = mask & (cmax == g)
    bm = mask & (cmax == b)
    h[rm] = 60.0 * (((g[rm] - b[rm]) / delta[rm]) % 6.0)
    h[gm] = 60.0 * (((b[gm] - r[gm]) / delta[gm]) + 2.0)
    h[bm] = 60.0 * (((r[bm] - g[bm]) / delta[bm]) + 4.0)

    s = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0)
    return np.stack([h / 2.0, s * 255.0, cmax * 255.0], axis=-1)


def estimate_portrait_hp_mp(rgb: np.ndarray, cfg: dict) -> Tuple[float, float]:
    h, w, _ = rgb.shape
    hsv = rgb_to_hsv_np(rgb)

    def crop(rect: dict) -> np.ndarray:
        x1 = max(0, min(w - 1, int(rect["left"] * w)))
        x2 = max(x1 + 1, min(w, int(rect["right"] * w)))
        y1 = max(0, min(h - 1, int(rect["top"] * h)))
        y2 = max(y1 + 1, min(h, int(rect["bottom"] * h)))
        return hsv[y1:y2, x1:x2]

    def in_range(sub: np.ndarray, r: dict) -> np.ndarray:
        return (
            (sub[..., 0] >= r["hMin"]) & (sub[..., 0] <= r["hMax"]) &
            (sub[..., 1] >= r["sMin"]) & (sub[..., 1] <= r["sMax"]) &
            (sub[..., 2] >= r["vMin"]) & (sub[..., 2] <= r["vMax"])
        )

    hp_sub = crop(cfg["rois"]["hpBar"])
    hp_mask = in_range(hp_sub, cfg["hsvRanges"]["hpRedLow"]) | in_range(hp_sub, cfg["hsvRanges"]["hpRedHigh"])
    hp_ratio = float(min(1.0, hp_mask.mean() / 0.28))

    mp_sub = crop(cfg["rois"]["mpBar"])
    mp_mask = in_range(mp_sub, cfg["hsvRanges"]["mpBlue"])
    mp_ratio = float(min(1.0, mp_mask.mean() / 0.28))
    return round(hp_ratio, 4), round(mp_ratio, 4)


def vector_to_joy_class(dx: float, dy: float, deadzone: float = 0.18) -> int:
    mag = math.hypot(dx, dy)
    if mag < deadzone:
        return 0
    angle_deg = math.degrees(math.atan2(dy, dx))
    if angle_deg < 0.0:
        angle_deg += 360.0
    sector = int((angle_deg + 11.25) / 22.5) % 16
    return sector + 1


class FloatingJoystickRecoverer:
    """
    Recovers true 360-degree floating joystick vectors from recorded 224x128 RGB frames
    when fixed-center recording introduced down-right offset bias.
    """

    def __init__(self, ref_idle_frame: Path) -> None:
        im = np.asarray(Image.open(ref_idle_frame).convert("RGB")).astype(np.float32)
        sub = im[82:104, 24:46]
        warm = (sub[..., 0] - sub[..., 2]) + 0.5 * (sub[..., 1] - sub[..., 2])
        win = sliding_window_view(warm, (7, 7)).mean(axis=(-1, -2))
        py, px = np.unravel_index(np.argmax(win), win.shape)
        ky, kx = 82 + int(py) + 3, 24 + int(px) + 3
        tmpl = im[ky - 5 : ky + 6, kx - 5 : kx + 6]
        self.tmpl_n = tmpl - tmpl.mean()
        self.tmpl_norm = float(np.linalg.norm(self.tmpl_n)) + 1e-6

    def track_knob(self, rgb: np.ndarray) -> Tuple[float, float, float]:
        # Strictly above bottom XP bar (y=72..120, x=18..76 on 224x128)
        roi = rgb[72:120, 18:76].astype(np.float32)
        win = sliding_window_view(roi, (11, 11, 3))[:, :, 0]
        w_mean = win.mean(axis=(-3, -2, -1), keepdims=True)
        wn = win - w_mean
        wn_norm = np.sqrt(np.sum(wn * wn, axis=(-3, -2, -1))) + 1e-6
        ncc = np.sum(wn * self.tmpl_n, axis=(-3, -2, -1)) / (wn_norm * self.tmpl_norm)
        warmth = (win[..., 0] - win[..., 2]).mean(axis=(-2, -1)) / 255.0
        score = ncc + 0.4 * warmth
        py, px = np.unravel_index(np.argmax(score), score.shape)
        return float(px + 5 + 18), float(py + 5 + 72), float(score[py, px])

    def recover_session_strokes(
        self,
        rows: List[dict],
        frames_dir: Path,
        rgb_cache: Dict[int, np.ndarray],
    ) -> Dict[int, Tuple[float, float, int]]:
        """
        Traces each contiguous moving stroke (joy_cls != 0) and estimates the stroke's
        floating ring center using robust 5th-95th percentile mid-range blended with prior.
        Returns map: frame_idx -> (new_dx, new_dy, new_cls).
        """
        recovered: Dict[int, Tuple[float, float, int]] = {}
        n = len(rows)
        i = 0
        while i < n:
            if rows[i].get("joy_cls", 0) == 0:
                i += 1
                continue
            st = i
            while i < n and rows[i].get("joy_cls", 0) != 0:
                i += 1
            en = i  # exclusive

            stroke_pts: List[Tuple[int, float, float, float]] = []
            for p in range(st, en):
                fidx = int(rows[p]["idx"])
                rgb = rgb_cache.get(fidx)
                if rgb is None:
                    fp = frames_dir / f"{fidx:06d}.jpg"
                    if not fp.exists():
                        continue
                    with Image.open(fp) as im:
                        rgb = np.asarray(im.convert("RGB"))
                kx, ky, sc = self.track_knob(rgb)
                stroke_pts.append((fidx, kx, ky, sc))

            if not stroke_pts:
                continue

            xs = np.array([t[1] for t in stroke_pts], dtype=np.float32)
            ys = np.array([t[2] for t in stroke_pts], dtype=np.float32)
            x_lo, x_hi = np.percentile(xs, [5, 95])
            y_lo, y_hi = np.percentile(ys, [5, 95])
            span_x = float(x_hi - x_lo)
            span_y = float(y_hi - y_lo)

            prior_x, prior_y = 46.0, 102.0
            cx = 0.5 * (x_lo + x_hi) if span_x >= 10.0 else (0.35 * float(xs[0]) + 0.65 * prior_x)
            cy = 0.5 * (y_lo + y_hi) if span_y >= 10.0 else (0.35 * float(ys[0]) + 0.65 * prior_y)
            cx = float(min(max(cx, 38.0), 54.0))
            cy = float(min(max(cy, 95.0), 107.0))

            for fidx, kx, ky, sc in stroke_pts:
                # Only override when knob match confidence is solid
                if sc < 0.25:
                    continue
                vx = (kx - cx) / 14.0
                vy = (ky - cy) / 15.0
                mag = math.hypot(vx, vy)
                if mag > 1.0:
                    vx /= mag
                    vy /= mag
                cls = vector_to_joy_class(vx, vy, deadzone=0.16)
                # Preserve moving intent if touch was definitely active but knob near center
                if cls == 0 and mag > 0.05:
                    cls = vector_to_joy_class(vx / mag, vy / mag, deadzone=0.1)
                recovered[fidx] = (round(vx, 4), round(vy, 4), cls)
        return recovered


def is_junk_frame(rgb: np.ndarray, session_name: str, frame_idx: int) -> Tuple[bool, str]:
    if float(rgb.mean()) < 18.0:
        return True, "dark_loading"
    # Known early town/menu frames in two recorded sessions
    if session_name == "session_20261231_004418" and frame_idx < 105:
        return True, "town_or_menu"
    if session_name == "session_20261231_011750" and frame_idx < 35:
        return True, "town_or_menu"
    return False, "ok"


def session_needs_floating_recovery(rows: List[dict]) -> bool:
    """Detects severe fixed-center floating-joystick down-right bias (left sectors 8..11 almost empty)."""
    moving = [r for r in rows if int(r.get("joy_cls", 0)) != 0]
    if len(moving) < 40:
        return False
    left_cnt = sum(1 for r in moving if int(r["joy_cls"]) in (8, 9, 10, 11))
    right_down_cnt = sum(1 for r in moving if int(r["joy_cls"]) in (2, 3, 4, 5))
    return (left_cnt / len(moving) < 0.02) and (right_down_cnt / len(moving) > 0.55)


def prepare_merged_dataset(
    datasets_dir: Path,
    config_path: Path,
    output_zip: Path,
    min_session_frames: int = 20,
) -> Dict[str, object]:
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    sessions = sorted([
        p for p in datasets_dir.iterdir()
        if p.is_dir() and (p / "actions.jsonl").exists() and (p / "frames").exists()
    ])
    if not sessions:
        raise SystemExit(f"No valid session folders found in {datasets_dir}")

    # Pick idle reference frame for golden knob template
    ref_frame: Optional[Path] = None
    for cand in [
        datasets_dir / "session_20261231_011750" / "frames" / "000001.jpg",
        datasets_dir / "session_20261231_004418" / "frames" / "000001.jpg",
    ]:
        if cand.exists():
            ref_frame = cand
            break
    recoverer = FloatingJoystickRecoverer(ref_frame) if ref_frame is not None else None

    merged_rows: List[dict] = []
    frame_pairs: List[Tuple[int, Path]] = []
    dropped = Counter()
    joy_hist = Counter()
    btn_totals = np.zeros(7, dtype=int)
    hp_vals: List[float] = []
    mp_vals: List[float] = []
    included_sessions: List[str] = []
    recovered_sessions: List[str] = []

    out_idx = 0
    for sdir in sessions:
        rows = [
            json.loads(line)
            for line in (sdir / "actions.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if len(rows) < min_session_frames:
            dropped[f"tiny_session({sdir.name})"] += len(rows)
            continue

        included_sessions.append(sdir.name)
        rgb_cache: Dict[int, np.ndarray] = {}
        needs_rec = recoverer is not None and session_needs_floating_recovery(rows)
        recovered_map: Dict[int, Tuple[float, float, int]] = {}
        if needs_rec and recoverer is not None:
            recovered_sessions.append(sdir.name)
            # Load frames for stroke recovery
            for r in rows:
                fidx = int(r["idx"])
                fp = sdir / "frames" / f"{fidx:06d}.jpg"
                if fp.exists():
                    with Image.open(fp) as im:
                        rgb_cache[fidx] = np.asarray(im.convert("RGB"))
            recovered_map = recoverer.recover_session_strokes(rows, sdir / "frames", rgb_cache)

        prev_dx, prev_dy = 0.0, 0.0
        for row in rows:
            src_idx = int(row["idx"])
            fpath = sdir / "frames" / f"{src_idx:06d}.jpg"
            if not fpath.exists():
                dropped["missing_jpg"] += 1
                continue

            rgb = rgb_cache.get(src_idx)
            if rgb is None:
                with Image.open(fpath) as im:
                    rgb = np.asarray(im.convert("RGB"))

            skip, reason = is_junk_frame(rgb, sdir.name, src_idx)
            if skip:
                dropped[reason] += 1
                continue

            hp_r, mp_r = estimate_portrait_hp_mp(rgb, cfg)
            hp_vals.append(hp_r)
            mp_vals.append(mp_r)

            aux = list(row.get("aux", [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0]))
            while len(aux) < 9:
                aux.append(0.0)
            if hp_r > 0.02:
                aux[0] = hp_r
            if mp_r > 0.02:
                aux[1] = mp_r
            aux[7] = round(prev_dx, 4)
            aux[8] = round(prev_dy, 4)

            if src_idx in recovered_map:
                jdx, jdy, joy_cls = recovered_map[src_idx]
            else:
                jdx = float(row.get("joy_dx", 0.0))
                jdy = float(row.get("joy_dy", 0.0))
                joy_cls = int(row.get("joy_cls", 0))

            prev_dx, prev_dy = jdx, jdy
            btns = [int(x) for x in row.get("btns", [0] * 7)][:7]
            is_dagger = bool(row.get("dagger", False))

            # Give slightly higher weight to button-press frames & DAgger corrections
            weight = 2.0 if is_dagger else (1.5 if sum(btns) > 0 else 1.0)

            out_idx += 1
            clean_row = {
                "idx": out_idx,
                "ts": int(row["ts"]),
                "src_session": sdir.name,
                "joy_dx": round(jdx, 4),
                "joy_dy": round(jdy, 4),
                "joy_cls": joy_cls,
                "btns": btns,
                "aux": [round(float(v), 4) for v in aux[:9]],
                "state": "DUNGEON_COMBAT",
                "dagger": is_dagger,
                "weight": weight,
            }
            merged_rows.append(clean_row)
            frame_pairs.append((out_idx, fpath))
            joy_hist[joy_cls] += 1
            btn_totals += np.asarray(btns, dtype=int)

        rgb_cache.clear()

    output_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        actions_text = "\n".join(json.dumps(r) for r in merged_rows) + "\n"
        zf.writestr("actions.jsonl", actions_text.encode("utf-8"))
        for new_idx, src_path in frame_pairs:
            zf.write(src_path, arcname=f"frames/{new_idx:06d}.jpg")

    stats = {
        "sessions_merged": included_sessions,
        "floating_joystick_recovered": recovered_sessions,
        "kept_frames": len(merged_rows),
        "dropped": dict(dropped),
        "moving_frames": sum(v for k, v in joy_hist.items() if k != 0),
        "idle_frames": joy_hist.get(0, 0),
        "joy_histogram": dict(sorted(joy_hist.items())),
        "joy_classes_covered": len([k for k in joy_hist if k != 0]),
        "button_totals": btn_totals.tolist(),
        "calibrated_hp_mean": round(float(np.mean(hp_vals)) if hp_vals else 0.0, 3),
        "calibrated_mp_mean": round(float(np.mean(mp_vals)) if mp_vals else 0.0, 3),
        "output_zip": str(output_zip),
        "output_mb": round(output_zip.stat().st_size / (1024 * 1024), 2),
    }
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean, recover 360-deg joystick, and merge SKP sessions")
    parser.add_argument("--datasets-dir", type=Path, default=Path("/storage/emulated/0/Documents/SKP_AI/datasets"))
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("/data/user/0/com.agy/files/.gemini/antigravity-app/scratch/skp-local-ai/configs/redmi_k30pro_default.json"),
    )
    parser.add_argument("--output-zip", type=Path, default=Path("/storage/emulated/0/Documents/SKP_AI/datasets/merged_skp_v2.zip"))
    args = parser.parse_args()

    stats = prepare_merged_dataset(args.datasets_dir, args.config, args.output_zip)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
