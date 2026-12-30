#!/usr/bin/env python3
"""
Cleans, filters, re-computes calibrated portrait HP/MP arc aux features,
and packages all recorded SKP sessions into a single clean zip ready for Colab training.
"""

from __future__ import annotations

import argparse
import json
import zipfile
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image


def rgb_to_hsv_np(rgb: np.ndarray) -> np.ndarray:
    """Fast pure-NumPy RGB(0..255) -> OpenCV-scale HSV (H:0..179, S:0..255, V:0..255)."""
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
    h[rm] = (60.0 * (((g[rm] - b[rm]) / delta[rm]) % 6.0))
    h[gm] = (60.0 * (((b[gm] - r[gm]) / delta[gm]) + 2.0))
    h[bm] = (60.0 * (((r[bm] - g[bm]) / delta[bm]) + 4.0))

    s = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0)
    v = cmax
    return np.stack([h / 2.0, s * 255.0, v * 255.0], axis=-1)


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
    # Normalize against ~28% arc fill area inside bounding box
    hp_ratio = float(min(1.0, (hp_mask.mean() / 0.28)))

    mp_sub = crop(cfg["rois"]["mpBar"])
    mp_mask = in_range(mp_sub, cfg["hsvRanges"]["mpBlue"])
    mp_ratio = float(min(1.0, (mp_mask.mean() / 0.28)))
    return round(hp_ratio, 4), round(mp_ratio, 4)


def is_dark_or_menu_frame(rgb: np.ndarray, row: dict, session_name: str, frame_idx: int) -> Tuple[bool, str]:
    # 1. Dark loading screen
    if float(rgb.mean()) < 18.0:
        return True, "dark_loading"
    # 2. Known early Town/Menu frames in session_20261231_004418 (#1..#104 before entering dungeon)
    if session_name == "session_20261231_004418" and frame_idx < 105:
        return True, "town_or_menu"
    return False, "ok"


def prepare_merged_dataset(datasets_dir: Path, config_path: Path, output_zip: Path) -> Dict[str, object]:
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    sessions = sorted([
        p for p in datasets_dir.iterdir()
        if p.is_dir() and (p / "actions.jsonl").exists() and (p / "frames").exists()
    ])
    if not sessions:
        raise SystemExit(f"No valid session folders found in {datasets_dir}")

    merged_rows: List[dict] = []
    frame_pairs: List[Tuple[int, Path]] = []
    dropped = Counter()
    joy_hist = Counter()
    btn_totals = np.zeros(7, dtype=int)
    hp_vals: List[float] = []
    mp_vals: List[float] = []

    out_idx = 0
    for sdir in sessions:
        rows = [
            json.loads(line)
            for line in (sdir / "actions.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        prev_dx, prev_dy = 0.0, 0.0
        for row in rows:
            src_idx = int(row["idx"])
            fpath = sdir / "frames" / f"{src_idx:06d}.jpg"
            if not fpath.exists():
                dropped["missing_jpg"] += 1
                continue

            with Image.open(fpath) as im:
                rgb = np.asarray(im.convert("RGB"))

            skip, reason = is_dark_or_menu_frame(rgb, row, sdir.name, src_idx)
            if skip:
                dropped[reason] += 1
                continue

            hp_r, mp_r = estimate_portrait_hp_mp(rgb, cfg)
            hp_vals.append(hp_r)
            mp_vals.append(mp_r)

            aux = list(row.get("aux", [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0]))
            while len(aux) < 9:
                aux.append(0.0)
            # Re-populate HP/MP from calibrated portrait arcs (if not occluded by overlay)
            if hp_r > 0.02:
                aux[0] = hp_r
            if mp_r > 0.02:
                aux[1] = mp_r
            aux[7] = round(prev_dx, 4)
            aux[8] = round(prev_dy, 4)

            prev_dx = float(row.get("joy_dx", 0.0))
            prev_dy = float(row.get("joy_dy", 0.0))
            joy_cls = int(row.get("joy_cls", 0))
            btns = [int(x) for x in row.get("btns", [0] * 7)][:7]
            is_dagger = bool(row.get("dagger", False))

            out_idx += 1
            clean_row = {
                "idx": out_idx,
                "ts": int(row["ts"]),
                "src_session": sdir.name,
                "joy_dx": round(prev_dx, 4),
                "joy_dy": round(prev_dy, 4),
                "joy_cls": joy_cls,
                "btns": btns,
                "aux": [round(float(v), 4) for v in aux[:9]],
                "state": "DUNGEON_COMBAT",
                "dagger": is_dagger,
                "weight": 2.0 if is_dagger else 1.0,
            }
            merged_rows.append(clean_row)
            frame_pairs.append((out_idx, fpath))
            joy_hist[joy_cls] += 1
            btn_totals += np.asarray(btns, dtype=int)

    output_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        actions_text = "\n".join(json.dumps(r) for r in merged_rows) + "\n"
        zf.writestr("actions.jsonl", actions_text.encode("utf-8"))
        for new_idx, src_path in frame_pairs:
            zf.write(src_path, arcname=f"frames/{new_idx:06d}.jpg")

    stats = {
        "sessions_merged": [s.name for s in sessions],
        "kept_frames": len(merged_rows),
        "dropped": dict(dropped),
        "moving_frames": sum(v for k, v in joy_hist.items() if k != 0),
        "idle_frames": joy_hist.get(0, 0),
        "joy_classes_covered": len([k for k in joy_hist if k != 0]),
        "button_totals": btn_totals.tolist(),
        "calibrated_hp_mean": round(float(np.mean(hp_vals)) if hp_vals else 0.0, 3),
        "calibrated_mp_mean": round(float(np.mean(mp_vals)) if mp_vals else 0.0, 3),
        "output_zip": str(output_zip),
        "output_mb": round(output_zip.stat().st_size / (1024 * 1024), 2),
    }
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean and merge recorded SKP sessions for Colab training")
    parser.add_argument("--datasets-dir", type=Path, default=Path("/storage/emulated/0/Documents/SKP_AI/datasets"))
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("/data/user/0/com.agy/files/.gemini/antigravity-app/scratch/skp-local-ai/configs/redmi_k30pro_default.json"),
    )
    parser.add_argument("--output-zip", type=Path, default=Path("/storage/emulated/0/Documents/SKP_AI/datasets/merged_skp_v1.zip"))
    args = parser.parse_args()

    stats = prepare_merged_dataset(args.datasets_dir, args.config, args.output_zip)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
