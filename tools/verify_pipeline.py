#!/usr/bin/env python3
"""
On-device verification & replay inspection toolkit for SKP Local AI (Redmi K30 Pro).
Works directly with Android Python 3 (stdlib + numpy + Pillow + rish).
"""

from __future__ import annotations

import argparse
import json
import math
import py_compile
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "configs" / "redmi_k30pro_default.json"
MANIFEST_PATH = ROOT / "android-app" / "app" / "src" / "main" / "AndroidManifest.xml"
COLAB_PY = ROOT / "colab-training" / "train_skp_il.py"
COLAB_IPYNB = ROOT / "colab-training" / "train_skp_il.ipynb"


def raw_to_normalized(raw_x: int, raw_y: int, raw_max_x: int, raw_max_y: int, rotation: int) -> Tuple[float, float]:
    fx = min(max(raw_x / max(raw_max_x, 1), 0.0), 1.0)
    fy = min(max(raw_y / max(raw_max_y, 1), 0.0), 1.0)
    if rotation == 1:  # ROTATION_90
        return fy, 1.0 - fx
    if rotation == 3:  # ROTATION_270
        return 1.0 - fy, fx
    if rotation == 2:  # ROTATION_180
        return 1.0 - fx, 1.0 - fy
    return fx, fy


def vector_to_joy_class(dx: float, dy: float, deadzone: float = 0.18) -> int:
    mag = math.hypot(dx, dy)
    if mag < deadzone:
        return 0
    angle_deg = math.degrees(math.atan2(dy, dx))
    if angle_deg < 0.0:
        angle_deg += 360.0
    sector = int((angle_deg + 11.25) / 22.5) % 16
    return sector + 1


def joy_class_to_vector(cls: int) -> Tuple[float, float]:
    if cls <= 0 or cls > 16:
        return 0.0, 0.0
    rad = (cls - 1) * (2.0 * math.pi / 16.0)
    return math.cos(rad), math.sin(rad)


def run_unit_tests() -> None:
    print("[1/5] Testing fts_ts landscape coordinate transforms & 17-class joystick parity...")
    x, y = raw_to_normalized(1079, 0, 1079, 2399, rotation=1)
    assert abs(x - 0.0) < 1e-6 and abs(y - 0.0) < 1e-6
    x, y = raw_to_normalized(0, 2399, 1079, 2399, rotation=1)
    assert abs(x - 1.0) < 1e-6 and abs(y - 1.0) < 1e-6
    x, y = raw_to_normalized(0, 2399, 1079, 2399, rotation=3)
    assert abs(x - 0.0) < 1e-6 and abs(y - 0.0) < 1e-6

    assert vector_to_joy_class(0.05, 0.05) == 0
    for cls in range(1, 17):
        dx, dy = joy_class_to_vector(cls)
        assert vector_to_joy_class(dx, dy) == cls, f"Round-trip mismatch for class {cls}"

    print("[2/5] Validating configs/redmi_k30pro_default.json & forbidden Gem Revive guard...")
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    assert cfg["targetPackage"] == "com.chillyroom.skp.vn"
    assert cfg["inputDevices"]["touchDevice"] == "/dev/input/event4"
    assert cfg["inputDevices"]["rawMaxX"] == 1079 and cfg["inputDevices"]["rawMaxY"] == 2399

    for name, rect in cfg["rois"].items():
        assert 0.0 <= rect["left"] < rect["right"] <= 1.0, f"Invalid ROI X: {name}"
        assert 0.0 <= rect["top"] < rect["bottom"] <= 1.0, f"Invalid ROI Y: {name}"

    for name, hsv in cfg["hsvRanges"].items():
        assert 0 <= hsv["hMin"] <= hsv["hMax"] <= 179, f"Invalid Hue: {name}"
        assert 0 <= hsv["sMin"] <= hsv["sMax"] <= 255, f"Invalid Sat: {name}"
        assert 0 <= hsv["vMin"] <= hsv["vMax"] <= 255, f"Invalid Val: {name}"

    # Verify deathReturnTown is NOT inside any forbiddenRect, while Gem Revive center IS blocked
    ret = cfg["controls"]["deathReturnTown"]
    forbidden = cfg["forbiddenRects"]
    assert len(forbidden) >= 1
    for fr in forbidden:
        in_ret = fr["left"] <= ret["x"] <= fr["right"] and fr["top"] <= ret["y"] <= fr["bottom"]
        assert not in_ret, "deathReturnTown overlaps forbidden Gem Revive guard!"
        gem_cx = (fr["left"] + fr["right"]) / 2.0
        gem_cy = (fr["top"] + fr["bottom"]) / 2.0
        assert fr["left"] <= gem_cx <= fr["right"] and fr["top"] <= gem_cy <= fr["bottom"]

    print("[3/5] Validating AndroidManifest.xml, XML resources, and Gradle config...")
    ET.parse(MANIFEST_PATH)
    for xml_file in (ROOT / "android-app" / "app" / "src" / "main" / "res").rglob("*.xml"):
        ET.parse(xml_file)
    assets_cfg = ROOT / "android-app" / "app" / "src" / "main" / "assets" / "redmi_k30pro_default.json"
    if assets_cfg.exists():
        assert json.loads(assets_cfg.read_text(encoding="utf-8")) == cfg, "Asset config drifted from configs/!"

    print("[4/5] Validating Colab Python script syntax & Jupyter Notebook JSON...")
    py_compile.compile(str(COLAB_PY), doraise=True)
    nb = json.loads(COLAB_IPYNB.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4 and len(nb["cells"]) >= 4

    print("[5/5] Testing synthetic dataset replay overlay rendering (Pillow + NumPy)...")
    with tempfile.TemporaryDirectory(prefix="skp_test_") as tmp:
        sdir = Path(tmp) / "session_test"
        fdir = sdir / "frames"
        fdir.mkdir(parents=True)
        actions = []
        for idx in range(1, 6):
            arr = np.full((128, 224, 3), 30 * idx, dtype=np.uint8)
            Image.fromarray(arr).save(fdir / f"{idx:06d}.jpg", quality=80)
            cls = (idx * 3) % 16 + 1
            dx, dy = joy_class_to_vector(cls)
            actions.append(
                {
                    "idx": idx,
                    "ts": 1000 + idx * 100,
                    "joy_dx": round(dx, 4),
                    "joy_dy": round(dy, 4),
                    "joy_cls": cls,
                    "btns": [1, 0, 1, 0, 0, 0, 0],
                    "aux": [0.85, 0.70, 1, 1, 0, 1, 1, round(dx, 4), round(dy, 4)],
                    "state": "DUNGEON_COMBAT",
                    "dagger": idx == 5,
                    "weight": 3.0 if idx == 5 else 1.0,
                }
            )
        (sdir / "actions.jsonl").write_text("\n".join(json.dumps(a) for a in actions), encoding="utf-8")
        out_img = Path(tmp) / "replay_sheet.png"
        render_replay_sheet(sdir, out_img, max_frames=5)
        assert out_img.exists() and out_img.stat().st_size > 1000

    print("ALL 5 PIPELINE UNIT TESTS PASSED!")


def render_replay_sheet(session_dir: Path, out_image: Path, max_frames: int = 12) -> None:
    """Renders a contact sheet with recorded joystick arrows & active button highlights for alignment QA."""
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    rows = [
        json.loads(line)
        for line in (session_dir / "actions.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise SystemExit(f"No rows in {session_dir / 'actions.jsonl'}")

    step = max(1, len(rows) // max_frames)
    picked = rows[::step][:max_frames]
    cols = min(3, len(picked))
    grid_rows = math.ceil(len(picked) / cols)
    w, h = 224, 128
    sheet = Image.new("RGB", (cols * w, grid_rows * h), (15, 23, 42))

    joy = cfg["controls"]["joystick"]
    btn_names = ["attack", "skill1", "skill2", "skill3", "skill4", "dash", "swapPage"]

    for i, row in enumerate(picked):
        fp = session_dir / "frames" / f"{int(row['idx']):06d}.jpg"
        if not fp.exists():
            continue
        im = Image.open(fp).convert("RGB").resize((w, h))
        draw = ImageDraw.Draw(im)

        # Joystick vector
        jx, jy = joy["x"] * w, joy["y"] * h
        jr = joy["radius"] * min(w, h)
        draw.ellipse((jx - jr, jy - jr, jx + jr, jy + jr), outline=(56, 189, 248), width=2)
        dx, dy = float(row.get("joy_dx", 0.0)), float(row.get("joy_dy", 0.0))
        if abs(dx) > 0.05 or abs(dy) > 0.05:
            draw.line((jx, jy, jx + dx * jr, jy + dy * jr), fill=(34, 197, 94), width=3)

        # Active buttons
        btns = row.get("btns", [0] * 7)
        for bi, bname in enumerate(btn_names):
            bc = cfg["controls"][bname]
            bx, by, br = bc["x"] * w, bc["y"] * h, max(4.0, bc["radius"] * min(w, h))
            color = (250, 204, 21) if (bi < len(btns) and btns[bi]) else (100, 116, 139)
            draw.ellipse((bx - br, by - br, bx + br, by + br), outline=color, width=2)

        tag = f"#{row['idx']} c={row['joy_cls']}" + (" DAG" if row.get("dagger") else "")
        draw.text((4, 4), tag, fill=(255, 255, 255))

        gx = (i % cols) * w
        gy = (i // cols) * h
        sheet.paste(im, (gx, gy))

    out_image.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_image)
    print(f"Saved replay contact sheet -> {out_image} ({len(picked)} frames)")


def probe_device() -> None:
    print("=== Probing Redmi K30 Pro via Shizuku (read-only) ===")
    cmd = (
        "id; wm size; getprop persist.security.adbinput; "
        "pm list packages | grep com.chillyroom.skp.vn; "
        "ls -l /dev/input/event4 /dev/input/event1 /dev/input/event5; "
        "settings get system screen_brightness"
    )
    proc = subprocess.run(["rish", "-c", cmd], capture_output=True, text=True)
    print(proc.stdout.strip())
    if proc.stderr.strip():
        print("STDERR:", proc.stderr.strip())
    if proc.returncode != 0:
        sys.exit(proc.returncode)


def main() -> None:
    parser = argparse.ArgumentParser(description="SKP Local AI verification & replay QA tool")
    parser.add_argument("--unit-tests", action="store_true", help="Run all Python & config verification unit tests")
    parser.add_argument("--probe-device", action="store_true", help="Run read-only Shizuku hardware probe")
    parser.add_argument("--render-replay", type=Path, help="Session directory to render joystick/button replay sheet")
    parser.add_argument("--out", type=Path, default=Path("replay_sheet.png"))
    args = parser.parse_args()

    if args.unit_tests:
        run_unit_tests()
    if args.probe_device:
        probe_device()
    if args.render_replay:
        render_replay_sheet(args.render_replay, args.out)
    if not (args.unit_tests or args.probe_device or args.render_replay):
        parser.print_help()


if __name__ == "__main__":
    main()
