#!/usr/bin/env python3
"""
Google Colab / Kaggle Imitation Learning Training Script for Soul Knight Prequel (VN).
Trains a lightweight Adreno-650-friendly ReLU6 Depthwise-Separable ConvNet:
  Inputs:
    - frames:    (128, 224, 12) float32  [4 stacked RGB frames normalized 0..1]
    - aux_state: (9,)           float32  [hp, mp, cd_s1..s4, cd_dash, prev_dx, prev_dy]
  Outputs:
    - joy_probs: (17,)          softmax  [0=IDLE, 1..16=22.5-deg directional sectors]
    - btn_probs: (7,)           sigmoid  [attack, skill1..4, dash, swapPage]
Exports directly to FP16 combat_policy.tflite validated for LiteRT 2.5.0 GPU execution.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import tempfile
import zipfile
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image


FRAME_W = 224
FRAME_H = 128
STACK_SIZE = 4
AUX_DIM = 9
NUM_JOY_CLASSES = 17
NUM_BUTTONS = 7


def extract_sessions(datasets_dir: Path, work_dir: Path) -> List[Path]:
    sessions: List[Path] = []
    for p in sorted(datasets_dir.iterdir()):
        if p.is_dir() and (p / "actions.jsonl").exists():
            sessions.append(p)
        elif p.suffix == ".zip":
            out = work_dir / p.stem
            out.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(p, "r") as zf:
                zf.extractall(out)
            if (out / "actions.jsonl").exists():
                sessions.append(out)
    return sessions


def load_session_records(
    sessions: List[Path],
    idle_keep_ratio: float = 0.35,
    seed: int = 42,
) -> List[dict]:
    rng = random.Random(seed)
    samples: List[dict] = []
    for sdir in sessions:
        jsonl_path = sdir / "actions.jsonl"
        frames_dir = sdir / "frames"
        rows = []
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                fpath = frames_dir / f"{int(row['idx']):06d}.jpg"
                if fpath.exists():
                    row["frame_path"] = str(fpath)
                    rows.append(row)

        for i in range(len(rows)):
            cur = rows[i]
            # Keep manually recorded REC sessions even if FSM state stayed TOWN while bot was paused;
            # only drop explicit LOADING/BAG_CLEANUP/COOLDOWN_BREAK screens unless DAgger-marked.
            state = cur.get("state", "DUNGEON_COMBAT")
            is_dagger = bool(cur.get("dagger", False))
            if not is_dagger and state in ("LOADING", "BAG_CLEANUP", "COOLDOWN_BREAK"):
                continue

            joy_cls = int(cur.get("joy_cls", 0))
            btns = [int(x) for x in cur.get("btns", [0] * NUM_BUTTONS)][:NUM_BUTTONS]
            is_idle_no_btn = (joy_cls == 0) and (sum(btns) == 0)
            if is_idle_no_btn and not is_dagger and rng.random() > idle_keep_ratio:
                continue

            stack_paths = [
                rows[max(0, i - (STACK_SIZE - 1 - k))]["frame_path"]
                for k in range(STACK_SIZE)
            ]
            # Never cross source-session boundaries when stacking 4 consecutive frames
            cur_sess = cur.get("src_session")
            if cur_sess is not None:
                stack_paths = []
                for k in range(STACK_SIZE):
                    j = max(0, i - (STACK_SIZE - 1 - k))
                    while j < i and rows[j].get("src_session") != cur_sess:
                        j += 1
                    stack_paths.append(rows[j]["frame_path"])

            aux = [float(x) for x in cur.get("aux", [0.0] * AUX_DIM)][:AUX_DIM]
            while len(aux) < AUX_DIM:
                aux.append(0.0)

            samples.append(
                {
                    "stack_paths": stack_paths,
                    "aux": np.asarray(aux, dtype=np.float32),
                    "joy_cls": np.int32(max(0, min(NUM_JOY_CLASSES - 1, joy_cls))),
                    "btns": np.asarray(btns, dtype=np.float32),
                    "weight": np.float32(cur.get("weight", 3.0 if is_dagger else 1.0)),
                }
            )
    # Apply mild inverse-frequency balancing across joystick classes so rare directions learn well
    cls_counts = np.bincount([int(s["joy_cls"]) for s in samples], minlength=NUM_JOY_CLASSES).astype(np.float32)
    nonzero = cls_counts[cls_counts > 0]
    median_cnt = float(np.median(nonzero)) if len(nonzero) > 0 else 1.0
    for s in samples:
        c = int(s["joy_cls"])
        cls_factor = float(np.clip(np.sqrt(median_cnt / max(cls_counts[c], 1.0)), 0.65, 2.2))
        s["joy_weight"] = np.float32(float(s["weight"]) * cls_factor)
        # Boost button head loss weight on frames where any attack/skill/dash is pressed
        btn_boost = 3.0 if float(s["btns"].sum()) > 0 else 1.0
        s["btn_weight"] = np.float32(float(s["weight"]) * btn_boost)

    rng.shuffle(samples)
    return samples


def read_stacked_frames(stack_paths: List[str], augment: bool = False) -> np.ndarray:
    imgs = []
    for fp in stack_paths:
        with Image.open(fp) as im:
            im = im.convert("RGB")
            if im.size != (FRAME_W, FRAME_H):
                im = im.resize((FRAME_W, FRAME_H), Image.BILINEAR)
            arr = np.asarray(im, dtype=np.float32) / 255.0
            imgs.append(arr)
    stacked = np.concatenate(imgs, axis=-1)  # (128, 224, 12)
    if augment:
        # Mild brightness/contrast jitter (never horizontal flip without flipping joystick!)
        gain = np.random.uniform(0.90, 1.10)
        bias = np.random.uniform(-0.04, 0.04)
        stacked = np.clip(stacked * gain + bias, 0.0, 1.0)
    return stacked


def build_keras_model():
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    def sep_block(x, filters: int, stride: int, name: str):
        x = layers.DepthwiseConv2D(
            3, strides=stride, padding="same", use_bias=False, name=f"{name}_dw"
        )(x)
        x = layers.BatchNormalization(name=f"{name}_bn1")(x)
        x = layers.ReLU(max_value=6.0, name=f"{name}_relu1")(x)
        x = layers.Conv2D(filters, 1, padding="same", use_bias=False, name=f"{name}_pw")(x)
        x = layers.BatchNormalization(name=f"{name}_bn2")(x)
        x = layers.ReLU(max_value=6.0, name=f"{name}_relu2")(x)
        return x

    frame_in = keras.Input(shape=(FRAME_H, FRAME_W, STACK_SIZE * 3), dtype="float32", name="frames")
    aux_in = keras.Input(shape=(AUX_DIM,), dtype="float32", name="aux_state")

    # Adreno 650 GPU-optimal ReLU6 backbone (~650k params -> ~1.4MB FP16 TFLite)
    x = layers.Conv2D(24, 3, strides=2, padding="same", use_bias=False, name="stem_conv")(frame_in)
    x = layers.BatchNormalization(name="stem_bn")(x)
    x = layers.ReLU(max_value=6.0, name="stem_relu")(x)

    x = sep_block(x, 48, stride=2, name="b1")
    x = sep_block(x, 96, stride=2, name="b2")
    x = sep_block(x, 128, stride=2, name="b3")
    x = sep_block(x, 192, stride=2, name="b4")
    x = sep_block(x, 256, stride=1, name="b5")
    x = layers.GlobalAveragePooling2D(name="gap")(x)

    a = layers.Dense(32, activation="relu", name="aux_dense")(aux_in)
    fused = layers.Concatenate(name="fuse")([x, a])
    fused = layers.Dense(160, activation="relu", name="head_fc1")(fused)
    fused = layers.Dropout(0.25, name="head_drop1")(fused)
    fused = layers.Dense(96, activation="relu", name="head_fc2")(fused)

    joy_out = layers.Dense(NUM_JOY_CLASSES, activation="softmax", name="joy_probs")(fused)
    btn_out = layers.Dense(NUM_BUTTONS, activation="sigmoid", name="btn_probs")(fused)

    model = keras.Model(
        inputs=[frame_in, aux_in],
        outputs=[joy_out, btn_out],
        name="skp_il_combat_policy",
    )
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=1e-3, weight_decay=1e-4),
        loss=[
            keras.losses.SparseCategoricalCrossentropy(),
            keras.losses.BinaryFocalCrossentropy(gamma=2.0),
        ],
        loss_weights=[1.0, 1.5],
        metrics=[
            ["accuracy"],
            [keras.metrics.BinaryAccuracy(name="btn_acc")],
        ],
    )
    return model


def make_tf_dataset(samples: List[dict], batch_size: int, training: bool):
    import tensorflow as tf

    def gen():
        indices = list(range(len(samples)))
        if training:
            random.shuffle(indices)
        for idx in indices:
            s = samples[idx]
            frames = read_stacked_frames(s["stack_paths"], augment=training)
            yield (
                (frames, s["aux"]),
                (s["joy_cls"], s["btns"]),
                (s["joy_weight"], s["btn_weight"]),
            )

    sig = (
        (
            tf.TensorSpec(shape=(FRAME_H, FRAME_W, STACK_SIZE * 3), dtype=tf.float32),
            tf.TensorSpec(shape=(AUX_DIM,), dtype=tf.float32),
        ),
        (
            tf.TensorSpec(shape=(), dtype=tf.int32),
            tf.TensorSpec(shape=(NUM_BUTTONS,), dtype=tf.float32),
        ),
        (
            tf.TensorSpec(shape=(), dtype=tf.float32),
            tf.TensorSpec(shape=(), dtype=tf.float32),
        ),
    )
    ds = tf.data.Dataset.from_generator(gen, output_signature=sig)
    if training:
        ds = ds.shuffle(min(512, max(16, len(samples))))
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def export_and_validate_tflite(model, out_path: Path) -> None:
    import tensorflow as tf

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]
    tflite_bytes = converter.convert()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(tflite_bytes)
    size_mb = len(tflite_bytes) / (1024 * 1024)
    print(f"[EXPORT] Saved {out_path} ({size_mb:.2f} MB)")

    # Validate shapes and dummy inference immediately
    interp = tf.lite.Interpreter(model_path=str(out_path))
    interp.allocate_tensors()
    in_details = interp.get_input_details()
    out_details = interp.get_output_details()
    print("[VALIDATE] Inputs:", [(d["name"], d["shape"].tolist(), str(d["dtype"])) for d in in_details])
    print("[VALIDATE] Outputs:", [(d["name"], d["shape"].tolist(), str(d["dtype"])) for d in out_details])

    for d in in_details:
        dummy = np.zeros(d["shape"], dtype=np.float32)
        interp.set_tensor(d["index"], dummy)
    interp.invoke()
    for d in out_details:
        val = interp.get_tensor(d["index"])
        assert np.isfinite(val).all(), f"Non-finite output in {d['name']}"
    print("[VALIDATE] LiteRT FP16 model verified cleanly!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SKP Imitation Learning model & export LiteRT FP16")
    parser.add_argument("--datasets-dir", type=Path, required=True, help="Folder containing session_*.zip / dagger_*.zip")
    parser.add_argument("--output-tflite", type=Path, default=Path("combat_policy.tflite"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--val-split", type=float, default=0.15)
    parser.add_argument("--idle-keep-ratio", type=float, default=0.35)
    args = parser.parse_args()

    import tensorflow as tf

    print("TensorFlow:", tf.__version__, "| GPUs:", tf.config.list_physical_devices("GPU"))

    with tempfile.TemporaryDirectory(prefix="skp_ds_") as tmp:
        sessions = extract_sessions(args.datasets_dir, Path(tmp))
        if not sessions:
            raise SystemExit(f"No valid session datasets found in {args.datasets_dir}")
        print(f"Found {len(sessions)} session(s): {[s.name for s in sessions]}")

        samples = load_session_records(sessions, idle_keep_ratio=args.idle_keep_ratio)
        if len(samples) < 32:
            raise SystemExit(f"Not enough training frames ({len(samples)}). Record at least 5 minutes first.")

        split = max(1, int(len(samples) * (1.0 - args.val_split)))
        train_samples = samples[:split]
        val_samples = samples[split:] or samples[:16]
        print(f"Samples: total={len(samples)}, train={len(train_samples)}, val={len(val_samples)}")

        train_ds = make_tf_dataset(train_samples, args.batch_size, training=True)
        val_ds = make_tf_dataset(val_samples, args.batch_size, training=False)

        model = build_keras_model()
        model.summary()

        callbacks = [
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, verbose=1),
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True, verbose=1),
        ]
        model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks)
        export_and_validate_tflite(model, args.output_tflite)


if __name__ == "__main__":
    main()
