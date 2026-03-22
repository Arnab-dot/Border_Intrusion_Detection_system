# ================================================================
#  DEFENSE PROJECT — Audio Threat Classifier  (LOCAL VERSION)
#  Adapted for AMD Ryzen 7535HS (CPU-optimised, no CUDA needed)
#
#  SMART CACHING:
#    • If the trained model bundle already exists → SKIPS training.
#    • If preprocessed features already exist   → SKIPS preprocessing.
#    • Run with --retrain to force a fresh training run.
#    • Run with --predict to run inference only (no training).
#
#  USAGE:
#    pip install tensorflow scikit-learn matplotlib seaborn pandas numpy
#    python defense_audio_classifier_local.py
#    python defense_audio_classifier_local.py --retrain
#    python defense_audio_classifier_local.py --predict
#    python defense_audio_classifier_local.py --csv path/to/data.csv
#
#  CLASSES:
#    gun_shot         THREAT   — impulsive, 140-165 dB, 2-4 kHz peak
#    drone            THREAT   — tonal, rotor harmonics, 200-400 Hz fund
#    human_voice      HUMAN    — formants, 85-255 Hz fundamental
#    footsteps        HUMAN    — low-freq impact transients, 50-600 Hz
#    background_noise ENVIRON  — rain, wind, traffic, AC, silence
# ================================================================

import os
import sys
import json
import zipfile
import pathlib
import warnings
import datetime
import random
import argparse
import numpy  as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf

from collections  import Counter
from sklearn.model_selection    import train_test_split
from sklearn.preprocessing      import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics            import classification_report, confusion_matrix
from tensorflow.keras           import layers, models, callbacks
from tensorflow.keras.utils     import to_categorical

warnings.filterwarnings("ignore")

# ── Reproducibility ────────────────────────────────────────────
SEED = 42
np.random.seed(SEED); random.seed(SEED); tf.random.set_seed(SEED)

# ── Paths ──────────────────────────────────────────────────────
ROOT         = pathlib.Path(__file__).parent.resolve()
OUTPUT_DIR   = ROOT / "defense_output"
OUTPUT_DIR.mkdir(exist_ok=True)

# All cached artefacts live here — delete this folder to start fresh
MODEL_PATH          = OUTPUT_DIR / "defense_classifier.keras"
SCALER_MEAN_PATH    = OUTPUT_DIR / "scaler_mean.npy"
SCALER_SCALE_PATH   = OUTPUT_DIR / "scaler_scale.npy"
FEATURE_COLS_PATH   = OUTPUT_DIR / "feature_cols.json"
LABEL_MAP_PATH      = OUTPUT_DIR / "label_map.json"
PREPROCESSED_PATH   = OUTPUT_DIR / "preprocessed.npz"   # X, y cached
BUNDLE_PATH         = OUTPUT_DIR / "defense_model_bundle.zip"
CURVES_PATH         = OUTPUT_DIR / "training_curves.png"
CM_PATH             = OUTPUT_DIR / "confusion_matrix.png"

DEFAULT_CSV = ROOT / "defense_audio_synthetic_dataset.csv"

# ── Class definitions ──────────────────────────────────────────
ALL_CLASSES = {
    0: "gun_shot",
    1: "drone",
    2: "human_voice",
    3: "footsteps",
    4: "background_noise",
}
NUM_CLASSES = len(ALL_CLASSES)
NAME2ID     = {v: k for k, v in ALL_CLASSES.items()}

CATEGORY_MAP = {
    "gun_shot":         "THREAT   — Gunshot",
    "drone":            "THREAT   — Drone",
    "human_voice":      "HUMAN    — Voice",
    "footsteps":        "HUMAN    — Footsteps",
    "background_noise": "ENVIRON  — Background",
}

DROP_COLS = ["subtype"]


# ================================================================
#  CPU OPTIMISATION FOR RYZEN 7535HS
#  The 7535HS has 8 cores / 16 threads (Zen 3+).
#  TensorFlow's intra_op threads do per-op parallelism;
#  inter_op threads parallelise independent graph ops.
#  8 / 8 is a balanced split for a desktop workload.
# ================================================================
def configure_cpu():
    physical_cpus = tf.config.list_physical_devices("CPU")
    # Expose 8 virtual devices from the single physical CPU
    # so TF can schedule ops across all cores efficiently.
    try:
        tf.config.set_logical_device_configuration(
            physical_cpus[0],
            [tf.config.LogicalDeviceConfiguration()] * 1,
        )
    except Exception:
        pass

    # Use all available cores
    cpu_count = os.cpu_count() or 8
    tf.config.threading.set_intra_op_parallelism_threads(cpu_count)
    tf.config.threading.set_inter_op_parallelism_threads(max(2, cpu_count // 4))

    # Enable oneDNN (MKL) optimisations — on by default in modern TF,
    # but making it explicit.  Set the env var BEFORE importing TF
    # (too late here, but harmless to document).
    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", str(cpu_count))

    gpus = tf.config.list_physical_devices("GPU")
    print(f"[HW]  CPU cores visible to TF : {cpu_count}")
    print(f"[HW]  GPU devices             : {gpus if gpus else 'none (CPU-only mode)'}")
    print(f"[HW]  TensorFlow version       : {tf.__version__}")


# ================================================================
#  FEATURE ENGINEERING  (identical logic to original Cell 5)
#  Returns X_raw (float32 ndarray), y (int32 ndarray), feature cols.
#  Results are cached to PREPROCESSED_PATH to skip next time.
# ================================================================
def load_and_preprocess(csv_path: pathlib.Path, force: bool = False):
    """
    Loads CSV, engineers features, returns (X_raw, y, FEATURE_COLS).
    Uses a .npz cache so the heavy pandas work is skipped on re-runs.
    """
    if not force and PREPROCESSED_PATH.exists() and FEATURE_COLS_PATH.exists():
        print(f"[CACHE] Loading preprocessed features from {PREPROCESSED_PATH}")
        data = np.load(PREPROCESSED_PATH)
        with open(FEATURE_COLS_PATH) as f:
            feature_cols = json.load(f)
        return data["X"].astype(np.float32), data["y"].astype(np.int32), feature_cols

    print(f"[DATA] Reading CSV: {csv_path}")
    df = pd.read_csv(csv_path, index_col="sample_id")

    print(f"       Shape  : {df.shape}")
    print(f"       Labels : {df['label'].unique().tolist()}")
    print(f"\n       Class distribution:\n{df['label'].value_counts().to_string()}\n")

    df_feat = df.drop(columns=DROP_COLS, errors="ignore")
    df_feat = pd.get_dummies(df_feat, columns=["environment"], dtype=float)

    y_names = df_feat["label"].values
    df_feat = df_feat.drop(columns=["label"])
    df_feat = df_feat.fillna(df_feat.median(numeric_only=True))

    assert df_feat.isnull().sum().sum() == 0, "NaN after imputation — check your CSV"

    feature_cols = df_feat.columns.tolist()
    X_raw = df_feat.values.astype(np.float32)
    y     = np.array([NAME2ID[n] for n in y_names], dtype=np.int32)

    # Cache to disk
    np.savez(PREPROCESSED_PATH, X=X_raw, y=y)
    with open(FEATURE_COLS_PATH, "w") as f:
        json.dump(feature_cols, f)

    print(f"[DATA] Feature matrix: {X_raw.shape}  ({len(feature_cols)} features)")
    print(f"[DATA] Preprocessed features cached → {PREPROCESSED_PATH}\n")
    return X_raw, y, feature_cols


# ================================================================
#  SCALING + TRAIN / VAL / TEST SPLIT
# ================================================================
def prepare_splits(X_raw, y):
    scaler = StandardScaler()
    X      = scaler.fit_transform(X_raw)

    # Persist scaler so inference uses identical normalisation
    np.save(SCALER_MEAN_PATH,  scaler.mean_)
    np.save(SCALER_SCALE_PATH, scaler.scale_)

    Y = to_categorical(y, num_classes=NUM_CLASSES)

    X_tr, X_te, Y_tr, Y_te, y_tr, y_te = train_test_split(
        X, Y, y, test_size=0.15, random_state=SEED, stratify=y)
    X_tr, X_val, Y_tr, Y_val = train_test_split(
        X_tr, Y_tr, test_size=0.15, random_state=SEED)

    print(f"[SPLIT] Train {X_tr.shape[0]} | Val {X_val.shape[0]} | Test {X_te.shape[0]}")
    print(f"[SPLIT] Input dim : {X_tr.shape[1]}")

    # Class weights — threat classes boosted (same as original)
    classes_arr  = np.array(sorted(np.unique(y_tr)))
    weights_arr  = compute_class_weight("balanced", classes=classes_arr, y=y_tr)
    class_weights = {i: 1.0 for i in range(NUM_CLASSES)}
    for c, w in zip(classes_arr, weights_arr):
        class_weights[int(c)] = float(w)
    class_weights[NAME2ID["gun_shot"]] *= 2.0
    class_weights[NAME2ID["drone"]]    *= 1.5

    print("\n[SPLIT] Class weights (threat boosted):")
    for cid, w in sorted(class_weights.items()):
        print(f"         {ALL_CLASSES[cid]:20s}: {w:.3f}")

    return X_tr, X_val, X_te, Y_tr, Y_val, Y_te, y_te, class_weights


# ================================================================
#  MODEL  (identical architecture to the original Cell 7)
# ================================================================
def build_model(input_dim: int, n_cls: int = NUM_CLASSES):
    inp = layers.Input(shape=(input_dim,), name="acoustic_features")
    x   = layers.Dense(512, activation="relu")(inp)
    x   = layers.BatchNormalization()(x)
    x   = layers.Dropout(0.35)(x)
    x   = layers.Dense(256, activation="relu")(x)
    x   = layers.BatchNormalization()(x)
    x   = layers.Dropout(0.30)(x)
    x   = layers.Dense(128, activation="relu")(x)
    x   = layers.BatchNormalization()(x)
    x   = layers.Dropout(0.25)(x)
    x   = layers.Dense(64, activation="relu")(x)
    x   = layers.Dropout(0.20)(x)
    out = layers.Dense(n_cls, activation="softmax", name="class_probs")(x)
    return models.Model(inp, out, name="DefenseAudioClassifier")


# ================================================================
#  TRAINING  (Cell 8 logic)
# ================================================================
def train(X_tr, X_val, Y_tr, Y_val, class_weights):
    model = build_model(X_tr.shape[1])
    model.summary()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    cbs = [
        callbacks.ModelCheckpoint(
            str(MODEL_PATH), save_best_only=True,
            monitor="val_accuracy", verbose=1),
        callbacks.EarlyStopping(
            monitor="val_accuracy", patience=20,
            restore_best_weights=True, verbose=1),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5,
            patience=6, min_lr=1e-7, verbose=1),
    ]

    history = model.fit(
        X_tr, Y_tr,
        validation_data=(X_val, Y_val),
        epochs=150,
        batch_size=128,          # good for CPU SIMD batching
        class_weight=class_weights,
        callbacks=cbs,
        verbose=1,
    )

    print(f"\n[TRAIN] Done. Best model saved → {MODEL_PATH}")
    return history


# ================================================================
#  EVALUATION + PLOTS  (Cell 9 logic)
# ================================================================
def evaluate(history, X_te, Y_te, y_te):
    # Training curves
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(history.history["accuracy"],     label="Train")
    axes[0].plot(history.history["val_accuracy"], label="Val")
    axes[0].set_title("Accuracy"); axes[0].legend()
    axes[1].plot(history.history["loss"],         label="Train")
    axes[1].plot(history.history["val_loss"],     label="Val")
    axes[1].set_title("Loss"); axes[1].legend()
    plt.tight_layout()
    plt.savefig(str(CURVES_PATH), dpi=150)
    plt.show()
    print(f"[EVAL] Curves saved → {CURVES_PATH}")

    best      = tf.keras.models.load_model(str(MODEL_PATH))
    loss, acc = best.evaluate(X_te, Y_te, verbose=0)
    print(f"\n[EVAL] Test Accuracy : {acc * 100:.2f}%")
    print(f"[EVAL] Test Loss     : {loss:.4f}")

    y_pred = np.argmax(best.predict(X_te, verbose=0), axis=1)
    y_true = np.argmax(Y_te, axis=1)
    cnames = [ALL_CLASSES[i] for i in range(NUM_CLASSES)]

    print("\n[EVAL] Classification Report:")
    print(classification_report(y_true, y_pred, target_names=cnames))

    print("[EVAL] Per-class accuracy:")
    for lid in range(NUM_CLASSES):
        idx     = np.where(y_true == lid)[0]
        correct = np.sum(y_pred[idx] == lid)
        pct     = 100 * correct / max(len(idx), 1)
        wrong   = Counter(y_pred[idx][y_pred[idx] != lid].tolist())
        confused = [(ALL_CLASSES[k], v) for k, v in wrong.most_common(2)]
        flag     = " <-- WEAK" if pct < 85 else ""
        print(f"  {ALL_CLASSES[lid]:20s}: {pct:.0f}%  ({correct}/{len(idx)}){flag}")
        if confused:
            print(f"    confused with: {confused}")

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=cnames, yticklabels=cnames)
    plt.title("Confusion Matrix — Test Set")
    plt.ylabel("True"); plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(str(CM_PATH), dpi=150)
    plt.show()
    print(f"[EVAL] Confusion matrix saved → {CM_PATH}")

    # Feature importance (permutation)
    with open(FEATURE_COLS_PATH) as f:
        feature_cols = json.load(f)

    print("\n[EVAL] Top 10 most important features (permutation method):")
    importances = {}
    for i, col in enumerate(feature_cols):
        X_perm       = X_te.copy()
        X_perm[:, i] = np.random.permutation(X_perm[:, i])
        _, perm_acc  = best.evaluate(X_perm, Y_te, verbose=0)
        importances[col] = acc - perm_acc

    top10 = sorted(importances.items(), key=lambda x: x[1], reverse=True)[:10]
    for feat, drop in top10:
        bar = "█" * max(1, int(drop * 500))
        print(f"  {feat:30s} {bar:30s}  drop={drop*100:.2f}%")

    return best


# ================================================================
#  INFERENCE HELPERS  (Cell 10 logic)
# ================================================================
def load_inference_bundle():
    """Load model + scaler + feature list from disk (cached artefacts)."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"No trained model found at {MODEL_PATH}. "
            "Run without --predict first to train.")

    model        = tf.keras.models.load_model(str(MODEL_PATH))
    scaler_mean  = np.load(str(SCALER_MEAN_PATH))
    scaler_scale = np.load(str(SCALER_SCALE_PATH))
    with open(FEATURE_COLS_PATH) as f:
        feature_cols = json.load(f)
    with open(LABEL_MAP_PATH) as f:
        label_map = {int(k): v for k, v in json.load(f).items()}

    print(f"[INF]  Model loaded. Expects {len(feature_cols)} features.")
    return model, scaler_mean, scaler_scale, feature_cols, label_map


def predict_features(feature_dict, model, scaler_mean, scaler_scale, feature_cols):
    vec = np.array(
        [float(feature_dict.get(col, 0.0)) for col in feature_cols],
        dtype=np.float32,
    )
    vec_scaled = (vec - scaler_mean) / scaler_scale
    probs      = model.predict(vec_scaled[np.newaxis, :], verbose=0)[0]

    class_probs = {
        ALL_CLASSES[i]: round(float(probs[i]) * 100, 2)
        for i in range(NUM_CLASSES)
    }
    top  = max(class_probs, key=class_probs.get)
    topk = sorted(class_probs.items(), key=lambda x: x[1], reverse=True)

    return {
        "top_prediction": top,
        "category":       CATEGORY_MAP.get(top, top),
        "confidence_pct": class_probs[top],
        "all_classes":    class_probs,
        "top_k": [
            {"class": c, "category": CATEGORY_MAP.get(c, c), "confidence_pct": p}
            for c, p in topk
        ],
    }


def predict_row(df_row, model, scaler_mean, scaler_scale, feature_cols):
    row = df_row.copy()
    for col in DROP_COLS:
        row = row.drop(col, errors="ignore")
    row = row.drop("label", errors="ignore")

    env_val  = row.pop("environment") if "environment" in row.index else None
    env_cols = [c for c in feature_cols if c.startswith("environment_")]
    env_dict = {c: 0.0 for c in env_cols}
    if env_val is not None:
        key = f"environment_{env_val}"
        if key in env_dict:
            env_dict[key] = 1.0

    feat_dict = row.to_dict()
    feat_dict.update(env_dict)
    return predict_features(feat_dict, model, scaler_mean, scaler_scale, feature_cols)


def show_result(result, title=""):
    if "error" in result:
        print("ERROR:", result["error"]); return
    print(f"\n{'=' * 58}")
    if title:
        print(f"  Sample : {title}")
    print(f"  TOP    : {result['top_prediction']}")
    print(f"  CAT    : {result['category']}")
    print(f"  CONF   : {result['confidence_pct']:.1f}%")
    print(f"{'─' * 58}")
    for item in result["top_k"]:
        bar = "█" * int(item["confidence_pct"] / 4)
        print(f"  {item['class']:20s} {bar:25s} {item['confidence_pct']:5.1f}%")
    print(f"{'=' * 58}\n")


# ================================================================
#  SELF-TEST  (Cell 11: 3 random samples per class from CSV)
# ================================================================
def self_test(csv_path, model, scaler_mean, scaler_scale, feature_cols):
    print("\n[TEST] 3 random samples per class from the dataset:\n")
    df_test = pd.read_csv(csv_path, index_col="sample_id")

    for class_name in ALL_CLASSES.values():
        sub = df_test[df_test["label"] == class_name]
        if len(sub) == 0:
            print(f"── {class_name} — NO SAMPLES FOUND ──"); continue
        samples = sub.sample(min(3, len(sub)), random_state=SEED)
        print(f"── {class_name} ──")
        for idx, row in samples.iterrows():
            result  = predict_row(row, model, scaler_mean, scaler_scale, feature_cols)
            correct = "✓" if result["top_prediction"] == class_name else "✗ WRONG"
            print(f"  Sample {idx:5d}  "
                  f"pred={result['top_prediction']:20s} "
                  f"conf={result['confidence_pct']:5.1f}%  {correct}")
        print()


# ================================================================
#  MANUAL EXAMPLES  (Cell 12)
# ================================================================
def run_manual_examples(model, scaler_mean, scaler_scale, feature_cols):
    env_base = {
        "environment_outdoor_open":  1.0,
        "environment_outdoor_urban": 0.0,
        "environment_indoor":        0.0,
        "environment_forest":        0.0,
        "environment_coastal":       0.0,
    }

    gunshot_example = {
        "attack_time_ms": 2.0, "decay_time_ms": 350.0, "distance_m": 50.0,
        "duration_ms": 120.0, "freq_bandwidth_hz": 5500.0,
        "freq_centroid_hz": 2800.0, "fundamental_hz": 300.0,
        "harmonic_ratio": 0.05, "high_energy_ratio": 0.30,
        "impulse_ratio": 0.92, "low_energy_ratio": 0.10,
        "mfcc_1": -155.0, "mfcc_2": 60.0, "mfcc_3": 5.0,
        "mfcc_4": 2.0, "mfcc_5": 1.0, "mid_energy_ratio": 0.60,
        "num_rotors": 0.0, "peak_frequency_hz": 3200.0,
        "reverb_rt60_ms": 200.0, "rpm": 0.0, "snr_db": 30.0,
        "spectral_rolloff_hz": 6000.0, "spl_db": 155.0,
        "steps_per_minute": 0.0, "zero_crossing_rate": 0.50,
        "formant_f1_hz": 0.0, "formant_f2_hz": 0.0, **env_base,
    }

    drone_example = {
        "attack_time_ms": 800.0, "decay_time_ms": 2000.0, "distance_m": 80.0,
        "duration_ms": 5000.0, "freq_bandwidth_hz": 1200.0,
        "freq_centroid_hz": 600.0, "fundamental_hz": 233.0,
        "harmonic_ratio": 0.75, "high_energy_ratio": 0.10,
        "impulse_ratio": 0.04, "low_energy_ratio": 0.45,
        "mfcc_1": -50.0, "mfcc_2": 10.0, "mfcc_3": 5.0,
        "mfcc_4": 2.0, "mfcc_5": 1.0, "mid_energy_ratio": 0.45,
        "num_rotors": 4.0, "peak_frequency_hz": 466.0,
        "reverb_rt60_ms": 80.0, "rpm": 7000.0, "snr_db": 20.0,
        "spectral_rolloff_hz": 1800.0, "spl_db": 62.0,
        "steps_per_minute": 0.0, "zero_crossing_rate": 0.12,
        "formant_f1_hz": 0.0, "formant_f2_hz": 0.0, **env_base,
    }

    print("\n[DEMO] Manual prediction — Gunshot example:")
    show_result(predict_features(gunshot_example, model, scaler_mean,
                                 scaler_scale, feature_cols),
                title="gunshot_example")

    print("[DEMO] Manual prediction — Drone example:")
    show_result(predict_features(drone_example, model, scaler_mean,
                                 scaler_scale, feature_cols),
                title="drone_example")


# ================================================================
#  BATCH PREDICT ON A NEW CSV  (Cell 14)
# ================================================================
def batch_predict_csv(csv_path: str, model, scaler_mean, scaler_scale, feature_cols):
    df_new  = pd.read_csv(csv_path)
    results = []
    for _, row in df_new.iterrows():
        r = predict_row(row, model, scaler_mean, scaler_scale, feature_cols)
        results.append({
            "top_prediction": r["top_prediction"],
            "category":       r["category"],
            "confidence_pct": r["confidence_pct"],
            **{f"prob_{k}": v for k, v in r["all_classes"].items()},
        })
    df_out   = pd.concat([df_new, pd.DataFrame(results)], axis=1)
    out_path = str(csv_path).replace(".csv", "_predictions.csv")
    df_out.to_csv(out_path, index=False)
    print(f"[BATCH] Saved predictions → {out_path}")
    cols = ["label", "top_prediction", "confidence_pct"] \
           if "label" in df_out.columns else ["top_prediction", "confidence_pct"]
    print(df_out[cols].head(10).to_string())
    return df_out


# ================================================================
#  EXPORT BUNDLE  (Cell 15 — saves to output dir, no download prompt)
# ================================================================
def export_bundle():
    artefacts = [
        MODEL_PATH, SCALER_MEAN_PATH, SCALER_SCALE_PATH,
        FEATURE_COLS_PATH, LABEL_MAP_PATH, CURVES_PATH, CM_PATH,
    ]
    with zipfile.ZipFile(BUNDLE_PATH, "w") as zf:
        for p in artefacts:
            if p.exists():
                zf.write(str(p), p.name)
                print(f"  + {p.name}")
    print(f"[ZIP]  Bundle saved → {BUNDLE_PATH}")


# ================================================================
#  MAIN
# ================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Defense Audio Classifier — Local (Ryzen 7535HS)")
    parser.add_argument(
        "--csv", type=str, default=str(DEFAULT_CSV),
        help="Path to the training/inference CSV file")
    parser.add_argument(
        "--retrain", action="store_true",
        help="Force retraining even if a cached model exists")
    parser.add_argument(
        "--predict", action="store_true",
        help="Skip training; run manual examples + self-test only")
    parser.add_argument(
        "--batch", type=str, default=None,
        help="Path to a new CSV file to batch-predict (skips training)")
    args = parser.parse_args()

    configure_cpu()

    csv_path = pathlib.Path(args.csv)

    # ── INFERENCE-ONLY MODE ──────────────────────────────────────
    if args.predict or args.batch:
        model, scaler_mean, scaler_scale, feature_cols, _ = load_inference_bundle()
        if args.batch:
            batch_predict_csv(args.batch, model, scaler_mean, scaler_scale, feature_cols)
        else:
            run_manual_examples(model, scaler_mean, scaler_scale, feature_cols)
            if csv_path.exists():
                self_test(csv_path, model, scaler_mean, scaler_scale, feature_cols)
        return

    # ── CHECK IF TRAINING IS NEEDED ──────────────────────────────
    model_ready = (
        MODEL_PATH.exists() and
        SCALER_MEAN_PATH.exists() and
        SCALER_SCALE_PATH.exists() and
        FEATURE_COLS_PATH.exists() and
        LABEL_MAP_PATH.exists()
    )

    if model_ready and not args.retrain:
        print("=" * 60)
        print(" CACHED MODEL FOUND — skipping training.")
        print(f" Model : {MODEL_PATH}")
        print(" Use --retrain to force a fresh training run.")
        print("=" * 60)
        model, scaler_mean, scaler_scale, feature_cols, _ = load_inference_bundle()
        run_manual_examples(model, scaler_mean, scaler_scale, feature_cols)
        if csv_path.exists():
            self_test(csv_path, model, scaler_mean, scaler_scale, feature_cols)
        return

    # ── TRAINING PIPELINE ────────────────────────────────────────
    if not csv_path.exists():
        print(f"\n[ERROR] CSV not found: {csv_path}")
        print("Place 'defense_audio_synthetic_dataset.csv' next to this script,")
        print("or pass --csv /path/to/your_dataset.csv\n")
        sys.exit(1)

    # Preprocess (uses cache if available and not --retrain)
    X_raw, y, feature_cols = load_and_preprocess(
        csv_path, force=args.retrain)

    # Persist label map (needed for inference bundle)
    with open(LABEL_MAP_PATH, "w") as f:
        json.dump({int(k): v for k, v in ALL_CLASSES.items()}, f, indent=2)

    (X_tr, X_val, X_te,
     Y_tr, Y_val, Y_te,
     y_te, class_weights) = prepare_splits(X_raw, y)

    # Scale artefacts saved inside prepare_splits; reload for training
    # (scaler is re-fit inside prepare_splits, so this is consistent)
    history = train(X_tr, X_val, Y_tr, Y_val, class_weights)
    best    = evaluate(history, X_te, Y_te, y_te)

    run_manual_examples(
        best,
        np.load(str(SCALER_MEAN_PATH)),
        np.load(str(SCALER_SCALE_PATH)),
        feature_cols,
    )

    self_test(
        csv_path, best,
        np.load(str(SCALER_MEAN_PATH)),
        np.load(str(SCALER_SCALE_PATH)),
        feature_cols,
    )

    export_bundle()
    print("\n[DONE] All artefacts saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()