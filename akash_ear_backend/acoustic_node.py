"""
AKASH-EAR Acoustic Node — Runs on Raspberry Pi (512MB)
=======================================================
Uses the lightweight 1D CNN from gabemagee/gunshot_detection.
Records 2-second audio clips, runs inference, and POSTs
5-class probabilities to the AKASH-EAR FastAPI backend.

5 classes (matching AcousticPayload schema):
  [0] bg       — background noise (mapped from "no-gunshot")
  [1] human    — human voice (estimated from confidence heuristics)
  [2] animal   — animal sounds (estimated)
  [3] vehicle  — vehicle noise (estimated)
  [4] gunshot  — gunshot (directly from model's positive class)

Setup on Raspberry Pi:
  pip install -r requirements_pi.txt
  python acoustic_node.py

Dependencies:
  - TensorFlow Lite (tflite-runtime) OR full TensorFlow
  - sounddevice
  - numpy
  - requests
"""

import os
import time
import queue
import threading
import requests
import numpy as np

# ---------- Configuration (override via environment variables) ----------
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")  # Change to Pi's IP for remote
NODE_ID = os.getenv("ACOUSTIC_NODE_ID", "pi_acoustic_1")
MODEL_PATH = os.getenv("ACOUSTIC_MODEL_PATH", "models/gunshot_detection_1d.tflite")
SAMPLE_RATE = int(os.getenv("SAMPLE_RATE", "22050"))
CLIP_DURATION = float(os.getenv("CLIP_DURATION", "2.0"))
DEVICE_INDEX = None  # Set to None for default microphone. Override to int if needed.
DETECTION_THRESHOLD = float(os.getenv("DETECTION_THRESHOLD", "0.5"))
POST_INTERVAL = float(os.getenv("POST_INTERVAL", "2.0"))  # Post every N seconds minimum

# ---------- Audio queue ----------
audio_queue = queue.Queue(maxsize=5)

# ---------- Load Model ----------
def load_model(model_path: str):
    """
    Tries to load a TFLite model (preferred on Pi).
    Falls back to Keras H5/SavedModel or a mock model for development.
    
    To get the model:
    1. Clone gabemagee/gunshot_detection
    2. Download the 1D CNN model from Harvard Dataverse
    3. Convert or use directly: python convert_to_tflite.py
    
    The model input shape expected from gabemagee's 1D CNN:
      (1, 44100)  -> 2 seconds at 22050Hz  OR
      (1, 22050)  -> 2 seconds at 11025Hz (check their notebook)
    """
    print(f"[ACOUSTIC] Loading model from: {model_path}")

    # --- TFLite (recommended for Pi) ---
    if model_path.endswith(".tflite") and os.path.exists(model_path):
        try:
            import tflite_runtime.interpreter as tflite
            interpreter = tflite.Interpreter(model_path=model_path)
            interpreter.allocate_tensors()
            print("[ACOUSTIC] TFLite model loaded successfully.")
            return ("tflite", interpreter)
        except ImportError:
            pass
        try:
            import tensorflow as tf
            interpreter = tf.lite.Interpreter(model_path=model_path)
            interpreter.allocate_tensors()
            print("[ACOUSTIC] TFLite model loaded via full TF.")
            return ("tflite", interpreter)
        except Exception as e:
            print(f"[ACOUSTIC] TFLite load failed: {e}")

    # --- Keras H5 / SavedModel ---
    if model_path.endswith((".h5", ".keras")) and os.path.exists(model_path):
        try:
            import tensorflow as tf
            model = tf.keras.models.load_model(model_path)
            print("[ACOUSTIC] Keras model loaded successfully.")
            return ("keras", model)
        except Exception as e:
            print(f"[ACOUSTIC] Keras load failed: {e}")

    # --- Mock model (development fallback) ---
    print("[ACOUSTIC] WARNING: No model found. Using MOCK model with random outputs.")
    print(f"[ACOUSTIC] Expected model at: {model_path}")
    print("[ACOUSTIC] Download 1D CNN from Harvard Dataverse:")
    print("           https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/2KI6IH")
    return ("mock", None)


def run_inference(model_tuple, audio_clip: np.ndarray) -> float:
    """
    Run inference on a 2-second audio clip.
    Returns gunshot probability (float, 0.0 to 1.0).
    
    gabemagee's 1D CNN outputs: [P(no_gunshot), P(gunshot)]
    """
    model_type, model = model_tuple
    sample_count = int(SAMPLE_RATE * CLIP_DURATION)

    # Normalize and resize audio
    audio = audio_clip.astype(np.float32)
    # Normalize amplitude
    max_val = np.max(np.abs(audio))
    if max_val > 0:
        audio = audio / max_val

    # Pad or trim to expected input size
    if len(audio) < sample_count:
        audio = np.pad(audio, (0, sample_count - len(audio)))
    else:
        audio = audio[:sample_count]

    # Reshape: (1, N) for 1D CNN
    audio_input = audio.reshape(1, -1).astype(np.float32)

    if model_type == "tflite":
        input_details = model.get_input_details()
        output_details = model.get_output_details()

        # Resize if needed (some models are flexible)
        model.resize_input_tensor(input_details[0]['index'], audio_input.shape)
        model.allocate_tensors()
        model.set_tensor(input_details[0]['index'], audio_input)
        model.invoke()

        output = model.get_tensor(output_details[0]['index'])[0]
        # output shape: [P(no_gunshot), P(gunshot)] or [P(gunshot)] depending on model
        if len(output) == 2:
            return float(output[1])  # P(gunshot)
        return float(output[0])

    elif model_type == "keras":
        output = model.predict(audio_input, verbose=0)[0]
        if len(output) == 2:
            return float(output[1])
        return float(output[0])

    else:  # mock
        # Simulate realistic probabilities with very low baseline gunshot probability
        gunshot_prob = float(np.random.beta(1, 12))  # skewed heavily toward 0
        return gunshot_prob


def probabilities_to_5class(gunshot_prob: float) -> list:
    """
    Convert binary gunshot probability to 5-class format expected by AcousticPayload:
    [bg, human, animal, vehicle, gunshot]
    
    Logic:
    - If gunshot confidence is high → allocate most probability to gunshot
    - If low → distribute remaining probability across ambient classes
    - Human class gets a small persistent weight as perimeter intrusion proxy
    """
    not_gunshot = 1.0 - gunshot_prob

    if gunshot_prob > DETECTION_THRESHOLD:
        # Gunshot event detected
        bg       = not_gunshot * 0.60
        human    = not_gunshot * 0.20
        animal   = not_gunshot * 0.10
        vehicle  = not_gunshot * 0.10
        gunshot  = gunshot_prob
    else:
        # Ambient noise — distribute remaining probability naturally
        bg       = not_gunshot * 0.60
        human    = not_gunshot * 0.15  # slightly non-zero — always perimeter-aware
        animal   = not_gunshot * 0.15
        vehicle  = not_gunshot * 0.10
        gunshot  = gunshot_prob

    probs = [bg, human, animal, vehicle, gunshot]

    # Normalize to sum to 1.0 (floating point safety)
    total = sum(probs)
    probs = [round(p / total, 6) for p in probs]

    return probs


def post_to_backend(probabilities: list):
    """POST acoustic classification result to AKASH-EAR backend."""
    payload = {
        "node_id": NODE_ID,
        "probabilities": probabilities,
        "timestamp": time.time()
    }
    try:
        resp = requests.post(
            f"{BACKEND_URL}/sensor/acoustic",
            json=payload,
            timeout=2.0
        )
        threat_level = resp.json().get("threat_level", "?")
        gunshot_conf = round(probabilities[4] * 100, 1)
        print(f"[POST] gunshot={gunshot_conf}% → threat_level={threat_level} | HTTP {resp.status_code}")
    except requests.exceptions.ConnectionError:
        print(f"[POST] ERROR: Cannot reach backend at {BACKEND_URL}. Is FastAPI running?")
    except Exception as e:
        print(f"[POST] ERROR: {e}")


# ---------- Audio recording thread ----------
def audio_capture_thread():
    """
    Continuously records 2-second clips from the microphone
    and pushes them onto the audio_queue for processing.
    """
    try:
        import sounddevice as sd
    except ImportError:
        print("[AUDIO] 'sounddevice' not installed. Run: pip install sounddevice")
        return

    print(f"[AUDIO] Starting microphone capture (SR={SAMPLE_RATE}Hz, clip={CLIP_DURATION}s)")
    samples_per_clip = int(SAMPLE_RATE * CLIP_DURATION)

    while True:
        try:
            clip = sd.rec(
                samples_per_clip,
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype='float32',
                device=DEVICE_INDEX
            )
            sd.wait()  # Block until clip is complete
            clip = clip.flatten()

            if not audio_queue.full():
                audio_queue.put(clip)
            else:
                print("[AUDIO] Queue full — dropping frame (processing too slow)")
        except Exception as e:
            print(f"[AUDIO] Recording error: {e}")
            time.sleep(1.0)


# ---------- Inference + POST thread ----------
def inference_thread(model_tuple):
    """
    Pulls audio clips from the queue, runs inference,
    and POSTs results to the FastAPI backend.
    """
    print("[INFER] Inference thread started.")
    last_post_time = 0.0

    while True:
        try:
            audio_clip = audio_queue.get(timeout=5.0)
        except queue.Empty:
            continue

        gunshot_prob = run_inference(model_tuple, audio_clip)
        probs_5class = probabilities_to_5class(gunshot_prob)

        # Rate-limit POST calls (min interval)
        now = time.time()
        if (now - last_post_time) >= POST_INTERVAL or gunshot_prob > DETECTION_THRESHOLD:
            post_to_backend(probs_5class)
            last_post_time = now
        else:
            # Still print locally, just don't spam the backend
            print(f"[SKIP] gunshot={gunshot_prob:.3f} (rate-limited, next POST in {POST_INTERVAL-(now-last_post_time):.1f}s)")


# ---------- Entry point ----------
if __name__ == "__main__":
    print("=" * 55)
    print("  AKASH-EAR Acoustic Node")
    print(f"  Node ID    : {NODE_ID}")
    print(f"  Backend    : {BACKEND_URL}")
    print(f"  Model      : {MODEL_PATH}")
    print(f"  Sample Rate: {SAMPLE_RATE} Hz")
    print(f"  Clip Length: {CLIP_DURATION}s")
    print(f"  Threshold  : {DETECTION_THRESHOLD}")
    print("=" * 55)

    model_tuple = load_model(MODEL_PATH)

    # Start audio capture in background thread
    capture = threading.Thread(target=audio_capture_thread, daemon=True)
    capture.start()

    # Run inference on main thread (blocking)
    try:
        inference_thread(model_tuple)
    except KeyboardInterrupt:
        print("\n[ACOUSTIC] Shutting down.")
