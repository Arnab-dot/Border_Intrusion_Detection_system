"""
AKASH-EAR · LIVE CAMERA DETECTION · OpenCV Chunk Processing
=============================================================
The Pi/ESP32-CAM sends JPEG image chunks to this server.
OpenCV decodes each chunk, runs both YOLO models, displays
the annotated frame live, and returns the verdict.

TWO MODES:
  MODE 1 — Flask server (port 9000)
    Pi sends POST /infer with JPEG bytes every ~100ms
    Server detects and returns {"label":"DRONE","confidence":91}
    Run this on Mac or keep-alive Colab with ngrok

  MODE 2 — Local webcam (for testing without Pi)
    Opens your webcam, runs detection in real-time
    Press Q to quit

HOW THE PI SENDS FRAMES:
  import requests, picamera2, io
  cam = picamera2.Picamera2()
  cam.start()
  while True:
      buf = io.BytesIO()
      cam.capture_file(buf, format="jpeg")
      r = requests.post("http://MAC_IP:9000/infer",
                        data=buf.getvalue(),
                        headers={"Content-Type":"image/jpeg"})
      print(r.json())

INSTALL:
  pip install ultralytics huggingface_hub flask opencv-python requests
"""

# ══════════════════════════════════════════════════════════════════
# 1. INSTALL
# ══════════════════════════════════════════════════════════════════
import subprocess, sys

for pkg in ["ultralytics", "huggingface_hub",
            "flask", "requests", "opencv-python-headless"]:
    subprocess.check_call([sys.executable, "-m", "pip",
                           "install", "-q", pkg])
print("Packages ready.\n")

# ══════════════════════════════════════════════════════════════════
# 2. IMPORTS
# ══════════════════════════════════════════════════════════════════
import os, time, threading, warnings, queue, collections
warnings.filterwarnings("ignore")

import cv2
import numpy as np
from ultralytics import YOLO
from huggingface_hub import hf_hub_download
from flask import Flask, request, jsonify, Response
import requests as req

try:
    from google.colab.patches import cv2_imshow
    from IPython.display import display, clear_output
    import IPython
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

print(f"OpenCV  : {cv2.__version__}")
print(f"Colab   : {IN_COLAB}")

# ══════════════════════════════════════════════════════════════════
# 3. LOAD MODELS (once at startup)
# ══════════════════════════════════════════════════════════════════
print("\nLoading models...")

# Drone model (keremberke — HuggingFace)
try:
    w = hf_hub_download(
        repo_id  = "keremberke/yolov8m-drone-detection",
        filename = "best.pt")
    model_drone = YOLO(w)
    model_drone.fuse()
    print("  ✓ Drone model  : keremberke/yolov8m-drone-detection")
    DRONE_OK = True
except Exception as e:
    print(f"  ✗ Drone model failed ({e}) — using COCO only")
    model_drone = None
    DRONE_OK    = False

# COCO model (person / animal / vehicle)
model_coco = YOLO("yolov8n.pt")
model_coco.fuse()
print("  ✓ COCO model   : yolov8n (80 classes)")

# ══════════════════════════════════════════════════════════════════
# 4. DETECTION CONFIG
# ══════════════════════════════════════════════════════════════════
CONF        = 0.40
PERSON_IDS  = {0}
ANIMAL_IDS  = {14,15,16,17,18,19,20,21,22,23}
VEHICLE_IDS = {1,2,3,5,7}

COLOURS = {
    "drone"  : (0,   50, 220),
    "person" : (220,  80,   0),
    "animal" : (0,  180, 220),
    "bird"   : (180,   0, 220),
    "vehicle": (0,  200,  80),
}

# Shared state — latest frame + result accessible by all threads
_state_lock   = threading.Lock()
_latest_frame = None          # raw frame from camera
_latest_annot = None          # annotated frame
_latest_result = {
    "label"     : "CLEAR",
    "confidence": 100,
    "boxes"     : [],
    "fps"       : 0.0,
    "timestamp" : 0.0,
}

# FPS tracking
_fps_times = collections.deque(maxlen=30)


# ══════════════════════════════════════════════════════════════════
# 5. CORE DETECTION FUNCTION
# ══════════════════════════════════════════════════════════════════

def detect(frame):
    """
    Run both YOLO models on one OpenCV frame.
    Returns (verdict, confidence, annotated_frame, boxes)
    """
    annot = frame.copy()
    boxes = []

    # COCO
    for box in model_coco(frame, conf=CONF, verbose=False)[0].boxes:
        cid = int(box.cls)
        c   = float(box.conf)
        x1,y1,x2,y2 = map(int, box.xyxy[0].tolist())
        if cid in PERSON_IDS:
            lbl = "person"
        elif cid in ANIMAL_IDS:
            lbl = "bird" if cid == 14 else "animal"
        elif cid in VEHICLE_IDS:
            lbl = "vehicle"
        else:
            continue
        boxes.append({"label":lbl,"conf":c,"bbox":[x1,y1,x2,y2]})

    # Drone
    if model_drone:
        for box in model_drone(frame, conf=CONF, verbose=False)[0].boxes:
            c = float(box.conf)
            x1,y1,x2,y2 = map(int, box.xyxy[0].tolist())
            boxes.append({"label":"drone","conf":c,
                          "bbox":[x1,y1,x2,y2]})

    # Draw
    for d in boxes:
        x1,y1,x2,y2 = d["bbox"]
        lbl = d["label"]; c = d["conf"]
        color = COLOURS.get(lbl, (200,200,200))
        text  = f"{lbl} {c*100:.0f}%"
        cv2.rectangle(annot, (x1,y1), (x2,y2), color, 2)
        (tw,th),_ = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        yt = max(y1-6, th+6)
        cv2.rectangle(annot, (x1,yt-th-4),
                      (x1+tw+8,yt+2), color, -1)
        cv2.putText(annot, text, (x1+4,yt-2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255,255,255), 1, cv2.LINE_AA)

    # Verdict
    best = {}
    for d in boxes:
        lbl = d["label"]
        if lbl not in best or d["conf"] > best[lbl]:
            best[lbl] = d["conf"]

    if "drone"   in best: verdict,conf_out = "DRONE",   int(best["drone"]  *100)
    elif "person" in best: verdict,conf_out = "HUMAN",   int(best["person"] *100)
    elif best.get("animal",0) or best.get("bird",0):
        verdict,conf_out = "ANIMAL", int(max(
            best.get("animal",0),best.get("bird",0))*100)
    elif "vehicle" in best: verdict,conf_out = "VEHICLE", int(best["vehicle"]*100)
    else:                   verdict,conf_out = "CLEAR",   100

    return verdict, conf_out, annot, boxes


def draw_hud(annot, verdict, conf_out, fps, n_boxes):
    """Draw HUD bar on top of frame."""
    h, w = annot.shape[:2]
    ALERT_COLOR = {
        "DRONE"  : (0,  50, 220),
        "HUMAN"  : (0,  80, 220),
        "ANIMAL" : (0, 180, 220),
        "VEHICLE": (0, 200,  80),
        "CLEAR"  : (60, 60,  60),
    }
    color = ALERT_COLOR.get(verdict, (60,60,60))

    # Top HUD
    hud = (f"  {verdict}  {conf_out}%  |  "
           f"objects:{n_boxes}  |  fps:{fps:.1f}  |  {w}x{h}")
    (hw,hh),_ = cv2.getTextSize(
        hud, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(annot, (0,0), (w,hh+16), (0,0,0), -1)
    cv2.putText(annot, hud, (10,hh+6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255,255,255), 1, cv2.LINE_AA)

    # Red border on alarm
    if verdict in ("DRONE", "HUMAN"):
        cv2.rectangle(annot, (0,0), (w-1,h-1), color, 4)

    # Timestamp
    ts = time.strftime("%H:%M:%S")
    cv2.putText(annot, ts, (10, h-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                (160,160,160), 1, cv2.LINE_AA)

    return annot


# ══════════════════════════════════════════════════════════════════
# 6. CHUNK PROCESSING ENGINE
#
# This is the core of the live detection system.
# Works in two ways:
#
#   A. PUSH mode (Pi sends JPEG chunks to /infer endpoint)
#      - Each POST to /infer decodes the JPEG with OpenCV
#      - Runs detection immediately
#      - Stores result in _latest_result
#      - Returns JSON verdict
#
#   B. PULL mode (webcam or local video for testing)
#      - Reads frames from cv2.VideoCapture
#      - Pushes frames through the same detect() function
#      - Displays annotated feed in Colab / window
# ══════════════════════════════════════════════════════════════════

def process_chunk(jpeg_bytes):
    """
    Decode one JPEG chunk from the camera and run detection.
    Called for every frame the Pi sends.
    Returns result dict.
    """
    global _latest_frame, _latest_annot, _latest_result

    # OpenCV decode
    arr   = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)

    if frame is None:
        return {"label":"UNKNOWN","confidence":0,
                "error":"could not decode JPEG"}

    # FPS tracking
    now = time.time()
    _fps_times.append(now)
    fps = (len(_fps_times) /
           max(now - _fps_times[0], 0.001)
           if len(_fps_times) > 1 else 0.0)

    # Detect
    t0 = time.time()
    verdict, conf_out, annot, boxes = detect(frame)
    ms = int((time.time()-t0)*1000)

    annot = draw_hud(annot, verdict, conf_out, fps, len(boxes))

    # Update shared state
    with _state_lock:
        _latest_frame  = frame
        _latest_annot  = annot
        _latest_result = {
            "label"      : verdict,
            "confidence" : conf_out,
            "boxes"      : [{"label":b["label"],
                             "confidence":round(b["conf"]*100,1),
                             "bbox":b["bbox"]}
                            for b in boxes],
            "fps"        : round(fps, 1),
            "latency_ms" : ms,
            "timestamp"  : now,
        }

    return _latest_result


# ══════════════════════════════════════════════════════════════════
# 7. FLASK SERVER
# ══════════════════════════════════════════════════════════════════

app = Flask("akash_live")


@app.route("/health", methods=["GET"])
def health():
    with _state_lock:
        r = _latest_result.copy()
    return jsonify({
        "status"      : "ok",
        "drone_model" : DRONE_OK,
        "last_verdict": r.get("label","CLEAR"),
        "fps"         : r.get("fps", 0),
    })


@app.route("/infer", methods=["POST"])
def infer():
    """
    Main endpoint.
    Pi sends: POST /infer  Content-Type: image/jpeg  body=<jpeg bytes>
    Returns : {"label":"DRONE","confidence":91,"fps":8.2}
    """
    if not request.data:
        return jsonify({"label":"UNKNOWN","confidence":0,
                        "error":"empty body"}), 400

    result = process_chunk(request.data)

    # Optionally display in Colab (every 5th frame)
    if IN_COLAB and _latest_annot is not None:
        global _colab_frame_counter
        _colab_frame_counter = getattr(
            globals(), "_colab_frame_counter", 0) + 1
        if _colab_frame_counter % 5 == 0:
            small = cv2.resize(_latest_annot,
                               (640, 360))
            clear_output(wait=True)
            cv2_imshow(small)

    # Return clean response matching yolo_server.py format
    return jsonify({
        "label"      : result["label"],
        "confidence" : result["confidence"],
        "fps"        : result.get("fps", 0),
    })


@app.route("/latest", methods=["GET"])
def latest():
    """Return the most recent detection result (poll from dashboard)."""
    with _state_lock:
        return jsonify(_latest_result)


@app.route("/stream")
def stream():
    """
    MJPEG stream endpoint — open in browser to see live feed.
    URL: http://SERVER_IP:9000/stream
    """
    def generate():
        while True:
            with _state_lock:
                annot = _latest_annot
            if annot is not None:
                _, buf = cv2.imencode(".jpg", annot,
                                      [cv2.IMWRITE_JPEG_QUALITY, 80])
                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n\r\n"
                       + buf.tobytes()
                       + b"\r\n")
            time.sleep(0.04)   # ~25 fps max stream rate

    return Response(generate(),
                    mimetype="multipart/x-mixed-replace;"
                             "boundary=frame")


# ══════════════════════════════════════════════════════════════════
# 8. WEBCAM / LOCAL VIDEO MODE (for testing without Pi)
# ══════════════════════════════════════════════════════════════════

def run_webcam(source=0, max_frames=None):
    """
    Open webcam (or video file) and run live detection.
    Simulates exactly what the Pi camera feed does.
    Each frame is encoded to JPEG then decoded by process_chunk()
    — the same path as a real Pi frame.

    source : 0=webcam, or path to video file, or RTSP URL
    """
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"  Cannot open: {source}")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS,          30)

    w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"\n  Source : {source}")
    print(f"  Size   : {w}x{h}  FPS: {fps:.0f}")
    print(f"  Press Q to stop\n")

    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if max_frames and idx >= max_frames:
            break

        # Encode frame to JPEG — simulates the Pi sending a chunk
        _, jpeg = cv2.imencode(
            ".jpg", frame,
            [cv2.IMWRITE_JPEG_QUALITY, 90])
        jpeg_bytes = jpeg.tobytes()

        # Process through same path as live Pi feed
        result = process_chunk(jpeg_bytes)

        # Display
        with _state_lock:
            annot = _latest_annot

        if annot is not None:
            if IN_COLAB:
                if idx % 10 == 0:
                    small = cv2.resize(annot, (800, 450))
                    clear_output(wait=True)
                    cv2_imshow(small)
            else:
                cv2.imshow("AKASH-EAR Live", annot)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("  Stopped.")
                    break

        if idx % 30 == 0:
            print(f"  Frame {idx:>5}  "
                  f"{result['label']:<8} {result['confidence']}%  "
                  f"fps:{result.get('fps',0):.1f}  "
                  f"lat:{result.get('latency_ms',0)}ms")
        idx += 1

    cap.release()
    if not IN_COLAB:
        cv2.destroyAllWindows()
    print(f"\n  Done. {idx} frames processed.")


def run_from_url_stream(url):
    """
    Read MJPEG or image stream from a URL (e.g. ESP32-CAM stream URL).
    Example: run_from_url_stream("http://192.168.1.50/stream")
    """
    cap = cv2.VideoCapture(url)
    print(f"  Streaming from: {url}")
    run_webcam(source=url)


# ══════════════════════════════════════════════════════════════════
# 9. START FLASK IN BACKGROUND + DEMO
# ══════════════════════════════════════════════════════════════════

print("\n" + "=" * 55)
print("STARTING FLASK SERVER — PORT 9000")
print("=" * 55)

_colab_frame_counter = 0

threading.Thread(
    target=lambda: app.run(
        host="0.0.0.0", port=9000,
        threaded=True, use_reloader=False,
        debug=False),
    daemon=True
).start()

time.sleep(2)

try:
    r = req.get("http://localhost:9000/health", timeout=3)
    print(f"  Server up: {r.json()}")
except Exception as e:
    print(f"  Server: {e}")

# Quick demo — send a downloaded image as a fake chunk
print("\nDemo: sending a test image chunk to /infer...")
test_url = "https://ultralytics.com/images/bus.jpg"
try:
    r = req.get(test_url, timeout=10)
    if r.status_code == 200:
        result = req.post(
            "http://localhost:9000/infer",
            data=r.content,
            headers={"Content-Type": "image/jpeg"},
            timeout=30)
        print(f"  Response: {result.json()}")
except Exception as e:
    print(f"  Demo failed: {e}")

# ══════════════════════════════════════════════════════════════════
# 10. USAGE INSTRUCTIONS
# ══════════════════════════════════════════════════════════════════

print("""
╔══════════════════════════════════════════════════════════════╗
║  SERVER READY ON PORT 9000                                   ║
╠══════════════════════════════════════════════════════════════╣
║                                                              ║
║  HOW THE PI SENDS LIVE CAMERA CHUNKS:                        ║
║  ─────────────────────────────────────────────────────────   ║
║  import requests, picamera2, io, time                        ║
║  cam = picamera2.Picamera2()                                 ║
║  cam.start()                                                 ║
║  SERVER = "http://COLAB_NGROK_URL/infer"                     ║
║  while True:                                                 ║
║      buf = io.BytesIO()                                      ║
║      cam.capture_file(buf, format="jpeg")                    ║
║      r = requests.post(SERVER,                               ║
║                        data=buf.getvalue(),                  ║
║                        headers={"Content-Type":"image/jpeg"})║
║      print(r.json())  # {"label":"HUMAN","confidence":91}    ║
║      time.sleep(0.1)  # 10 fps                               ║
║                                                              ║
║  TEST WITH WEBCAM (no Pi needed):                            ║
║  ─────────────────────────────────────────────────────────   ║
║  run_webcam(0)                    # laptop webcam            ║
║  run_webcam("video.mp4")          # local video file         ║
║  run_webcam("rtsp://192.168.1.x") # IP camera RTSP stream    ║
║  run_from_url_stream("http://192.168.1.50/stream")           ║
║                                                              ║
║  TEST WITH YOUR OWN IMAGE/VIDEO:                             ║
║  ─────────────────────────────────────────────────────────   ║
║  from google.colab import files                              ║
║  up = files.upload()                                         ║
║  f  = list(up.keys())[0]                                     ║
║  run_webcam(f)   # works for video files too                 ║
║                                                              ║
║  EXPOSE TO INTERNET (so Pi can reach Colab):                 ║
║  ─────────────────────────────────────────────────────────   ║
║  !pip install pyngrok -q                                     ║
║  from pyngrok import ngrok                                   ║
║  url = ngrok.connect(9000)                                   ║
║  print("Give this URL to Pi:", url)                          ║
║                                                              ║
║  LIVE MJPEG STREAM (view in browser):                        ║
║  ─────────────────────────────────────────────────────────   ║
║  http://NGROK_URL/stream   ← open this in any browser        ║
║  Shows annotated live feed with boxes + HUD in real time     ║
║                                                              ║
║  VERDICTS:                                                   ║
║    DRONE   🔴  UAV/quadcopter detected — ALARM              ║
║    HUMAN   🟠  Person detected — ALERT                      ║
║    ANIMAL  🟡  Cat/dog/bird — WATCH                         ║
║    VEHICLE 🟢  Car/truck — NOTICE                           ║
║    CLEAR   ⚪  Nothing relevant                              ║
╚══════════════════════════════════════════════════════════════╝
""")