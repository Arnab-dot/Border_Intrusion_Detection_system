"""
AKASH-EAR Backend — Flask + Flask-SocketIO
==========================================
Start: python main.py
Docs : No auto-docs like FastAPI. Use the curl/PowerShell examples below.

Routes:
  POST /sensor/acoustic
  POST /sensor/rf
  POST /sensor/pir
  GET  /threat/latest
  POST /threat/yolo_confirm
  GET  /alerts/history
  GET  /health
  WS   /live   (Socket.IO namespace: /)
"""

import os
import time
import threading
import concurrent.futures

from flask import Flask, request, jsonify
from flask_socketio import SocketIO, emit, disconnect
from dotenv import load_dotenv

from models import AcousticPayload, RFPayload, PIRPayload, ThreatState
from state import app_state
from fusion import build_feature_vector, run_fusion
from alert_log import log_alert, get_recent_alerts

# ── Config ──────────────────────────────────────────────────────
load_dotenv()
HOST                    = os.getenv("HOST", "0.0.0.0")
PORT                    = int(os.getenv("PORT", "8000"))
STALE_THRESHOLD_SECONDS = float(os.getenv("STALE_THRESHOLD_SECONDS", "2.0"))
LOG_LEVEL               = os.getenv("LOG_LEVEL", "info")

# ── App setup ───────────────────────────────────────────────────
app = Flask(__name__)
app.config["SECRET_KEY"] = os.getenv("SECRET_KEY", "akash-ear-secret")

# async_mode='threading' keeps it compatible with standard Flask + gevent
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")

# Thread pool for CPU-bound fusion (keeps web thread free)
executor = concurrent.futures.ThreadPoolExecutor(max_workers=2)

start_time = time.time()


# ================================================================
#  FUSION HELPER
# ================================================================
def trigger_fusion_cycle():
    """Run XGBoost fusion in a thread pool, update state, broadcast."""
    acoustic  = app_state.get_fresh_readings("acoustic", STALE_THRESHOLD_SECONDS)
    rf        = app_state.get_fresh_readings("rf",       STALE_THRESHOLD_SECONDS)
    pir       = app_state.get_fresh_readings("pir",      STALE_THRESHOLD_SECONDS)

    active_nodes = set(list(acoustic.keys()) + list(rf.keys()) + list(pir.keys()))
    feature_vec  = build_feature_vector(acoustic, rf, pir)

    # CPU-bound call — run in executor so Flask's request thread stays alive
    future = executor.submit(run_fusion, feature_vec, active_nodes)
    threat = future.result(timeout=5.0)

    app_state.set_threat(threat)
    log_alert(threat)
    broadcast_threat(threat)
    return threat


def broadcast_threat(threat: ThreatState):
    """Fire-and-forget SocketIO broadcast. Errors are silently swallowed."""
    try:
        payload = threat.model_dump()
        socketio.emit("threat_update", payload)
    except Exception as exc:
        app.logger.debug(f"[WS] Broadcast error (ignored): {exc}")


# ================================================================
#  SENSOR ENDPOINTS
# ================================================================
@app.post("/sensor/acoustic")
def receive_acoustic():
    data = request.get_json(silent=True) or {}
    probs = data.get("probabilities", [])

    if len(probs) != 5:
        return jsonify({"error": "probabilities must be exactly length 5"}), 422

    try:
        payload = AcousticPayload(
            node_id       = str(data["node_id"]),
            probabilities = [float(p) for p in probs],
            timestamp     = float(data.get("timestamp", time.time())),
        )
    except (KeyError, TypeError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 422

    app_state.update_reading("acoustic", payload.node_id, payload)

    threat = trigger_fusion_cycle()
    return jsonify({"status": "ok", "node_id": payload.node_id,
                    "threat_level": threat.level})


@app.post("/sensor/rf")
def receive_rf():
    data = request.get_json(silent=True) or {}
    try:
        payload = RFPayload(
            node_id          = str(data["node_id"]),
            devices_detected = int(data["devices_detected"]),
            signal_strengths = [float(s) for s in data.get("signal_strengths", [])],
            timestamp        = float(data.get("timestamp", time.time())),
        )
    except (KeyError, TypeError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 422

    app_state.update_reading("rf", payload.node_id, payload)
    return jsonify({"status": "ok"})


@app.post("/sensor/pir")
def receive_pir():
    data = request.get_json(silent=True) or {}
    try:
        payload = PIRPayload(
            node_id        = str(data["node_id"]),
            motion_detected= bool(data["motion_detected"]),
            distance_m     = float(data["distance_m"]),
            timestamp      = float(data.get("timestamp", time.time())),
        )
    except (KeyError, TypeError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 422

    app_state.update_reading("pir", payload.node_id, payload)

    triggered_fusion = False
    if payload.motion_detected:
        trigger_fusion_cycle()
        triggered_fusion = True

    return jsonify({"status": "ok", "triggered_fusion": triggered_fusion})


# ================================================================
#  THREAT ENDPOINTS
# ================================================================
@app.get("/threat/latest")
def get_latest_threat():
    threat = app_state.get_threat()
    if not threat:
        return jsonify({
            "verdict": "NO_DATA", "confidence": 0.0, "level": "CLEAR",
            "trigger_yolo": False, "active_nodes": [], "timestamp": time.time(),
        })
    return jsonify(threat.model_dump())


@app.post("/threat/yolo_confirm")
def yolo_confirm():
    data = request.get_json(silent=True) or {}
    confirmed  = bool(data.get("confirmed", False))
    confidence = float(data.get("confidence", 0.0))
    bbox       = data.get("bbox", [])

    threat = app_state.get_threat()
    if not threat:
        return jsonify({"error": "No active threat state"}), 400

    if confirmed and threat.level in ("ALERT", "ALARM"):
        threat.verdict     = "HUMAN_CONFIRMED"
        threat.level       = "ALARM"
        threat.confidence  = max(threat.confidence, confidence)
        threat.trigger_yolo= True
        threat.timestamp   = time.time()

        app_state.set_threat(threat)
        log_alert(threat)
        broadcast_threat(threat)

    return jsonify(threat.model_dump())


# ================================================================
#  ALERTS HISTORY
# ================================================================
@app.get("/alerts/history")
def get_alerts_history():
    return jsonify(get_recent_alerts(limit=50))


# ================================================================
#  HEALTH
# ================================================================
@app.get("/health")
def health():
    acoustic     = app_state.get_fresh_readings("acoustic", STALE_THRESHOLD_SECONDS)
    rf           = app_state.get_fresh_readings("rf",       STALE_THRESHOLD_SECONDS)
    pir          = app_state.get_fresh_readings("pir",      STALE_THRESHOLD_SECONDS)
    active_nodes = list(set(list(acoustic) + list(rf) + list(pir)))
    threat       = app_state.get_threat()

    return jsonify({
        "status":          "ok",
        "active_nodes":    active_nodes,
        "uptime_seconds":  round(time.time() - start_time, 2),
        "threat_level":    threat.level if threat else "CLEAR",
    })


# ================================================================
#  WEBSOCKET  (Socket.IO)
# ================================================================
@socketio.on("connect")
def on_connect():
    """Send current threat state immediately on connect."""
    threat = app_state.get_threat()
    if threat:
        emit("threat_update", threat.model_dump())
    app.logger.info(f"[WS] Client connected: {request.sid}")


@socketio.on("disconnect")
def on_disconnect():
    app.logger.info(f"[WS] Client disconnected: {request.sid}")


# ================================================================
#  ENTRY POINT
# ================================================================
if __name__ == "__main__":
    print("=" * 55)
    print("  AKASH-EAR Backend  (Flask + Socket.IO)")
    print(f"  Listening on : http://{HOST}:{PORT}")
    print(f"  WebSocket    : ws://{HOST}:{PORT}  (Socket.IO)")
    print(f"  Health check : http://localhost:{PORT}/health")
    print("=" * 55)
    socketio.run(app, host=HOST, port=PORT,
                 debug=(LOG_LEVEL == "debug"), use_reloader=False)
