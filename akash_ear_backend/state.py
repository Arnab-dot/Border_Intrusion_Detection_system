import time
from collections import deque
from threading import Lock
from typing import Set

class AppState:
    def __init__(self):
        self.lock = Lock()
        self.acoustic_readings = {}
        self.rf_readings = {}
        self.pir_readings = {}
        self.threat_state = None
        self.alert_history = deque(maxlen=100)
        self.connected_clients = set()

    def get_fresh_readings(self, category: str, threshold: float = 2.0):
        now = time.time()
        with self.lock:
            if category == 'acoustic':
                readings = self.acoustic_readings
            elif category == 'rf':
                readings = self.rf_readings
            elif category == 'pir':
                readings = self.pir_readings
            else:
                return {}
                
            return {
                node_id: reading 
                for node_id, reading in readings.items() 
                if (now - reading.timestamp) <= threshold
            }

    def update_reading(self, category: str, node_id: str, payload):
        with self.lock:
            if category == 'acoustic':
                self.acoustic_readings[node_id] = payload
            elif category == 'rf':
                self.rf_readings[node_id] = payload
            elif category == 'pir':
                self.pir_readings[node_id] = payload

    def set_threat(self, threat_state):
        with self.lock:
            self.threat_state = threat_state
            if threat_state.level in ("WATCH", "ALERT", "ALARM", "HUMAN_CONFIRMED"):
                self.alert_history.append(threat_state)

    def get_threat(self):
        with self.lock:
            return self.threat_state

app_state = AppState()
