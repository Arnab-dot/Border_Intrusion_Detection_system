import time
from typing import List, Optional
from pydantic import BaseModel, Field, field_validator

class AcousticPayload(BaseModel):
    node_id: str
    probabilities: List[float] = Field(..., description="[bg, human, animal, vehicle, gunshot]")
    timestamp: float = Field(default_factory=time.time)

    @field_validator("probabilities")
    @classmethod
    def validate_probs_length(cls, v):
        if len(v) != 5:
            raise ValueError("Probabilities list must be exactly length 5")
        return v

class RFPayload(BaseModel):
    node_id: str
    devices_detected: int
    signal_strengths: List[float]
    timestamp: float = Field(default_factory=time.time)

class PIRPayload(BaseModel):
    node_id: str
    motion_detected: bool
    distance_m: float = Field(..., le=10.0)
    timestamp: float = Field(default_factory=time.time)

class ThreatState(BaseModel):
    verdict: str
    confidence: float
    level: str  # CLEAR, WATCH, ALERT, ALARM
    trigger_yolo: bool
    active_nodes: List[str]
    timestamp: float

class AlertLogEntry(BaseModel):
    id: Optional[int] = None
    verdict: str
    confidence: float
    level: str
    node_ids: str  # JSON string
    created_at: float
