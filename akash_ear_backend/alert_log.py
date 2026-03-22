import os
import json
import time
from sqlalchemy import create_engine, Column, Integer, String, Float
from sqlalchemy.orm import declarative_base, sessionmaker
from dotenv import load_dotenv

load_dotenv()
DB_PATH = os.getenv("DB_PATH", "alerts.db")

engine = create_engine(f"sqlite:///{DB_PATH}", connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class AlertLogModel(Base):
    __tablename__ = "alerts"
    id = Column(Integer, primary_key=True, index=True)
    verdict = Column(String, index=True)
    confidence = Column(Float)
    level = Column(String)
    node_ids = Column(String)
    created_at = Column(Float)

Base.metadata.create_all(bind=engine)

def log_alert(threat_state):
    if threat_state.level in ("WATCH", "ALERT", "ALARM", "HUMAN_CONFIRMED"):
        try:
            db = SessionLocal()
            db_alert = AlertLogModel(
                verdict=threat_state.verdict,
                confidence=threat_state.confidence,
                level=threat_state.level,
                node_ids=json.dumps(threat_state.active_nodes),
                created_at=threat_state.timestamp or time.time()
            )
            db.add(db_alert)
            db.commit()
            db.refresh(db_alert)
            db.close()
        except Exception as e:
            # A logging failure must never block sensor ingestion
            print(f"Error logging alert: {e}")

def get_recent_alerts(limit=50):
    try:
        db = SessionLocal()
        alerts = db.query(AlertLogModel).order_by(AlertLogModel.created_at.desc()).limit(limit).all()
        result = [
            {
                "id": a.id,
                "verdict": a.verdict,
                "confidence": a.confidence,
                "level": a.level,
                "node_ids": json.loads(a.node_ids) if a.node_ids else [],
                "created_at": a.created_at
            }
            for a in alerts
        ]
        db.close()
        return result
    except Exception as e:
        print(f"Error fetching alerts: {e}")
        return []
