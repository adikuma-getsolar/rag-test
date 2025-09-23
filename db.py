import os
from typing import Optional, List, Dict, Any

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine, Result

# DATABASE_URL example (Render → Connect → External):
# postgres://USER:PASSWORD@HOST:PORT/DBNAME?sslmode=require
DATABASE_URL = os.getenv("DATABASE_URL")
if not DATABASE_URL:
    raise RuntimeError(
        "DATABASE_URL env var is required (Render external connection string)"
    )

# tell sqlalchemy to use psycopg2 driver explicitly
if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace("postgres://", "postgresql+psycopg2://", 1)

engine: Engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,
    pool_size=5,
    max_overflow=5,
)

DDL = """
CREATE TABLE IF NOT EXISTS rag_feedback (
  id           BIGSERIAL PRIMARY KEY,
  ts           TIMESTAMPTZ NOT NULL DEFAULT now(),
  user_id      TEXT,
  question     TEXT NOT NULL,
  params_json  JSONB NOT NULL,
  hits_json    JSONB NOT NULL,
  label        TEXT NOT NULL CHECK (label IN ('positive','negative'))
);
CREATE INDEX IF NOT EXISTS idx_rag_feedback_ts ON rag_feedback (ts DESC);
CREATE INDEX IF NOT EXISTS idx_rag_feedback_label ON rag_feedback (label);
"""


def init_schema() -> None:
    with engine.begin() as conn:
        conn.exec_driver_sql(DDL)


def insert_feedback(
    *,
    user_id: Optional[str],
    question: str,
    params_json: str,
    hits_json: str,
    label: str,
) -> None:
    sql = text("""
        INSERT INTO rag_feedback (user_id, question, params_json, hits_json, label)
        VALUES (:user_id, :question, CAST(:params_json AS JSONB), CAST(:hits_json AS JSONB), :label)
    """)
    with engine.begin() as conn:
        conn.execute(
            sql,
            {
                "user_id": user_id,
                "question": question,
                "params_json": params_json,
                "hits_json": hits_json,
                "label": label,
            },
        )


def fetch_metrics() -> Dict[str, Any]:
    sql = text("""
        SELECT
          COUNT(*)::int AS total,
          COUNT(*) FILTER (WHERE label='positive')::int AS positives,
          COUNT(*) FILTER (WHERE label='negative')::int AS negatives
        FROM rag_feedback
    """)
    with engine.begin() as conn:
        row = conn.execute(sql).mappings().first() or {}
    total = row.get("total", 0)
    pos = row.get("positives", 0)
    acc = (pos / total) if total else 0.0
    return {
        "total": total,
        "positives": pos,
        "negatives": row.get("negatives", 0),
        "accuracy": acc,
    }


def fetch_recent(limit: int = 50) -> List[Dict[str, Any]]:
    sql = text("""
        SELECT
          ts, user_id, label, question,
          params_json AS params,
          hits_json   AS hits
        FROM rag_feedback
        ORDER BY ts DESC
        LIMIT :lim
    """)
    with engine.begin() as conn:
        rows: Result = conn.execute(sql, {"lim": int(limit)})
        return [dict(r) for r in rows.mappings().all()]
