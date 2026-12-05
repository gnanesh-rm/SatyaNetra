import sqlite3
import json
import hashlib
import uuid
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path(__file__).parent / "satyanetra.db"


def get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with get_conn() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS projects (
                id TEXT PRIMARY KEY,
                project_name TEXT NOT NULL,
                agency_name TEXT NOT NULL,
                contractor_name TEXT NOT NULL,
                budget_inr REAL NOT NULL,
                audit_type TEXT NOT NULL,
                before_date TEXT NOT NULL,
                after_date TEXT NOT NULL,
                bbox_json TEXT NOT NULL,
                status TEXT NOT NULL,
                tranches_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS audits (
                audit_id TEXT PRIMARY KEY,
                project_id TEXT NOT NULL,
                status TEXT NOT NULL,
                reason TEXT NOT NULL,
                cloud_free_pct REAL NOT NULL,
                metrics_json TEXT NOT NULL,
                tranches_json TEXT NOT NULL,
                before_img_b64 TEXT NOT NULL,
                after_img_b64 TEXT NOT NULL,
                overlays_json TEXT NOT NULL,
                sentinel_scene_id TEXT NOT NULL,
                prev_hash TEXT NOT NULL,
                sha256_hash TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                FOREIGN KEY (project_id) REFERENCES projects(id)
            );
        """)


def _format_audit(row):
    if not row:
        return None
    return {
        "audit_id": row["audit_id"],
        "project_id": row["project_id"],
        "status": row["status"],
        "reason": row["reason"],
        "cloud_free_pct": row["cloud_free_pct"],
        "metrics": json.loads(row["metrics_json"]),
        "tranches": json.loads(row["tranches_json"]),
        "before_img_b64": row["before_img_b64"],
        "after_img_b64": row["after_img_b64"],
        "overlays": json.loads(row["overlays_json"]),
        "sentinel_scene_id": row["sentinel_scene_id"],
        "prev_hash": row["prev_hash"],
        "sha256_hash": row["sha256_hash"],
        "timestamp": row["timestamp"],
    }


def _format_project(row, conn):
    latest = conn.execute(
        "SELECT * FROM audits WHERE project_id = ? ORDER BY timestamp DESC LIMIT 1",
        (row["id"],),
    ).fetchone()
    return {
        "id": row["id"],
        "project_name": row["project_name"],
        "agency_name": row["agency_name"],
        "contractor_name": row["contractor_name"],
        "budget_inr": row["budget_inr"],
        "audit_type": row["audit_type"],
        "before_date": row["before_date"],
        "after_date": row["after_date"],
        "bbox": json.loads(row["bbox_json"]),
        "status": row["status"],
        "tranches": json.loads(row["tranches_json"]),
        "created_at": row["created_at"],
        "latest_audit": _format_audit(latest),
    }


def create_project(data: dict) -> dict:
    project_id = f"SN-{uuid.uuid4().hex[:8].upper()}"
    now = datetime.now(timezone.utc).isoformat()
    budget = float(data["budget_inr"])

    initial_tranches = [
        {"name": "Mobilization", "pct": 30, "amount_inr": round(budget * 0.30, 2), "state": "RELEASED"},
        {"name": "Execution", "pct": 30, "amount_inr": round(budget * 0.30, 2), "state": "LOCKED"},
        {"name": "Survival", "pct": 40, "amount_inr": round(budget * 0.40, 2), "state": "LOCKED"},
    ]

    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO projects (
                id, project_name, agency_name, contractor_name, budget_inr,
                audit_type, before_date, after_date, bbox_json, status, tranches_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                project_id,
                data["project_name"].strip(),
                data["agency_name"].strip(),
                data["contractor_name"].strip(),
                budget,
                data.get("audit_type", "all"),
                data["before_date"],
                data["after_date"],
                json.dumps(data["bbox"]),
                "ESCROW_LOCKED",
                json.dumps(initial_tranches),
                now,
            ),
        )
        row = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        return _format_project(row, conn)


def list_projects(contractor: str | None = None) -> list[dict]:
    with get_conn() as conn:
        if contractor:
            rows = conn.execute(
                "SELECT * FROM projects WHERE LOWER(contractor_name) LIKE ? ORDER BY created_at DESC",
                (f"%{contractor.lower()}%",),
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM projects ORDER BY created_at DESC").fetchall()
        return [_format_project(r, conn) for r in rows]


def get_project(project_id: str) -> dict | None:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not row:
            return None
        proj = _format_project(row, conn)
        history = conn.execute(
            "SELECT * FROM audits WHERE project_id = ? ORDER BY timestamp DESC",
            (project_id,),
        ).fetchall()
        proj["audit_history"] = [_format_audit(h) for h in history]
        return proj


def record_audit(project_id: str, audit_data: dict) -> dict:
    audit_id = f"AUD-{uuid.uuid4().hex[:8].upper()}"
    now = datetime.now(timezone.utc).isoformat()

    with get_conn() as conn:
        last_row = conn.execute(
            "SELECT sha256_hash FROM audits ORDER BY timestamp DESC LIMIT 1"
        ).fetchone()
        prev_hash = last_row["sha256_hash"] if last_row else "0" * 64

        hash_payload = json.dumps(
            {
                "prev_hash": prev_hash,
                "audit_id": audit_id,
                "project_id": project_id,
                "status": audit_data["status"],
                "metrics": audit_data["metrics"],
                "sentinel_scene_id": audit_data["sentinel_scene_id"],
                "timestamp": now,
            },
            sort_keys=True,
        ).encode("utf-8")
        sha256_hash = hashlib.sha256(hash_payload).hexdigest()

        conn.execute(
            """
            INSERT INTO audits (
                audit_id, project_id, status, reason, cloud_free_pct,
                metrics_json, tranches_json, before_img_b64, after_img_b64,
                overlays_json, sentinel_scene_id, prev_hash, sha256_hash, timestamp
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                audit_id,
                project_id,
                audit_data["status"],
                audit_data["reason"],
                audit_data["cloud_free_pct"],
                json.dumps(audit_data["metrics"]),
                json.dumps(audit_data["tranches"]),
                audit_data["before_img_b64"],
                audit_data["after_img_b64"],
                json.dumps(audit_data["overlays"]),
                audit_data["sentinel_scene_id"],
                prev_hash,
                sha256_hash,
                now,
            ),
        )
        conn.execute(
            "UPDATE projects SET status = ?, tranches_json = ? WHERE id = ?",
            (audit_data["status"], json.dumps(audit_data["tranches"]), project_id),
        )
        row = conn.execute("SELECT * FROM audits WHERE audit_id = ?", (audit_id,)).fetchone()
        return _format_audit(row)