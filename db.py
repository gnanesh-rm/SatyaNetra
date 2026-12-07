import sqlite3
import json
import hashlib
import math
import uuid
from datetime import datetime, timezone, timedelta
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
                locked_targets_json TEXT NOT NULL,
                genesis_hash TEXT NOT NULL,
                next_report_due TEXT NOT NULL,
                compliance_flag TEXT NOT NULL,
                waiting_period_until TEXT,
                delay_justifications_json TEXT NOT NULL,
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

            CREATE TABLE IF NOT EXISTS disputes (
                dispute_id TEXT PRIMARY KEY,
                project_id TEXT NOT NULL,
                citizen_name TEXT NOT NULL,
                issue_type TEXT NOT NULL,
                description TEXT NOT NULL,
                lat REAL,
                lon REAL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (project_id) REFERENCES projects(id)
            );
        """)

        existing_cols = {r["name"] for r in conn.execute("PRAGMA table_info(projects)").fetchall()}
        migrations = [
            ("locked_targets_json", "TEXT NOT NULL DEFAULT '{}'"),
            ("genesis_hash", "TEXT NOT NULL DEFAULT ''"),
            ("next_report_due", "TEXT NOT NULL DEFAULT '2099-01-01T00:00:00+00:00'"),
            ("compliance_flag", "TEXT NOT NULL DEFAULT 'COMPLIANT'"),
            ("waiting_period_until", "TEXT"),
            ("delay_justifications_json", "TEXT NOT NULL DEFAULT '[]'"),
        ]
        for col, col_def in migrations:
            if col not in existing_cols:
                conn.execute(f"ALTER TABLE projects ADD COLUMN {col} {col_def}")


def _parse_iso_utc(value: str) -> datetime:
    dt = datetime.fromisoformat(value)
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _format_audit(row):
    if not row:
        return None
    m = json.loads(row["metrics_json"])
    metrics_compat = {
        **m,
        "ndvi": m.get("ndvi_delta"),
        "ndwi": m.get("ndwi_delta"),
        "ndbi": m.get("ndbi_delta"),
        "bsi": m.get("bsi_delta"),
    }
    return {
        "audit_id": row["audit_id"],
        "project_id": row["project_id"],
        "status": row["status"],
        "reason": row["reason"],
        "cloud_free_pct": row["cloud_free_pct"],
        "metrics": metrics_compat,
        "ndvi_delta": m.get("ndvi_delta"),
        "ndwi_delta": m.get("ndwi_delta"),
        "ndbi_delta": m.get("ndbi_delta"),
        "bsi_delta": m.get("bsi_delta"),
        "tranches": json.loads(row["tranches_json"]),
        "before_img_b64": row["before_img_b64"],
        "after_img_b64": row["after_img_b64"],
        "overlays": json.loads(row["overlays_json"]),
        "sentinel_scene_id": row["sentinel_scene_id"],
        "prev_hash": row["prev_hash"],
        "sha256_hash": row["sha256_hash"],
        "timestamp": row["timestamp"],
    }


def _format_dispute(row) -> dict:
    return {
        "dispute_id": row["dispute_id"],
        "project_id": row["project_id"],
        "citizen_name": row["citizen_name"],
        "issue_type": row["issue_type"],
        "description": row["description"],
        "lat": row["lat"],
        "lon": row["lon"],
        "created_at": row["created_at"],
    }


def evaluate_compliance_flag(row, dispute_count: int = 0) -> str:
    """Dead-man's switch + citizen dispute hold."""
    if dispute_count >= 3 and row["status"] != "PAYMENT_FROZEN":
        return "CITIZEN_DISPUTE_HOLD"
    now = datetime.now(timezone.utc)
    if row["waiting_period_until"]:
        wp_end = _parse_iso_utc(row["waiting_period_until"])
        return "AUTO_FLAGGED_WAITING_EXPIRED" if now > wp_end else "WAITING_PERIOD_ACTIVE"
    due = _parse_iso_utc(row["next_report_due"])
    if now > due and row["status"] != "TRANCHE_RELEASED":
        return "AUTO_FLAGGED_OVERDUE_REPORT"
    return "COMPLIANT"


def _format_project(row, conn):
    latest = conn.execute(
        "SELECT * FROM audits WHERE project_id = ? ORDER BY timestamp DESC LIMIT 1",
        (row["id"],),
    ).fetchone()
    dispute_rows = conn.execute(
        "SELECT * FROM disputes WHERE project_id = ? ORDER BY created_at DESC",
        (row["id"],),
    ).fetchall()
    disputes = [_format_dispute(d) for d in dispute_rows]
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
        "locked_targets": json.loads(row["locked_targets_json"]),
        "genesis_hash": row["genesis_hash"],
        "next_report_due": row["next_report_due"],
        "compliance_flag": evaluate_compliance_flag(row, len(disputes)),
        "waiting_period_until": row["waiting_period_until"],
        "delay_justifications": json.loads(row["delay_justifications_json"]),
        "dispute_count": len(disputes),
        "disputes": disputes,
        "created_at": row["created_at"],
        "latest_audit": _format_audit(latest),
    }


def create_project(data: dict) -> dict:
    project_id = f"SN-{uuid.uuid4().hex[:8].upper()}"
    now_dt = datetime.now(timezone.utc)
    now = now_dt.isoformat()
    budget = float(data["budget_inr"])

    initial_tranches = [
        {"name": "Mobilization", "pct": 30, "amount_inr": round(budget * 0.30, 2), "status": "RELEASED"},
        {"name": "Execution", "pct": 30, "amount_inr": round(budget * 0.30, 2), "status": "LOCKED"},
        {"name": "Survival", "pct": 40, "amount_inr": round(budget * 0.40, 2), "status": "LOCKED"},
    ]

    bbox_json = json.dumps(data["bbox"])
    locked_targets_json = json.dumps(data.get("locked_targets") or {}, sort_keys=True)
    genesis_hash = hashlib.sha256(
        f"{project_id}|{bbox_json}|{locked_targets_json}".encode("utf-8")
    ).hexdigest()
    next_report_due = (now_dt + timedelta(days=int(data.get("report_interval_days", 15)))).isoformat()

    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO projects (
                id, project_name, agency_name, contractor_name, budget_inr,
                audit_type, before_date, after_date, bbox_json, status, tranches_json,
                locked_targets_json, genesis_hash, next_report_due, compliance_flag,
                waiting_period_until, delay_justifications_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                bbox_json,
                "ESCROW_LOCKED",
                json.dumps(initial_tranches),
                locked_targets_json,
                genesis_hash,
                next_report_due,
                "COMPLIANT",
                None,
                "[]",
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
            "SELECT sha256_hash FROM audits ORDER BY timestamp DESC, rowid DESC LIMIT 1"
        ).fetchone()
        prev_hash = last_row["sha256_hash"] if last_row else "0" * 64

        dispute_count = conn.execute(
            "SELECT COUNT(*) AS cnt FROM disputes WHERE project_id = ?", (project_id,)
        ).fetchone()["cnt"]

        tranches = [dict(t) for t in audit_data["tranches"]]
        final_status = audit_data["status"]
        final_reason = audit_data["reason"]

        # If >= 3 citizen disputes exist, hold the 40% Survival tranche even if satellite passed
        if dispute_count >= 3 and final_status == "TRANCHE_RELEASED":
            final_status = "DISPUTE_HOLD"
            final_reason = (
                f"{final_reason} However, final 40% Survival tranche is paused due to "
                f"{dispute_count} citizen ground-truth disputes."
            )
            if tranches:
                tranches[-1]["status"] = "DISPUTE_HOLD"

        hash_payload = json.dumps(
            {
                "prev_hash": prev_hash,
                "audit_id": audit_id,
                "project_id": project_id,
                "status": final_status,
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
                final_status,
                final_reason,
                audit_data["cloud_free_pct"],
                json.dumps(audit_data["metrics"]),
                json.dumps(tranches),
                audit_data["before_img_b64"],
                audit_data["after_img_b64"],
                json.dumps(audit_data["overlays"]),
                audit_data["sentinel_scene_id"],
                prev_hash,
                sha256_hash,
                now,
            ),
        )
        if final_status == "TRANCHE_RELEASED":
            conn.execute(
                """
                UPDATE projects
                SET status = ?, tranches_json = ?, compliance_flag = 'COMPLIANT', waiting_period_until = NULL
                WHERE id = ?
                """,
                (final_status, json.dumps(tranches), project_id),
            )
        else:
            conn.execute(
                "UPDATE projects SET status = ?, tranches_json = ? WHERE id = ?",
                (final_status, json.dumps(tranches), project_id),
            )
        row = conn.execute("SELECT * FROM audits WHERE audit_id = ?", (audit_id,)).fetchone()
        return _format_audit(row)


def verify_audit_chain() -> dict:
    """Recomputes every SHA-256 audit link and project genesis seal to detect DB tampering."""
    with get_conn() as conn:
        audits = conn.execute("SELECT * FROM audits ORDER BY timestamp ASC, rowid ASC").fetchall()
        projects = conn.execute(
            "SELECT id, project_name, bbox_json, locked_targets_json, genesis_hash FROM projects"
        ).fetchall()

    tampered = []
    expected_prev = "0" * 64
    for row in audits:
        if row["prev_hash"] != expected_prev:
            tampered.append({
                "type": "CHAIN_LINK_BROKEN",
                "audit_id": row["audit_id"],
                "project_id": row["project_id"],
            })
        payload = json.dumps(
            {
                "prev_hash": row["prev_hash"],
                "audit_id": row["audit_id"],
                "project_id": row["project_id"],
                "status": row["status"],
                "metrics": json.loads(row["metrics_json"]),
                "sentinel_scene_id": row["sentinel_scene_id"],
                "timestamp": row["timestamp"],
            },
            sort_keys=True,
        ).encode("utf-8")
        recomputed = hashlib.sha256(payload).hexdigest()
        if recomputed != row["sha256_hash"]:
            tampered.append({
                "type": "AUDIT_HASH_MISMATCH",
                "audit_id": row["audit_id"],
                "project_id": row["project_id"],
            })
        expected_prev = row["sha256_hash"]

    for p in projects:
        if not p["genesis_hash"]:
            continue
        recomputed_gen = hashlib.sha256(
            f"{p['id']}|{p['bbox_json']}|{p['locked_targets_json']}".encode("utf-8")
        ).hexdigest()
        if recomputed_gen != p["genesis_hash"]:
            tampered.append({
                "type": "GENESIS_SEAL_TAMPERED",
                "project_id": p["id"],
                "project_name": p["project_name"],
            })

    return {
        "intact": len(tampered) == 0,
        "status": "CHAIN_INTACT" if not tampered else "TAMPERING_DETECTED",
        "audits_checked": len(audits),
        "projects_checked": len(projects),
        "head_hash": expected_prev if audits else None,
        "tampered_records": tampered,
    }


def _bbox_edge_distance_m(a: list[float], b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    dx_deg = max(0.0, ax1 - bx2, bx1 - ax2)
    dy_deg = max(0.0, ay1 - by2, by1 - ay2)
    mid_lat = (ay1 + ay2 + by1 + by2) / 4.0
    dx_m = dx_deg * 111_320.0 * math.cos(math.radians(mid_lat))
    dy_m = dy_deg * 111_320.0
    return math.hypot(dx_m, dy_m)


def check_polygon_overlap(
    new_bbox: list[float],
    agency_name: str | None = None,
    contractor_name: str | None = None,
) -> list[str]:
    """Detects >25% spatial overlap (Double-Billing) AND <=500m contract splitting (Salami-Slicing)."""
    warnings = []
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT id, project_name, agency_name, contractor_name, bbox_json, created_at FROM projects"
        ).fetchall()

    ax1, ay1, ax2, ay2 = new_bbox
    area_a = max((ax2 - ax1) * (ay2 - ay1), 1e-12)
    now = datetime.now(timezone.utc)
    agency_norm = (agency_name or "").strip().lower()
    contractor_norm = (contractor_name or "").strip().lower()

    for r in rows:
        b = json.loads(r["bbox_json"])
        bx1, by1, bx2, by2 = b
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        overlap_pct = 0.0
        if ix2 > ix1 and iy2 > iy1:
            inter = (ix2 - ix1) * (iy2 - iy1)
            area_b = max((bx2 - bx1) * (by2 - by1), 1e-12)
            overlap_pct = (inter / min(area_a, area_b)) * 100.0

        if overlap_pct >= 25.0:
            warnings.append(
                f"DOUBLE-BILLING RISK: {overlap_pct:.1f}% overlap with active contract {r['id']} ({r['project_name']})."
            )
            continue

        dist_m = _bbox_edge_distance_m(new_bbox, b)
        if dist_m <= 500.0:
            same_agency = bool(agency_norm and agency_norm == r["agency_name"].strip().lower())
            same_contractor = bool(contractor_norm and contractor_norm == r["contractor_name"].strip().lower())
            recent = (now - _parse_iso_utc(r["created_at"])).days <= 180
            if recent and (same_agency or same_contractor):
                who = "same contractor" if same_contractor else "same agency"
                warnings.append(
                    f"SALAMI-SLICING RISK: Site is {dist_m:.0f}m from recent contract {r['id']} "
                    f"({r['project_name']}) by {who} — possible tender-splitting."
                )

    return warnings


def get_contractor_trust(contractor_name: str) -> dict:
    """Computes live contractor reliability score and automatic blacklist status."""
    name = (contractor_name or "").strip()
    if not name:
        return {
            "contractor_name": "",
            "total_contracts": 0,
            "released": 0,
            "frozen": 0,
            "overdue": 0,
            "waiting": 0,
            "disputed": 0,
            "trust_score": 100,
            "risk_tier": "NEW_CONTRACTOR",
            "blacklisted": False,
            "reason": "No prior contract history on SatyaNetra.",
        }

    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM projects WHERE LOWER(TRIM(contractor_name)) = LOWER(?)",
            (name,),
        ).fetchall()
        dispute_counts = {}
        for r in rows:
            dispute_counts[r["id"]] = conn.execute(
                "SELECT COUNT(*) AS cnt FROM disputes WHERE project_id = ?", (r["id"],)
            ).fetchone()["cnt"]

    total = len(rows)
    if total == 0:
        return {
            "contractor_name": name,
            "total_contracts": 0,
            "released": 0,
            "frozen": 0,
            "overdue": 0,
            "waiting": 0,
            "disputed": 0,
            "trust_score": 100,
            "risk_tier": "NEW_CONTRACTOR",
            "blacklisted": False,
            "reason": "First-time contractor on SatyaNetra.",
        }

    released = sum(1 for r in rows if r["status"] == "TRANCHE_RELEASED")
    frozen = sum(1 for r in rows if r["status"] == "PAYMENT_FROZEN")
    waiting = sum(1 for r in rows if r["status"] == "WAITING_PERIOD")
    disputed = sum(1 for r in rows if dispute_counts.get(r["id"], 0) >= 3)
    overdue = sum(
        1 for r in rows if evaluate_compliance_flag(r, dispute_counts.get(r["id"], 0)).startswith("AUTO_FLAGGED")
    )

    score = max(0, min(100, 100 - (35 * frozen) - (20 * overdue) - (15 * disputed) - (10 * waiting) + (5 * released)))
    blacklisted = (frozen >= 2) or ((frozen + overdue) >= 3)
    risk_tier = "BLACKLISTED" if blacklisted else ("WATCHLIST" if score < 70 else "TRUSTED")
    reason = (
        f"BLACKLISTED: {frozen} frozen & {overdue} overdue contracts — new escrow awards blocked."
        if blacklisted
        else f"Score {score}/100 across {total} contract(s): {released} released, {frozen} frozen, {overdue} overdue."
    )

    return {
        "contractor_name": name,
        "total_contracts": total,
        "released": released,
        "frozen": frozen,
        "overdue": overdue,
        "waiting": waiting,
        "disputed": disputed,
        "trust_score": score,
        "risk_tier": risk_tier,
        "blacklisted": blacklisted,
        "reason": reason,
    }


def add_citizen_dispute(
    project_id: str,
    citizen_name: str,
    issue_type: str,
    description: str,
    lat: float | None = None,
    lon: float | None = None,
) -> dict | None:
    """Logs a citizen ground-truth quality flag; >= 3 flags automatically pause the 40% Survival tranche."""
    dispute_id = f"DSP-{uuid.uuid4().hex[:8].upper()}"
    now = datetime.now(timezone.utc).isoformat()

    with get_conn() as conn:
        row = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not row:
            return None

        conn.execute(
            """
            INSERT INTO disputes (dispute_id, project_id, citizen_name, issue_type, description, lat, lon, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (dispute_id, project_id, citizen_name.strip(), issue_type.strip(), description.strip(), lat, lon, now),
        )

        count = conn.execute(
            "SELECT COUNT(*) AS cnt FROM disputes WHERE project_id = ?", (project_id,)
        ).fetchone()["cnt"]

        if count >= 3 and row["status"] != "PAYMENT_FROZEN":
            tranches = json.loads(row["tranches_json"])
            if tranches:
                tranches[-1]["status"] = "DISPUTE_HOLD"
                tranches[-1]["state"] = "DISPUTE_HOLD"
            new_status = "DISPUTE_HOLD" if row["status"] == "TRANCHE_RELEASED" else row["status"]
            conn.execute(
                """
                UPDATE projects
                SET status = ?, tranches_json = ?, compliance_flag = 'CITIZEN_DISPUTE_HOLD'
                WHERE id = ?
                """,
                (new_status, json.dumps(tranches), project_id),
            )

        updated = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        return _format_project(updated, conn)


def submit_delay_justification(
    project_id: str, reason: str, proof_ref: str, days: int = 14, ai_triage: dict | None = None
) -> dict | None:
    now = datetime.now(timezone.utc)
    wp_until = (now + timedelta(days=days)).isoformat()
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not row:
            return None
        log = json.loads(row["delay_justifications_json"])
        log.append({
            "submitted_at": now.isoformat(),
            "reason": reason.strip(),
            "proof_ref": proof_ref.strip(),
            "waiting_period_until": wp_until,
            "ai_triage": ai_triage or {},
        })
        conn.execute(
            """
            UPDATE projects
            SET status = 'WAITING_PERIOD',
                compliance_flag = 'WAITING_PERIOD_ACTIVE',
                waiting_period_until = ?,
                next_report_due = ?,
                delay_justifications_json = ?
            WHERE id = ?
            """,
            (wp_until, wp_until, json.dumps(log), project_id),
        )
        updated = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        return _format_project(updated, conn)