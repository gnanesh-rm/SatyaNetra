import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

import ai_advisor
import db
import oracle

BASE_DIR = Path(__file__).parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="SatyaNetra — Satellite-Locked Civic Escrow", version="2.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

db.init_db()

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


VALID_AUDIT_TYPES = ("all", "vegetation", "water", "encroachment", "road", "dam")
AUDIT_ALIASES = {
    "plantation": "vegetation",
    "afforestation": "vegetation",
    "forest": "vegetation",
    "trees": "vegetation",
    "lake": "water",
    "wetland": "water",
    "desilting": "water",
    "concrete": "encroachment",
    "highway": "road",
    "corridor": "road",
    "reservoir": "dam",
    "checkdam": "dam",
    "check-dam": "dam",
}


def _normalize_audit_type(v: Any) -> str:
    val = str(v or "all").strip().lower()
    return AUDIT_ALIASES.get(val, val if val in VALID_AUDIT_TYPES else "all")


def _normalize_bbox(v: Any) -> list[float]:
    if isinstance(v, list) and len(v) == 2 and all(isinstance(x, (list, tuple)) for x in v):
        v = [v[0][0], v[0][1], v[1][0], v[1][1]]
    nums = [float(x) for x in v]
    if len(nums) != 4:
        raise ValueError("bbox must contain 4 numbers: [minLon, minLat, maxLon, maxLat]")
    lon1, lat1, lon2, lat2 = nums
    return [min(lon1, lon2), min(lat1, lat2), max(lon1, lon2), max(lat1, lat2)]


def _attach_cost(project: dict) -> dict:
    project["cost_estimate"] = oracle.estimate_project_cost(
        bbox=project["bbox"],
        medium=project["audit_type"],
        allocated_budget_inr=project["budget_inr"],
    )
    project["contractor_trust"] = db.get_contractor_trust(project["contractor_name"])
    return project


class CreateProjectRequest(BaseModel):
    project_name: str = Field(..., min_length=2)
    agency_name: str = Field(default="Municipal Authority", min_length=1)
    contractor_name: str = Field(default="Assigned Contractor", min_length=1)
    budget_inr: float = Field(..., gt=0)
    audit_type: Literal["all", "vegetation", "water", "encroachment", "road", "dam"] = "all"
    before_date: str
    after_date: str
    bbox: list[float] = Field(..., min_length=4, max_length=4)
    locked_targets: dict[str, Any] | None = None
    report_interval_days: int = Field(default=15, ge=1, le=90)

    @field_validator("budget_inr", mode="before")
    @classmethod
    def clean_budget(cls, v: Any):
        if isinstance(v, str):
            v = v.replace("₹", "").replace(",", "").strip()
        return float(v)

    @field_validator("audit_type", mode="before")
    @classmethod
    def clean_audit_type(cls, v: Any):
        return _normalize_audit_type(v)

    @field_validator("bbox", mode="before")
    @classmethod
    def clean_bbox(cls, v: Any):
        return _normalize_bbox(v)


class GenesisCheckRequest(BaseModel):
    bbox: list[float] = Field(..., min_length=4, max_length=4)
    medium: str = "vegetation"
    baseline_date: str
    budget_inr: float | None = None
    agency_name: str | None = None
    contractor_name: str | None = None

    @field_validator("medium", mode="before")
    @classmethod
    def clean_medium(cls, v: Any):
        return _normalize_audit_type(v)

    @field_validator("bbox", mode="before")
    @classmethod
    def clean_bbox(cls, v: Any):
        return _normalize_bbox(v)


class DelayJustificationRequest(BaseModel):
    reason: str = Field(..., min_length=5)
    proof_ref: str = Field(..., min_length=3)
    grace_days: int = Field(default=14, ge=1, le=60)


class CitizenDisputeRequest(BaseModel):
    citizen_name: str = Field(..., min_length=2, max_length=80)
    issue_type: str = Field(default="Quality Defect", min_length=2, max_length=80)
    description: str = Field(..., min_length=5, max_length=500)
    lat: float | None = None
    lon: float | None = None


@app.get("/")
def serve_public_portal():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/authority")
def serve_authority_portal():
    return FileResponse(STATIC_DIR / "authority.html")


@app.get("/api/health")
def health_check():
    arch = platform.machine()
    node_label = "IBM Z LinuxONE (s390x)" if "s390" in arch.lower() else f"SatyaNetra Node ({arch})"
    return {
        "status": "online",
        "node": node_label,
        "sentinel_source": "Microsoft Planetary Computer (Sentinel-2 L2A)",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/api/ledger/verify")
def verify_ledger():
    return db.verify_audit_chain()


@app.get("/api/contractors/{contractor_name}/trust")
def contractor_trust(contractor_name: str):
    return db.get_contractor_trust(contractor_name)


@app.post("/api/projects/genesis-check")
def genesis_check(payload: GenesisCheckRequest):
    min_lon, min_lat, max_lon, max_lat = payload.bbox
    if min_lon >= max_lon or min_lat >= max_lat:
        raise HTTPException(status_code=422, detail="Drawn box has zero area. Drag to create a rectangle.")

    try:
        profile = oracle.predict_expected_profile(
            bbox=payload.bbox,
            medium=payload.medium,
            baseline_date=payload.baseline_date,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Genesis satellite check failed: {exc}")

    overlap_warnings = db.check_polygon_overlap(
        payload.bbox, agency_name=payload.agency_name, contractor_name=payload.contractor_name
    )
    trust = db.get_contractor_trust(payload.contractor_name or "")
    if trust["blacklisted"]:
        overlap_warnings.append(trust["reason"])
    elif trust["risk_tier"] == "WATCHLIST":
        overlap_warnings.append(f"CONTRACTOR WATCHLIST: {trust['reason']}")

    cost_estimate = oracle.estimate_project_cost(
        bbox=payload.bbox,
        medium=payload.medium,
        allocated_budget_inr=payload.budget_inr,
    )
    ai_brief = ai_advisor.generate_genesis_brief(profile, cost_estimate, overlap_warnings)
    return {
        "target_profile": profile,
        "overlap_warnings": overlap_warnings,
        "contractor_trust": trust,
        "cost_estimate": cost_estimate,
        "ai_brief": ai_brief,
    }


@app.post("/api/projects")
def create_project(payload: CreateProjectRequest):
    min_lon, min_lat, max_lon, max_lat = payload.bbox
    if min_lon >= max_lon or min_lat >= max_lat:
        raise HTTPException(status_code=422, detail="Drawn box has zero area. Drag to create a rectangle.")

    trust = db.get_contractor_trust(payload.contractor_name)
    if trust["blacklisted"]:
        raise HTTPException(status_code=403, detail=trust["reason"])

    overlap_warnings = db.check_polygon_overlap(
        payload.bbox, agency_name=payload.agency_name, contractor_name=payload.contractor_name
    )
    project = db.create_project(payload.model_dump())
    _attach_cost(project)
    project["overlap_warnings"] = overlap_warnings
    return project


@app.get("/api/projects")
def get_projects(contractor: str | None = Query(default=None)):
    projects = db.list_projects(contractor=contractor)
    return [_attach_cost(p) for p in projects]


@app.get("/api/projects/{project_id}")
def get_project_detail(project_id: str):
    project = db.get_project(project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found.")
    return _attach_cost(project)


@app.post("/api/projects/{project_id}/justify-delay")
def justify_project_delay(project_id: str, payload: DelayJustificationRequest):
    project = db.get_project(project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found.")
    triage = ai_advisor.triage_delay_justification(
        project["project_name"], project["audit_type"], payload.reason, payload.proof_ref
    )
    updated = db.submit_delay_justification(
        project_id, payload.reason, payload.proof_ref, payload.grace_days, ai_triage=triage
    )
    return _attach_cost(updated)


@app.post("/api/projects/{project_id}/dispute")
def submit_citizen_dispute(project_id: str, payload: CitizenDisputeRequest):
    updated = db.add_citizen_dispute(
        project_id=project_id,
        citizen_name=payload.citizen_name,
        issue_type=payload.issue_type,
        description=payload.description,
        lat=payload.lat,
        lon=payload.lon,
    )
    if not updated:
        raise HTTPException(status_code=404, detail="Project not found.")
    return _attach_cost(updated)


@app.post("/api/projects/{project_id}/audit")
def trigger_project_audit(project_id: str):
    project = db.get_project(project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found.")

    try:
        result = oracle.run_sentinel_audit(
            bbox=project["bbox"],
            before_date=project["before_date"],
            after_date=project["after_date"],
            audit_type=project["audit_type"],
            budget_inr=project["budget_inr"],
            locked_thresholds=project["locked_targets"],
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Sentinel-2 Oracle error: {exc}")

    saved_audit = db.record_audit(project_id, result)
    updated_project = _attach_cost(db.get_project(project_id))
    narrative = ai_advisor.generate_audit_narrative(
        project["project_name"],
        project["audit_type"],
        saved_audit["status"],
        saved_audit["metrics"],
        saved_audit["reason"],
    )

    return {**saved_audit, "ai_narrative": narrative, "project": updated_project}