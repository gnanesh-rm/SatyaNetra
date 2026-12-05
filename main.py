import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from typing import Any, Literal
from pydantic import BaseModel, Field, field_validator

import db
import oracle

BASE_DIR = Path(__file__).parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="SatyaNetra — Satellite-Locked Civic Escrow", version="1.0.0")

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


class CreateProjectRequest(BaseModel):
    project_name: str = Field(..., min_length=2)
    agency_name: str = Field(default="Municipal Authority", min_length=1)
    contractor_name: str = Field(default="Assigned Contractor", min_length=1)
    budget_inr: float = Field(..., gt=0)
    audit_type: Literal["all", "vegetation", "water", "encroachment"] = "all"
    before_date: str
    after_date: str
    bbox: list[float] = Field(..., min_length=4, max_length=4)

    @field_validator("budget_inr", mode="before")
    @classmethod
    def clean_budget(cls, v: Any):
        if isinstance(v, str):
            v = v.replace("₹", "").replace(",", "").strip()
        return float(v)

    @field_validator("audit_type", mode="before")
    @classmethod
    def clean_audit_type(cls, v: Any):
        val = str(v or "all").strip().lower()
        aliases = {
            "plantation": "vegetation",
            "forest": "vegetation",
            "trees": "vegetation",
            "lake": "water",
            "desilting": "water",
            "concrete": "encroachment",
        }
        return aliases.get(val, val if val in ("all", "vegetation", "water", "encroachment") else "all")

    @field_validator("bbox", mode="before")
    @classmethod
    def clean_bbox(cls, v: Any):
        # Flatten [[a, b], [c, d]] if Leaflet sent nested bounds
        if isinstance(v, list) and len(v) == 2 and all(isinstance(x, (list, tuple)) for x in v):
            v = [v[0][0], v[0][1], v[1][0], v[1][1]]
        nums = [float(x) for x in v]
        if len(nums) != 4:
            raise ValueError("bbox must contain 4 numbers: [minLon, minLat, maxLon, maxLat]")
        # Auto-sort so drawing a box in any direction works
        lon1, lat1, lon2, lat2 = nums
        return [min(lon1, lon2), min(lat1, lat2), max(lon1, lon2), max(lat1, lat2)]


@app.post("/api/projects")
def create_project(payload: CreateProjectRequest):
    min_lon, min_lat, max_lon, max_lat = payload.bbox
    if min_lon == max_lon or min_lat == max_lat:
        raise HTTPException(status_code=422, detail="Drawn box has zero area. Drag to create a rectangle.")
    return db.create_project(payload.model_dump())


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


@app.post("/api/projects")
def create_project(payload: CreateProjectRequest):
    min_lon, min_lat, max_lon, max_lat = payload.bbox
    if min_lon >= max_lon or min_lat >= max_lat:
        raise HTTPException(status_code=422, detail="Invalid bounding box coordinates.")
    return db.create_project(payload.model_dump())


@app.get("/api/projects")
def get_projects(contractor: str | None = Query(default=None)):
    return db.list_projects(contractor=contractor)


@app.get("/api/projects/{project_id}")
def get_project_detail(project_id: str):
    project = db.get_project(project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found.")
    return project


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
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Sentinel-2 Oracle error: {exc}")

    saved_audit = db.record_audit(project_id, result)
    updated_project = db.get_project(project_id)

    # Return both top-level audit fields AND full updated project for seamless frontend compatibility
    return {**saved_audit, "project": updated_project}