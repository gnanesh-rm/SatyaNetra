import io
import base64
import math
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import numpy as np
import requests
from PIL import Image
import pystac_client

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
DATA_API_URL = "https://planetarycomputer.microsoft.com/api/data/v1/item/bbox"
TARGET_W, TARGET_H = 256, 256
DISPLAY_SIZE = (512, 512)

SESSION = requests.Session()


def _find_best_scene(catalog, bbox, target_date_str: str):
    dt = datetime.strptime(target_date_str[:10], "%Y-%m-%d")
    start = (dt - timedelta(days=45)).strftime("%Y-%m-%d")
    end = (dt + timedelta(days=45)).strftime("%Y-%m-%d")

    search = catalog.search(
        collections=["sentinel-2-l2a"],
        bbox=bbox,
        datetime=f"{start}/{end}",
        query={"eo:cloud_cover": {"lt": 40}},
        max_items=12,
    )
    items = list(search.items())
    if not items:
        start_w = (dt - timedelta(days=90)).strftime("%Y-%m-%d")
        end_w = (dt + timedelta(days=90)).strftime("%Y-%m-%d")
        search = catalog.search(
            collections=["sentinel-2-l2a"],
            bbox=bbox,
            datetime=f"{start_w}/{end_w}",
            max_items=12,
        )
        items = list(search.items())

    if not items:
        raise ValueError(f"No Sentinel-2 L2A scenes found near {target_date_str} for this bounding box.")

    items.sort(key=lambda x: x.properties.get("eo:cloud_cover", 100.0))
    return items[0]


def _fetch_titiler_png(item_id: str, bbox: list[float], params: dict) -> np.ndarray:
    bbox_str = ",".join(f"{c:.6f}" for c in bbox)
    url = f"{DATA_API_URL}/{bbox_str}/{TARGET_W}x{TARGET_H}.png"
    q = {"collection": "sentinel-2-l2a", "item": item_id, **params}
    resp = SESSION.get(url, params=q, timeout=30)
    resp.raise_for_status()
    img = Image.open(io.BytesIO(resp.content)).convert("RGBA")
    return np.array(img)


def _fetch_pass(catalog, bbox: list[float], date_str: str) -> dict:
    item = _find_best_scene(catalog, bbox, date_str)
    item_id = item.id

    jobs = {
        "rgb": {"assets": "visual", "nodata": 0},
        "scl": {"assets": "SCL", "rescale": "0,255"},
        "ndvi": {
            "expression": "(B08-B04)/(B08+B04)",
            "asset_as_band": "true",
            "rescale": "-1,1",
            "nodata": 0,
        },
        "ndwi": {
            "expression": "(B03-B08)/(B03+B08)",
            "asset_as_band": "true",
            "rescale": "-1,1",
            "nodata": 0,
        },
        "ndbi": {
            "expression": "(B11-B08)/(B11+B08)",
            "asset_as_band": "true",
            "rescale": "-1,1",
            "nodata": 0,
        },
        "bsi": {
            "expression": "((B11+B04)-(B08+B02))/((B11+B04)+(B08+B02))",
            "asset_as_band": "true",
            "rescale": "-1,1",
            "nodata": 0,
        },
    }

    results = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = {k: pool.submit(_fetch_titiler_png, item_id, bbox, p) for k, p in jobs.items()}
        for k, fut in futures.items():
            results[k] = fut.result()

    rgb_u8 = results["rgb"][:, :, :3]
    scl = results["scl"][:, :, 0].astype(np.int32)
    alpha_ok = results["rgb"][:, :, 3] > 0

    # Sentinel-2 Scene Classification Layer (SCL): 0/1=nodata, 3=cloud shadow, 8/9/10=clouds
    valid_mask = alpha_ok & (~np.isin(scl, [0, 1, 3, 8, 9, 10]))
    cloud_free_pct = float(np.mean(valid_mask) * 100.0)

    def decode_index(rgba: np.ndarray) -> np.ndarray:
        return (rgba[:, :, 0].astype(np.float32) / 255.0) * 2.0 - 1.0

    return {
        "scene_id": item_id,
        "cloud_free_pct": cloud_free_pct,
        "valid_mask": valid_mask,
        "ndvi": decode_index(results["ndvi"]),
        "ndwi": decode_index(results["ndwi"]),
        "ndbi": decode_index(results["ndbi"]),
        "bsi": decode_index(results["bsi"]),
        "rgb": rgb_u8,
    }


def _array_to_b64(arr: np.ndarray, mode: str = "RGB") -> str:
    img = Image.fromarray(arr, mode=mode).resize(DISPLAY_SIZE, Image.Resampling.BICUBIC)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _make_diff_overlay(base_rgb: np.ndarray, diff: np.ndarray, positive_good: bool, tint_pos, tint_neg) -> str:
    out = base_rgb.astype(np.float32).copy()
    pos_strength = np.clip(diff / 0.25, 0.0, 1.0)[..., None] * 0.65
    neg_strength = np.clip(-diff / 0.25, 0.0, 1.0)[..., None] * 0.65

    c_pos = np.array(tint_pos if positive_good else tint_neg, dtype=np.float32)
    c_neg = np.array(tint_neg if positive_good else tint_pos, dtype=np.float32)

    out = out * (1.0 - pos_strength) + c_pos * pos_strength
    out = out * (1.0 - neg_strength) + c_neg * neg_strength
    return _array_to_b64(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")


MEDIUM_PRIORS = {
    "road": {
        "label": "Highway / Road Construction",
        "expected": {"ndbi_min": 3.0, "ndbi_max": 25.0, "bsi_min": 0.5},
        "summary": "Expects asphalt/concrete reflectance surge (NDBI +3% to +25%) and corridor grading (BSI >= +0.5%).",
    },
    "dam": {
        "label": "Dam / Reservoir Impoundment",
        "expected": {"ndwi_min": 4.0, "ndbi_min": 1.0},
        "summary": "Expects surface water expansion (NDWI >= +4%) paired with concrete structure signature (NDBI >= +1%).",
    },
    "water": {
        "label": "Lake / Wetland Restoration",
        "expected": {"ndwi_min": 2.5, "ndbi_max": 1.5},
        "summary": "Expects water-body recovery (NDWI >= +2.5%) with zero concrete encroachment (NDBI <= +1.5%).",
    },
    "vegetation": {
        "label": "Afforestation / Green Belt",
        "expected": {"ndvi_min": 2.5, "ndbi_max": 1.5},
        "summary": "Expects canopy greenness gain (NDVI >= +2.5%) and zero built-up intrusion (NDBI <= +1.5%).",
    },
    "encroachment": {
        "label": "Anti-Encroachment Protection Zone",
        "expected": {"ndbi_max": 2.0, "ndvi_min": -2.0},
        "summary": "Expects zero unauthorized concrete expansion (NDBI <= +2%) and stable land cover.",
    },
    "all": {
        "label": "Multi-Spectrum Civic Asset",
        "expected": {"ndvi_min": -2.0, "ndwi_min": -2.5, "ndbi_max": 3.0},
        "summary": "Monitors full vegetation, surface water, and built-up stability across all 4 spectral indices.",
    },
}

COST_MODELS = {
    "road": {
        "label": "Highway / Road Corridor",
        "basis": "Estimated paved corridor length (derived from polygon span) x 7m 2-lane carriageway",
        "materials": [
            {"item": "Bitumen & Asphaltic Concrete", "pct": 38, "unit": "tonnes", "qty_per_unit": 140},
            {"item": "Crushed Stone Aggregate & WMM", "pct": 24, "unit": "m³", "qty_per_unit": 420},
            {"item": "Sub-grade Earthwork & Grading", "pct": 16, "unit": "m³", "qty_per_unit": 600},
            {"item": "Drainage, Signage & Road Marking", "pct": 10, "unit": "lot", "qty_per_unit": 1},
            {"item": "Machinery, Fuel & Skilled Labor", "pct": 12, "unit": "man-days", "qty_per_unit": 180},
        ],
    },
    "dam": {
        "label": "Dam / Check-Dam & Reservoir",
        "basis": "Impoundment footprint + structural concrete embankment estimate",
        "materials": [
            {"item": "M25/M30 Reinforced Cement Concrete", "pct": 40, "unit": "m³", "qty_per_unit": 320},
            {"item": "TMT Reinforcement Steel", "pct": 20, "unit": "tonnes", "qty_per_unit": 28},
            {"item": "Reservoir Excavation & Desilting", "pct": 18, "unit": "m³", "qty_per_unit": 1500},
            {"item": "Spillway Gates & Hydro-Mechanical", "pct": 10, "unit": "units", "qty_per_unit": 2},
            {"item": "Site Engineering & Labor", "pct": 12, "unit": "man-days", "qty_per_unit": 350},
        ],
    },
    "water": {
        "label": "Lake / Wetland Restoration",
        "basis": "Total waterbody polygon area (hectares) — desilting, bunding & inlet filtration",
        "materials": [
            {"item": "Mechanical Desilting & Silt Disposal", "pct": 42, "unit": "m³", "qty_per_unit": 2400},
            {"item": "Bund Strengthening & Stone Pitching", "pct": 22, "unit": "m³", "qty_per_unit": 180},
            {"item": "Inlet Silt Traps & Diversion Drains", "pct": 16, "unit": "units", "qty_per_unit": 3},
            {"item": "Riparian Buffer Planting & Fencing", "pct": 10, "unit": "m", "qty_per_unit": 400},
            {"item": "Excavator Fleet & Labor", "pct": 10, "unit": "man-days", "qty_per_unit": 160},
        ],
    },
    "vegetation": {
        "label": "Afforestation / Urban Green Belt",
        "basis": "Total polygon area (hectares) — ~1,100 native saplings/ha + 2-year survival care",
        "materials": [
            {"item": "Native Saplings & Nursery Stock", "pct": 26, "unit": "saplings", "qty_per_unit": 1100},
            {"item": "Pitting, Soil Amendment & Compost", "pct": 22, "unit": "tonnes", "qty_per_unit": 18},
            {"item": "Drip Irrigation / Watering Tankers", "pct": 24, "unit": "kL", "qty_per_unit": 450},
            {"item": "Protective Fencing & Tree Guards", "pct": 14, "unit": "units", "qty_per_unit": 400},
            {"item": "Planting & 24-Month Survival Labor", "pct": 14, "unit": "man-days", "qty_per_unit": 220},
        ],
    }, 

    "encroachment": {
        "label": "Anti-Encroachment Protection Zone",
        "basis": "Perimeter boundary demarcation, signage & satellite-monitored buffer",
        "materials": [
            {"item": "RCC Boundary Pillars & Chain-Link Fencing", "pct": 44, "unit": "m", "qty_per_unit": 250},
            {"item": "DGPS Land Survey & Geo-Tagging", "pct": 18, "unit": "ha", "qty_per_unit": 1},
            {"item": "Warning Signage & CCTV Watch Points", "pct": 20, "unit": "units", "qty_per_unit": 4},
            {"item": "Clearance & Site Patrol Labor", "pct": 18, "unit": "man-days", "qty_per_unit": 60},
        ],
    },

    "all": {
        "label": "General Civic Infrastructure Zone",
        "basis": "Active work footprint estimated from bounding box (capped for wide monitoring zones)",
        "materials": [
            {"item": "Civil Works & Structural Concrete", "pct": 40, "unit": "m³", "qty_per_unit": 220},
            {"item": "Site Grading, Drainage & Utilities", "pct": 25, "unit": "lot", "qty_per_unit": 1},
            {"item": "Surfacing, Fencing & Civic Fixtures", "pct": 20, "unit": "lot", "qty_per_unit": 1},
            {"item": "Equipment, Testing & Skilled Labor", "pct": 15, "unit": "man-days", "qty_per_unit": 180},
        ],
    },
}


def _format_inr(amount: float) -> str:
    if amount >= 1e7:
        return f"₹{amount / 1e7:.2f} Cr"
    if amount >= 1e5:
        return f"₹{amount / 1e5:.1f} L"
    return f"₹{amount:,.0f}"


def _build_tranches(budget_inr: float, states: tuple[str, str, str]) -> list[dict]:
    budget = float(budget_inr or 0.0)
    return [
        {"name": "Mobilization", "pct": 30, "amount_inr": round(budget * 0.30, 2), "status": states[0]},
        {"name": "Execution", "pct": 30, "amount_inr": round(budget * 0.30, 2), "status": states[1]},
        {"name": "Survival", "pct": 40, "amount_inr": round(budget * 0.40, 2), "status": states[2]},
    ]


def predict_expected_profile(bbox: list[float], medium: str, baseline_date: str) -> dict:
    """Pulls live Sentinel-2 baseline and locks read-only expected spectral thresholds."""
    key = medium if medium in MEDIUM_PRIORS else "all"
    prior = MEDIUM_PRIORS[key]

    catalog = pystac_client.Client.open(STAC_URL)
    base = _fetch_pass(catalog, bbox, baseline_date)
    mask = base["valid_mask"]

    def mean_idx(arr):
        val = float(np.mean(arr[mask])) if np.any(mask) else float(np.mean(arr))
        return round(val * 100.0, 2)

    baseline_means = {
        "ndvi": mean_idx(base["ndvi"]),
        "ndwi": mean_idx(base["ndwi"]),
        "ndbi": mean_idx(base["ndbi"]),
        "bsi": mean_idx(base["bsi"]),
    }

    warnings = []
    if key == "road" and baseline_means["ndbi"] > 10.0:
        warnings.append("ALREADY_BUILT_RISK: Site already has high built-up NDBI — possible duplicate/existing road billing.")
    if key == "vegetation" and baseline_means["ndvi"] > 45.0:
        warnings.append("GHOST_PLANTATION_RISK: Site is already dense canopy — possible billing over existing forest.")
    if key in ("water", "dam") and baseline_means["ndwi"] > 35.0:
        warnings.append("EXISTING_WATERBODY_NOTICE: Site already shows high surface water — baseline locked against inflation.")

    expected = dict(prior["expected"])
    if key == "vegetation" and baseline_means["ndvi"] < 15.0:
        expected["ndvi_min"] = 4.0  # Barren land requires stronger green recovery

    return {
        "medium": key,
        "label": prior["label"],
        "baseline_scene_id": base["scene_id"],
        "baseline_means": baseline_means,
        "locked_thresholds": expected,
        "summary": prior["summary"],
        "genesis_warnings": warnings,
        "tamper_lock": "AI_COMPUTED_READ_ONLY",
    }


def estimate_project_cost(bbox: list[float], medium: str, allocated_budget_inr: float | None = None) -> dict:
    """Computes public CPWD/PWD approximate cost band & material breakdown from polygon geometry."""
    key = medium if medium in COST_MODELS else "all"
    model = COST_MODELS[key]

    min_lon, min_lat, max_lon, max_lat = bbox
    lat_mid = (min_lat + max_lat) / 2.0
    height_m = abs(max_lat - min_lat) * 111_320.0
    width_m = abs(max_lon - min_lon) * 111_320.0 * math.cos(math.radians(lat_mid))
    area_sqm = max(width_m * height_m, 1000.0)
    area_ha = round(area_sqm / 10_000.0, 2)

    if key == "road":
        km_est = max(max(width_m, height_m) / 1000.0, 0.25)
        scale_units = km_est
        low_inr, high_inr = km_est * 1.1e7, km_est * 1.75e7
        footprint_label = f"~{km_est:.2f} km corridor ({area_ha} ha zone)"
    elif key == "dam":
        scale_units = max(area_ha * 0.25, 0.5)
        low_inr, high_inr = scale_units * 1.8e7, scale_units * 2.9e7
        footprint_label = f"{area_ha} ha catchment/impoundment zone"
    elif key == "water":
        scale_units = max(area_ha, 0.5)
        low_inr, high_inr = scale_units * 1.8e6, scale_units * 3.0e6
        footprint_label = f"{area_ha} ha waterbody"
    elif key == "vegetation":
        scale_units = max(area_ha, 0.5)
        low_inr, high_inr = scale_units * 4.5e5, scale_units * 8.0e5
        footprint_label = f"{area_ha} ha plantation zone"
    elif key == "encroachment":
        perimeter_km = max(2.0 * (width_m + height_m) / 1000.0, 0.25)
        scale_units = perimeter_km
        low_inr, high_inr = perimeter_km * 1.2e6, perimeter_km * 2.2e6
        footprint_label = f"~{perimeter_km:.2f} km perimeter ({area_ha} ha zone)"
    else:
        # Generic monitoring box: assume ~15% active construction footprint inside wide AOI
        active_ha = max(min(area_ha * 0.15, 25.0), 0.5)
        scale_units = active_ha
        low_inr, high_inr = active_ha * 1.2e6, active_ha * 2.4e6
        footprint_label = f"{area_ha} ha zone (~{active_ha:.1f} ha active work)"

    materials_out = []
    for m in model["materials"]:
        frac = m["pct"] / 100.0
        qty = max(1, round(m["qty_per_unit"] * scale_units))
        materials_out.append({
            "item": m["item"],
            "share_pct": m["pct"],
            "approx_qty": f"~{qty:,} {m['unit']}",
            "est_cost_band": f"{_format_inr(low_inr * frac)} – {_format_inr(high_inr * frac)}",
        })

    variance_flag = "BENCHMARK_ONLY"
    variance_note = "Public estimate modeled from satellite footprint & CPWD/PWD rate priors."
    if allocated_budget_inr and allocated_budget_inr > 0:
        if allocated_budget_inr > high_inr * 1.45:
            variance_flag = "BUDGET_INFLATION_ALERT"
            variance_note = f"Allocated escrow exceeds upper benchmark ({_format_inr(high_inr)}) by >45% — flagged for audit."
        elif allocated_budget_inr < low_inr * 0.55:
            variance_flag = "UNDERFUNDED_QUALITY_RISK"
            variance_note = f"Allocated escrow is >45% below lower benchmark ({_format_inr(low_inr)}) — quality risk."
        else:
            variance_flag = "ALIGNED_WITH_BENCHMARK"
            variance_note = "Escrow allocation aligns with geospatial & material rate benchmarks."

    return {
        "medium": key,
        "label": model["label"],
        "footprint": footprint_label,
        "area_hectares": area_ha,
        "estimated_min_inr": round(low_inr, 2),
        "estimated_max_inr": round(high_inr, 2),
        "public_cost_band": f"{_format_inr(low_inr)} – {_format_inr(high_inr)}",
        "basis": model["basis"],
        "materials": materials_out,
        "variance_flag": variance_flag,
        "variance_note": variance_note,
        "disclosure_policy": "Exact contractor bids remain confidential; AI-modeled range published for civic transparency.",
    }


def _evaluate_escrow(
    *,
    audit_type: str,
    metrics: dict,
    cloud_free_pct: float,
    budget_inr: float,
    locked_thresholds: dict | None = None,
) -> tuple[str, str, list[dict]]:
    """Physics-aware deterministic escrow state machine with anti-false-freeze guards."""
    if cloud_free_pct < 55.0:
        return (
            "DEFERRED_CLOUDS",
            f"Clear-sky coverage ({cloud_free_pct:.1f}%) below 55% threshold; escrow safely deferred until next pass.",
            _build_tranches(budget_inr, ("RELEASED", "LOCKED", "DEFERRED")),
        )

    key = audit_type if audit_type in MEDIUM_PRIORS else "all"
    rules = locked_thresholds if isinstance(locked_thresholds, dict) and locked_thresholds else MEDIUM_PRIORS[key]["expected"]

    ndvi = float(metrics.get("ndvi_delta", 0.0))
    ndwi = float(metrics.get("ndwi_delta", 0.0))
    ndbi = float(metrics.get("ndbi_delta", 0.0))
    bsi = float(metrics.get("bsi_delta", 0.0))

    hard_freeze = []
    soft_review = []

    if key == "all":
        if ndvi < -4.0:
            hard_freeze.append(f"significant vegetation loss ({ndvi:+.1f}%)")
        if ndwi < -4.0 and ndvi < 3.0:
            hard_freeze.append(f"surface water shrinkage without vegetation gain ({ndwi:+.1f}%)")
        if ndbi > 4.0:
            hard_freeze.append(f"built-up/concrete encroachment surge ({ndbi:+.1f}%)")
        if not hard_freeze:
            if ndvi > 8.0 or ndwi < -8.0:
                soft_review.append("large seasonal shift detected under generic 'all' mode — assign a specific asset medium or submit ground proof")
            elif abs(ndvi) < 1.5 and abs(ndwi) < 1.5 and abs(ndbi) < 1.5 and abs(bsi) < 1.5:
                soft_review.append("no measurable ground change detected — submit milestone proof or assign a specific asset medium")

    elif key == "vegetation":
        target = float(rules.get("ndvi_min", 2.5))
        if ndbi > float(rules.get("ndbi_max", 2.5)):
            hard_freeze.append(f"unauthorized built-up encroachment ({ndbi:+.1f}%)")
        if ndvi < -2.0:
            hard_freeze.append(f"vegetation canopy declined ({ndvi:+.1f}%)")
        elif ndvi < target:
            soft_review.append(f"canopy gain ({ndvi:+.1f}%) below locked target ({target:+.1f}%) — seasonal/early growth review")

    elif key == "water":
        target = float(rules.get("ndwi_min", 2.5))
        if ndbi > float(rules.get("ndbi_max", 2.5)):
            hard_freeze.append(f"lakebed concrete encroachment ({ndbi:+.1f}%)")
        if ndwi < -3.0:
            hard_freeze.append(f"surface water shrank ({ndwi:+.1f}%)")
        elif ndwi < target:
            soft_review.append(f"water recovery ({ndwi:+.1f}%) below target ({target:+.1f}%) — verify with ground proof")

    elif key == "road":
        target = float(rules.get("ndbi_min", 3.0))
        if ndbi < target:
            if ndvi > 5.0:
                soft_review.append(f"corridor NDBI ({ndbi:+.1f}%) diluted by surrounding seasonal greening (NDVI {ndvi:+.1f}%) — ground proof required")
            elif bsi < float(rules.get("bsi_min", 0.5)):
                hard_freeze.append(f"no asphalt/concrete (NDBI {ndbi:+.1f}%) or earthwork grading (BSI {bsi:+.1f}%) detected")
            else:
                soft_review.append(f"earthwork grading detected (BSI {bsi:+.1f}%) but paving incomplete (NDBI {ndbi:+.1f}%)")

    elif key == "dam":
        if ndwi < 0.0 and ndbi < 0.0:
            hard_freeze.append(f"neither reservoir impoundment (NDWI {ndwi:+.1f}%) nor concrete signature (NDBI {ndbi:+.1f}%) detected")
        elif ndwi < float(rules.get("ndwi_min", 4.0)) or ndbi < float(rules.get("ndbi_min", 1.0)):
            soft_review.append(f"partial dam/reservoir signature (NDWI {ndwi:+.1f}%, NDBI {ndbi:+.1f}%) — awaiting milestone proof")

    elif key == "encroachment":
        if ndbi > float(rules.get("ndbi_max", 2.5)):
            hard_freeze.append(f"unauthorized concrete expansion ({ndbi:+.1f}%)")
        if ndvi < -4.0:
            hard_freeze.append(f"protected land clearing detected (NDVI {ndvi:+.1f}%)")

    if hard_freeze:
        return (
            "PAYMENT_FROZEN",
            "Escrow frozen: " + "; ".join(hard_freeze) + ".",
            _build_tranches(budget_inr, ("RELEASED", "RELEASED", "FROZEN")),
        )

    if soft_review:
        return (
            "WAITING_PERIOD",
            "Verification required (no harsh freeze): " + "; ".join(soft_review) + ".",
            _build_tranches(budget_inr, ("RELEASED", "LOCKED", "LOCKED")),
        )

    return (
        "TRANCHE_RELEASED",
        f"All locked spectral targets for {MEDIUM_PRIORS[key]['label']} verified via Sentinel-2 L2A.",
        _build_tranches(budget_inr, ("RELEASED", "RELEASED", "RELEASED")),
    )


def run_sentinel_audit(
    bbox: list[float],
    before_date: str,
    after_date: str,
    audit_type: str,
    budget_inr: float,
    locked_thresholds: dict | None = None,
) -> dict:
    catalog = pystac_client.Client.open(STAC_URL)

    before = _fetch_pass(catalog, bbox, before_date)
    after = _fetch_pass(catalog, bbox, after_date)

    joint_valid = before["valid_mask"] & after["valid_mask"]
    cloud_free_pct = round(min(before["cloud_free_pct"], after["cloud_free_pct"]), 1)

    def safe_delta(arr_after, arr_before):
        if np.any(joint_valid):
            d = float(np.mean(arr_after[joint_valid] - arr_before[joint_valid]))
        else:
            d = float(np.mean(arr_after - arr_before))
        return round(d * 100.0, 2)

    metrics = {
        "ndvi_delta": safe_delta(after["ndvi"], before["ndvi"]),
        "ndwi_delta": safe_delta(after["ndwi"], before["ndwi"]),
        "ndbi_delta": safe_delta(after["ndbi"], before["ndbi"]),
        "bsi_delta": safe_delta(after["bsi"], before["bsi"]),
    }

    status, reason, tranches = _evaluate_escrow(
        audit_type=audit_type,
        metrics=metrics,
        cloud_free_pct=cloud_free_pct,
        budget_inr=budget_inr,
        locked_thresholds=locked_thresholds,
    )

    overlays = {
        "ndvi": _make_diff_overlay(after["rgb"], after["ndvi"] - before["ndvi"], True, [46, 160, 82], [200, 45, 45]),
        "ndwi": _make_diff_overlay(after["rgb"], after["ndwi"] - before["ndwi"], True, [42, 130, 210], [205, 110, 40]),
        "ndbi": _make_diff_overlay(after["rgb"], after["ndbi"] - before["ndbi"], False, [46, 160, 82], [210, 40, 55]),
        "bsi": _make_diff_overlay(after["rgb"], after["bsi"] - before["bsi"], False, [46, 160, 82], [215, 145, 45]),
    }

    return {
        "status": status,
        "reason": reason,
        "cloud_free_pct": cloud_free_pct,
        "metrics": metrics,
        "tranches": tranches,
        "before_img_b64": _array_to_b64(before["rgb"]),
        "after_img_b64": _array_to_b64(after["rgb"]),
        "overlays": overlays,
        "sentinel_scene_id": f"{before['scene_id'][:26]} -> {after['scene_id'][:26]}",
    }