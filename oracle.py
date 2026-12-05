import io
import base64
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


def _evaluate_escrow(audit_type: str, metrics: dict, cloud_free_pct: float, budget_inr: float):
    t1 = round(budget_inr * 0.30, 2)
    t2 = round(budget_inr * 0.30, 2)
    t3 = round(budget_inr * 0.40, 2)

    if cloud_free_pct < 55.0:
        return (
            "DEFERRED_CLOUDS",
            f"Cloud-free coverage is {cloud_free_pct:.1f}% (<55% threshold). Escrow held safely until next clear Sentinel-2 pass.",
            [
                {"name": "Mobilization", "pct": 30, "amount_inr": t1, "state": "RELEASED"},
                {"name": "Execution", "pct": 30, "amount_inr": t2, "state": "LOCKED"},
                {"name": "Survival", "pct": 40, "amount_inr": t3, "state": "LOCKED"},
            ],
        )

    ndvi = metrics["ndvi_delta"]
    ndwi = metrics["ndwi_delta"]
    ndbi = metrics["ndbi_delta"]
    bsi = metrics["bsi_delta"]

    frozen_reasons = []
    if audit_type in ("all", "vegetation") and ndvi < -2.0:
        frozen_reasons.append(f"vegetation canopy dropped ({ndvi:+.1f}%)")
    if audit_type in ("all", "water") and ndwi < -2.5:
        frozen_reasons.append(f"surface water index declined ({ndwi:+.1f}%)")
    if audit_type in ("all", "encroachment") and ndbi > 3.0:
        frozen_reasons.append(f"unauthorized built-up concrete surged ({ndbi:+.1f}%)")
    if audit_type == "all" and bsi > 5.0 and ndvi < 0:
        frozen_reasons.append(f"bare soil clearing detected ({bsi:+.1f}%)")

    if frozen_reasons:
        reason = "Escrow frozen automatically: " + "; ".join(frozen_reasons) + "."
        return (
            "PAYMENT_FROZEN",
            reason,
            [
                {"name": "Mobilization", "pct": 30, "amount_inr": t1, "state": "RELEASED"},
                {"name": "Execution", "pct": 30, "amount_inr": t2, "state": "RELEASED"},
                {"name": "Survival", "pct": 40, "amount_inr": t3, "state": "FROZEN"},
            ],
        )

    reason = (
        f"Space verification passed ({cloud_free_pct:.1f}% clear). "
        f"NDVI {ndvi:+.1f}%, NDWI {ndwi:+.1f}%, NDBI {ndbi:+.1f}% within contract thresholds."
    )
    return (
        "TRANCHE_RELEASED",
        reason,
        [
            {"name": "Mobilization", "pct": 30, "amount_inr": t1, "state": "RELEASED"},
            {"name": "Execution", "pct": 30, "amount_inr": t2, "state": "RELEASED"},
            {"name": "Survival", "pct": 40, "amount_inr": t3, "state": "RELEASED"},
        ],
    )


def run_sentinel_audit(
    bbox: list[float],
    before_date: str,
    after_date: str,
    audit_type: str,
    budget_inr: float,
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

    status, reason, tranches = _evaluate_escrow(audit_type, metrics, cloud_free_pct, budget_inr)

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