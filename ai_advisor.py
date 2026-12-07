import json
import os
import requests

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434/api/chat")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:4b")


def _call_ollama_json(system_prompt: str, user_payload: dict, timeout: int = 8) -> dict | None:
    try:
        resp = requests.post(
            OLLAMA_URL,
            json={
                "model": OLLAMA_MODEL,
                "stream": False,
                "think": False,
                "format": "json",
                "keep_alive": "15m",
                "options": {"temperature": 0, "num_ctx": 2048},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": json.dumps(user_payload)},
                ],
            },
            timeout=timeout,
        )
        resp.raise_for_status()
        content = resp.json().get("message", {}).get("content", "")
        return json.loads(content)
    except Exception:
        return None


def generate_genesis_brief(profile: dict, cost: dict, overlap_warnings: list[str]) -> dict:
    """Explains the site's expected physical trajectory and flags genesis corruption risks."""
    system_prompt = (
        "You are SatyaNetra's civic infrastructure auditor. Given live Sentinel-2 baseline metrics, "
        "locked spectral targets, cost benchmark, and warnings, return ONLY valid JSON with keys: "
        "'expected_trajectory' (2 concise sentences on what physical changes must appear on satellite), "
        "'risk_level' ('LOW', 'MEDIUM', or 'HIGH'), and 'risk_note' (1 concise sentence)."
    )
    payload = {
        "medium": profile.get("label"),
        "baseline_means": profile.get("baseline_means"),
        "locked_thresholds": profile.get("locked_thresholds"),
        "footprint": cost.get("footprint"),
        "public_cost_band": cost.get("public_cost_band"),
        "variance_flag": cost.get("variance_flag"),
        "genesis_warnings": profile.get("genesis_warnings", []),
        "overlap_warnings": overlap_warnings,
    }
    ai_out = _call_ollama_json(system_prompt, payload)
    if ai_out and "expected_trajectory" in ai_out:
        ai_out["engine"] = f"Ollama ({OLLAMA_MODEL})"
        return ai_out

    # Deterministic fallback if Ollama is off or busy
    all_warnings = profile.get("genesis_warnings", []) + overlap_warnings
    high_risk = bool(all_warnings) or cost.get("variance_flag") == "BUDGET_INFLATION_ALERT"
    return {
        "expected_trajectory": profile.get("summary", "Monitors spectral compliance against locked genesis targets."),
        "risk_level": "HIGH" if high_risk else "LOW",
        "risk_note": all_warnings[0] if all_warnings else cost.get("variance_note", "Site baseline and budget align with norms."),
        "engine": "Deterministic Policy Engine",
    }


def triage_delay_justification(project_name: str, audit_type: str, reason: str, proof_ref: str) -> dict:
    """Triages a contractor's waiting-period excuse for stalling risk and citizen clarity."""
    system_prompt = (
        "You are a public infrastructure compliance officer evaluating a contractor's delay excuse. "
        "Return ONLY valid JSON with keys: 'stalling_risk' ('LOW', 'MEDIUM', or 'HIGH'), "
        "'proof_verifiable' (boolean), and 'citizen_summary' (1 neutral sentence for the public portal)."
    )
    ai_out = _call_ollama_json(
        system_prompt,
        {"project": project_name, "medium": audit_type, "reason": reason, "proof_ref": proof_ref},
    )
    if ai_out and "stalling_risk" in ai_out:
        ai_out["engine"] = f"Ollama ({OLLAMA_MODEL})"
        return ai_out

    has_ref = len(proof_ref.strip()) >= 6 and any(c.isdigit() for c in proof_ref)
    return {
        "stalling_risk": "LOW" if has_ref else "HIGH",
        "proof_verifiable": has_ref,
        "citizen_summary": (
            f"Contractor cited '{reason[:90]}' backed by reference '{proof_ref}'."
            if has_ref
            else f"Contractor cited '{reason[:90]}' without a verifiable external reference ID."
        ),
        "engine": "Deterministic Policy Engine",
    }


def generate_audit_narrative(project_name: str, audit_type: str, status: str, metrics: dict, reason: str) -> str:
    """Turns raw spectral deltas into a 2-sentence plain-English citizen finding."""
    system_prompt = (
        "Summarize this Sentinel-2 satellite audit for non-technical citizens in 2 crisp sentences. "
        "Return ONLY valid JSON with key 'narrative'."
    )
    ai_out = _call_ollama_json(
        system_prompt,
        {"project": project_name, "medium": audit_type, "status": status, "metrics": metrics, "reason": reason},
    )
    if ai_out and ai_out.get("narrative"):
        return str(ai_out["narrative"])
    return reason