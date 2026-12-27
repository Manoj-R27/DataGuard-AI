def build_alert(drift: dict, causes: list[dict], impact: dict) -> dict:
    score = drift["overall_score"]
    hard_violation = any(e["flagged"] and e["kind"] in {
        "schema-drift", "invalid-value", "category-contract"
    } for e in drift.get("columns", []))
    impact_alarm = (impact.get("mean_probability_shift") or 0) >= .1
    severity = "High" if hard_violation or score >= .35 or impact_alarm else "Medium" if drift["drifted"] else "Low"
    title = ("Data reliability issue detected" if drift["drifted"] else
             "Model prediction shift detected" if impact_alarm else "Batch healthy")
    message = causes[0]["signature"] if causes else (
        "Reference model prediction distribution changed" if impact_alarm else
        "No material drift detected")
    return {"severity": severity, "title": title, "message": message,
            "overall_score": score, "impact": impact}
