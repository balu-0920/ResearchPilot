"""The research trace shown to the user: numbered, high-level actions, each with one plain sentence.

Built from step names, counts and the summaries the nodes wrote. It never contains model reasoning, prompts or raw tool
output, and nothing in it is produced by the model.
"""

_FALLBACK = {
    "clarification": "Asked for clarification",
    "answer_generation": "Generated the answer",
    "citation_building": "Built citations from the retrieved sources",
    "final_validation": "Validated the answer and its sources",
}


def _summary(entry: dict) -> str:
    if entry.get("summary"):
        return entry["summary"]
    text = _FALLBACK.get(entry["step"], entry["step"].replace("_", " ").capitalize())
    if entry["step"] == "citation_building" and entry.get("detail"):
        text = f"Built citations from {entry['detail']}".replace("1 sources", "1 source")
    if entry["step"] == "final_validation" and entry.get("status") == "retrying":
        text = "Asked for a corrected answer because validation failed"
    if entry["step"] == "answer_generation" and entry.get("detail") == "no evidence":
        text = "Found nothing to answer from"
    return text


def numbered_trace(trace: list[dict]) -> list[dict]:
    return [{"step": i, "action": t["step"], "status": t.get("status", "completed"), "summary": _summary(t)} for i, t in enumerate(trace, 1)]
