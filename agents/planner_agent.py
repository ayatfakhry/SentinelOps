"""Planner Agent — turns a diagnosis into a concrete recommended action,
using the mission-ops runbook decision table."""
from agents.knowledge_base import RUNBOOK
from agents.llm_adapter import get_llm_response


class PlannerAgent:
    def plan(self, diagnosis: dict) -> dict:
        entry = RUNBOOK[diagnosis["label"]]
        severity = diagnosis["base_severity"]
        # escalate severity if the model's own confidence is high
        if diagnosis["confidence"] > 0.85:
            severity = min(5, severity + 1)

        action_text = entry["action"]
        llm_text = get_llm_response(
            prompt=(
                f"Given this diagnosis: {diagnosis['label']}, probable cause: "
                f"{diagnosis['probable_causes'][0]}, severity {severity}/5. "
                f"In under 30 words, refine the recommended mission-ops action: "
                f"'{action_text}'."
            ),
            system="You are a mission-ops planning assistant. Be concrete and operational.",
        )

        return {
            "recommended_action": llm_text or action_text,
            "needs_human_approval": entry["needs_human_approval"] or severity >= 4,
            "severity": severity,
        }
