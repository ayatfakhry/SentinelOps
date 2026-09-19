"""Report Agent — compiles the Monitor/Diagnostic/Planner outputs into a
single human-readable incident report and appends it to the incident log."""
import datetime
import os

OUTPUTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")


class ReportAgent:
    def compile_report(self, diagnosis: dict, plan: dict, approved: bool | None = None) -> str:
        ts = datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
        causes = "\n".join(f"  - {c}" for c in diagnosis["probable_causes"])
        approval_line = (
            "PENDING human review" if approved is None
            else ("APPROVED" if approved else "REJECTED — action not executed")
        )

        report = f"""# Incident Report — {diagnosis['chan_id']} ({diagnosis['spacecraft']})
Generated: {ts}

## Detection
- Channel: {diagnosis['chan_id']} | Spacecraft: {diagnosis['spacecraft']}
- Window (timestep index): {diagnosis['window'][0]} – {diagnosis['window'][1]}
- Classified shape: {diagnosis['shape']}

## Diagnosis
- {diagnosis['label']}
- Confidence: {diagnosis['confidence']}
- Probable causes (ranked):
{causes}
{"- LLM-refined cause: " + diagnosis['llm_refined_cause'] if diagnosis.get('llm_refined_cause') else "- (local knowledge-base reasoning; no LLM API key configured)"}

## Recommended Action
- {plan['recommended_action']}
- Severity: {plan['severity']}/5
- Human approval required: {plan['needs_human_approval']}
- Approval status: {approval_line}
"""
        return report

    def save(self, report_text: str, chan_id: str) -> str:
        os.makedirs(OUTPUTS_DIR, exist_ok=True)
        ts = datetime.datetime.now(datetime.UTC).strftime("%Y%m%dT%H%M%S")
        path = os.path.join(OUTPUTS_DIR, f"incident_{chan_id}_{ts}.md")
        with open(path, "w") as f:
            f.write(report_text)
        return path
