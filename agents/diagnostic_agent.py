"""Diagnostic Agent — classifies *how* an anomaly window is shaped and maps
that shape to probable causes via the knowledge base (or a real LLM, if
configured — see llm_adapter.py)."""
import numpy as np

from agents.knowledge_base import ANOMALY_SIGNATURES
from agents.llm_adapter import get_llm_response


class DiagnosticAgent:
    def classify_shape(self, values: list) -> str:
        arr = np.asarray(values, dtype=float)
        if len(arr) < 3:
            return "spike"

        variance = float(np.var(arr))
        slope = float(np.polyfit(np.arange(len(arr)), arr, 1)[0])
        flatness = float(np.std(np.diff(arr)))

        if flatness < 0.05 and variance < 0.05:
            return "dropout"
        if abs(slope) > 0.15 and variance < 3.0:
            return "drift"
        if variance > 4.0 and abs(slope) < 0.1:
            return "oscillation"
        return "spike"

    def diagnose(self, chan_id: str, spacecraft: str, window) -> dict:
        shape = self.classify_shape(window.values)
        signature = ANOMALY_SIGNATURES[shape]

        # LLM plug-in point: if an API key is configured, let the model refine
        # the diagnosis text; otherwise fall back to the local knowledge base.
        llm_text = get_llm_response(
            prompt=(
                f"Channel {chan_id} on spacecraft {spacecraft} shows an anomaly "
                f"classified locally as '{signature['label']}' with peak z-score "
                f"{window.peak_zscore:.2f}. In under 40 words, give the single most "
                f"likely root cause for a mission-ops engineer."
            ),
            system="You are a spacecraft telemetry diagnostics assistant. Be concise and concrete.",
        )

        confidence = min(0.95, 0.5 + window.peak_zscore / 20)
        return {
            "chan_id": chan_id,
            "spacecraft": spacecraft,
            "window": (window.start, window.end),
            "shape": shape,
            "label": signature["label"],
            "probable_causes": signature["causes"],
            "llm_refined_cause": llm_text,  # None unless an API key is configured
            "confidence": round(confidence, 2),
            "base_severity": signature["base_severity"],
        }
