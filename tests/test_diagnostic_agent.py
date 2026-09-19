import numpy as np

from agents.diagnostic_agent import DiagnosticAgent
from agents.monitor_agent import AnomalyWindow


def test_classify_shape_dropout():
    flat = [0.001, -0.001, 0.0005, 0.0, 0.001] * 4
    agent = DiagnosticAgent()
    assert agent.classify_shape(flat) == "dropout"


def test_classify_shape_drift():
    drift = list(np.linspace(0, 5, 30))  # steady, low-variance ramp
    agent = DiagnosticAgent()
    assert agent.classify_shape(drift) == "drift"


def test_classify_shape_oscillation():
    rng = np.random.default_rng(2)
    noisy = list(rng.normal(0, 3, 30))  # high variance, no trend
    agent = DiagnosticAgent()
    assert agent.classify_shape(noisy) == "oscillation"


def test_diagnose_returns_expected_fields(monkeypatch):
    # force the local fallback path regardless of the environment this runs in
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    window = AnomalyWindow(start=10, end=14, peak_zscore=6.0, values=[0, 5, -5, 0.2])
    agent = DiagnosticAgent()
    diagnosis = agent.diagnose("P-1", "SMAP", window)

    for key in ("chan_id", "spacecraft", "window", "shape", "label",
                "probable_causes", "confidence", "base_severity"):
        assert key in diagnosis
    assert diagnosis["llm_refined_cause"] is None  # no API key configured
    assert 0.0 <= diagnosis["confidence"] <= 0.95
