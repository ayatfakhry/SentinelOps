from agents.planner_agent import PlannerAgent


def _diagnosis(label, confidence, base_severity):
    return {
        "chan_id": "X-1",
        "spacecraft": "SMAP",
        "window": (0, 10),
        "shape": "spike",
        "label": label,
        "probable_causes": ["some cause"],
        "llm_refined_cause": None,
        "confidence": confidence,
        "base_severity": base_severity,
    }


def test_low_severity_point_anomaly_does_not_need_approval(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    diagnosis = _diagnosis("Point anomaly (sharp transient spike/dip)", confidence=0.6, base_severity=2)
    plan = PlannerAgent().plan(diagnosis)
    assert plan["needs_human_approval"] is False
    assert plan["severity"] == 2


def test_dropout_always_needs_human_approval(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    diagnosis = _diagnosis("Signal dropout (flatlined / zero variance)", confidence=0.6, base_severity=5)
    plan = PlannerAgent().plan(diagnosis)
    assert plan["needs_human_approval"] is True


def test_high_confidence_escalates_severity_by_one(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    diagnosis = _diagnosis("Point anomaly (sharp transient spike/dip)", confidence=0.9, base_severity=2)
    plan = PlannerAgent().plan(diagnosis)
    assert plan["severity"] == 3  # base 2 + 1 for high confidence
