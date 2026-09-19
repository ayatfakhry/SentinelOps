import os

from agents.report_agent import ReportAgent


def _diagnosis():
    return {
        "chan_id": "P-1", "spacecraft": "SMAP", "window": (10, 20), "shape": "spike",
        "label": "Point anomaly (sharp transient spike/dip)",
        "probable_causes": ["Sensor glitch / bit-flip in the ADC read"],
        "llm_refined_cause": None, "confidence": 0.8, "base_severity": 2,
    }


def _plan(needs_approval=False):
    return {"recommended_action": "Log the event.", "needs_human_approval": needs_approval, "severity": 2}


def test_compile_report_contains_key_sections():
    report = ReportAgent().compile_report(_diagnosis(), _plan())
    assert "P-1" in report
    assert "Point anomaly" in report
    assert "Sensor glitch" in report
    assert "Severity: 2/5" in report


def test_compile_report_shows_pending_when_approved_is_none():
    report = ReportAgent().compile_report(_diagnosis(), _plan(needs_approval=True), approved=None)
    assert "PENDING human review" in report


def test_compile_report_shows_rejected():
    report = ReportAgent().compile_report(_diagnosis(), _plan(needs_approval=True), approved=False)
    assert "REJECTED" in report


def test_save_writes_a_file(tmp_path, monkeypatch):
    import agents.report_agent as ra
    monkeypatch.setattr(ra, "OUTPUTS_DIR", str(tmp_path))
    agent = ReportAgent()
    path = agent.save("dummy report text", "P-1")
    assert os.path.exists(path)
    with open(path) as f:
        assert f.read() == "dummy report text"
