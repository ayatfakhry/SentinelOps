import numpy as np

from orchestrator import run_pipeline


def _values_with_dropout(n=800):
    rng = np.random.default_rng(3)
    values = np.sin(np.linspace(0, 15, n)) + rng.normal(0, 0.1, n)
    values[400:500] = 0.0  # flatline -> dropout signature
    return values


def test_pipeline_runs_end_to_end_and_produces_a_report():
    values = _values_with_dropout()
    result = run_pipeline("TEST-1", "SMAP", values, true_windows=[(400, 500)], auto_approve=True)
    assert "trace" in result and len(result["trace"]) > 0
    assert result.get("diagnosis") is not None
    assert result.get("plan") is not None
    assert result.get("report_text") is not None
    assert result["approved"] is True


def test_high_severity_action_pauses_at_human_gate_when_not_pre_approved():
    # Use a real generated channel already known (from manual CLI testing) to
    # produce a high-severity diagnosis, rather than a synthetic flatline —
    # the simple residual detector can miss a hand-rolled dropout's exact
    # boundaries (a documented limitation, see README), so anchoring this
    # test to real project data is more robust than constructing one by hand.
    from data.generate_telemetry import load_channel, generate_all
    import ast
    import pandas as pd

    generate_all(force=False)
    meta = pd.read_csv("data/labeled_anomalies.csv")
    row = meta[meta.chan_id == "A-1"].iloc[0]
    true_windows = ast.literal_eval(row["anomaly_sequences"])
    df = load_channel("A-1")

    result = run_pipeline("A-1", "SMAP", df["value"].values, true_windows, auto_approve=None)
    assert result["plan"]["needs_human_approval"] is True
    assert result["approved"] is None
    assert "PENDING human review" in result["report_text"]


def test_clean_signal_produces_no_report():
    rng = np.random.default_rng(4)
    values = np.sin(np.linspace(0, 15, 500)) + rng.normal(0, 0.05, 500)
    result = run_pipeline("TEST-3", "SMAP", values, true_windows=[], auto_approve=True)
    assert result.get("report_text") is None
