import numpy as np

from agents.monitor_agent import MonitorAgent


def _series_with_spike(n=1000, spike_at=500, magnitude=8.0):
    rng = np.random.default_rng(0)
    values = np.sin(np.linspace(0, 20, n)) + rng.normal(0, 0.1, n)
    values[spike_at - 2:spike_at + 2] += magnitude
    return values


def test_scan_detects_an_injected_spike():
    values = _series_with_spike()
    agent = MonitorAgent()
    windows = agent.scan(values)
    assert len(windows) > 0, "expected at least one candidate anomaly window"
    # the detected window should overlap the injected spike region
    assert any(w.start <= 502 and w.end >= 498 for w in windows)


def test_scan_on_clean_signal_yields_few_or_no_windows():
    rng = np.random.default_rng(1)
    values = np.sin(np.linspace(0, 20, 1000)) + rng.normal(0, 0.1, 1000)
    agent = MonitorAgent()
    windows = agent.scan(values)
    # a clean signal shouldn't produce a flood of false windows
    assert len(windows) <= 3


def test_evaluate_perfect_match_gives_precision_recall_one():
    n = 100
    true_windows = [(40, 60)]
    from agents.monitor_agent import AnomalyWindow
    detected = [AnomalyWindow(start=40, end=60, peak_zscore=5.0, values=[0] * 20)]
    metrics = MonitorAgent.evaluate(detected, true_windows, n)
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0


def test_evaluate_no_overlap_gives_zero_precision_recall():
    n = 100
    true_windows = [(10, 20)]
    from agents.monitor_agent import AnomalyWindow
    detected = [AnomalyWindow(start=70, end=80, peak_zscore=5.0, values=[0] * 10)]
    metrics = MonitorAgent.evaluate(detected, true_windows, n)
    assert metrics["precision"] == 0.0
    assert metrics["recall"] == 0.0
