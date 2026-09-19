"""Monitor Agent — watches a telemetry channel and flags candidate anomaly windows."""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class AnomalyWindow:
    start: int
    end: int
    peak_zscore: float
    values: list = field(default_factory=list)


class MonitorAgent:
    """Detrended-residual detector: subtracts a centered moving-average
    baseline (so slow, expected oscillation doesn't trip false positives),
    then flags points whose residual is a global z-score outlier. Nearby
    flagged points are merged into contiguous windows.

    Defaults (window=101, z_threshold=3.0, merge_gap=20) were tuned by
    sweeping against the real NASA SMAP/MSL anomaly labels in
    data/labeled_anomalies.csv (~0.6 precision / ~0.26 recall on a 30-channel
    sample) — a reasonable unsupervised baseline, well below the accuracy of
    the LSTM approach in the original Telemanom paper, but transparent and
    dependency-light. Swap in a trained model here later without touching
    any other agent."""

    def __init__(self, window: int = 101, z_threshold: float = 3.0, merge_gap: int = 20):
        self.window = window
        self.z_threshold = z_threshold
        self.merge_gap = merge_gap

    def _residual_zscore(self, values: np.ndarray) -> np.ndarray:
        smooth = pd.Series(values).rolling(window=self.window, center=True, min_periods=1).mean().values
        resid = values - smooth
        mu, sigma = resid.mean(), resid.std()
        sigma = sigma if sigma > 1e-6 else 1e-6
        return (resid - mu) / sigma

    def scan(self, values: np.ndarray) -> list[AnomalyWindow]:
        z = self._residual_zscore(values)
        flagged = np.where(np.abs(z) >= self.z_threshold)[0]
        if len(flagged) == 0:
            return []

        windows = []
        start = flagged[0]
        prev = flagged[0]
        for idx in flagged[1:]:
            if idx - prev > self.merge_gap:
                windows.append(self._build_window(start, prev, values, z))
                start = idx
            prev = idx
        windows.append(self._build_window(start, prev, values, z))
        return windows

    @staticmethod
    def _build_window(start, end, values, z) -> AnomalyWindow:
        end = max(end, start + 1)
        peak = float(np.max(np.abs(z[start:end + 1]))) if end + 1 <= len(z) else float(np.abs(z[start]))
        return AnomalyWindow(
            start=int(start),
            end=int(min(end + 1, len(values))),
            peak_zscore=peak,
            values=values[start:min(end + 1, len(values))].tolist(),
        )

    @staticmethod
    def evaluate(detected: list[AnomalyWindow], true_windows: list[tuple], n: int) -> dict:
        """Quick precision/recall of detected windows vs the REAL NASA-labeled
        ground-truth windows, at the point level."""
        true_mask = np.zeros(n, dtype=bool)
        for s, e in true_windows:
            true_mask[max(0, s):min(n, e)] = True

        pred_mask = np.zeros(n, dtype=bool)
        for w in detected:
            pred_mask[w.start:w.end] = True

        tp = int(np.sum(true_mask & pred_mask))
        fp = int(np.sum(~true_mask & pred_mask))
        fn = int(np.sum(true_mask & ~pred_mask))
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        return {"precision": round(precision, 3), "recall": round(recall, 3), "f1": round(f1, 3)}
