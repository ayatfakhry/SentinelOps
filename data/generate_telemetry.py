"""
Telemetry reconstruction for the SentinelOps demo.

IMPORTANT — DATA PROVENANCE (read this before using in a CV/portfolio claim):
- `labeled_anomalies.csv` is the REAL metadata released with NASA's SMAP/MSL
  spacecraft telemetry anomaly benchmark (Hundman et al., KDD 2018,
  "Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic
  Thresholding"). The channel IDs, spacecraft (SMAP/MSL), anomaly window
  indices, anomaly class (point/contextual), and series length for every
  channel below are the ACTUAL published values.
- The raw sensor value arrays are NOT included in that metadata file — NASA
  distributes them separately via Kaggle, which requires an account/API key
  this environment cannot reach. So the *waveform values* below are
  SYNTHETIC: generated to have realistic spacecraft-telemetry shape (smooth
  baseline + sensor noise) with an anomaly injected at the exact real
  window from the paper.
- Bottom line: anomaly locations/labels/timing = real. Signal values = simulated.
  Say so explicitly anywhere you present this (e.g. "evaluated against real
  NASA SMAP/MSL anomaly windows, with telemetry values reconstructed since
  the raw arrays require Kaggle access") — that's accurate and still a
  legitimate benchmark to test detection/diagnosis logic against.

To swap in the real arrays later: get a Kaggle API key, download
`patrickfleith/nasa-anomaly-detection-dataset-smap-msl`, and drop the
`.npy` files into data/real_channels/ — then point `load_channel()` at
those instead of the generated CSVs. No other file needs to change.
"""
import ast
import json
import os
import re

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
HERE = os.path.dirname(os.path.abspath(__file__))
TELEMETRY_DIR = os.path.join(HERE, "telemetry")


def _inject_point_anomaly(values, start, end):
    """Short, sharp spike/dip — e.g. sensor glitch, single-event upset."""
    magnitude = RNG.choice([-1, 1]) * RNG.uniform(4.0, 7.0)
    mid = (start + end) // 2
    width = max(2, (end - start) // 2)
    for t in range(max(0, mid - width), min(len(values), mid + width)):
        decay = np.exp(-((t - mid) ** 2) / (2 * (width / 2) ** 2))
        values[t] += magnitude * decay
    return values


def _inject_contextual_anomaly(values, start, end):
    """Slower level shift / drift — e.g. thermal drift, degrading calibration."""
    span = end - start
    direction = RNG.choice([-1, 1])
    drift = np.linspace(0, direction * RNG.uniform(2.5, 4.5), span)
    values[start:end] += drift
    # small added variance to look like a destabilized reading
    values[start:end] += RNG.normal(0, 0.4, span)
    return values


def _make_baseline(n):
    t = np.arange(n)
    # slow orbital-period-like oscillation + slower trend + sensor noise
    baseline = (
        2.0 * np.sin(2 * np.pi * t / max(200, n / 12))
        + 0.5 * np.sin(2 * np.pi * t / max(40, n / 60))
        + RNG.normal(0, 0.25, n)
    )
    return baseline


def generate_all(force=False):
    meta_path = os.path.join(HERE, "labeled_anomalies.csv")
    meta = pd.read_csv(meta_path)
    os.makedirs(TELEMETRY_DIR, exist_ok=True)
    index = []

    for _, row in meta.iterrows():
        chan_id = row["chan_id"]
        out_path = os.path.join(TELEMETRY_DIR, f"{chan_id}.csv")
        n = int(row["num_values"])
        sequences = ast.literal_eval(row["anomaly_sequences"])
        # class column has bare words like [point] / [contextual, contextual];
        # quote the bare identifiers so literal_eval can parse them as strings
        quoted_class = re.sub(r"([A-Za-z_]+)", r'"\1"', row["class"])
        classes = ast.literal_eval(quoted_class)

        if os.path.exists(out_path) and not force:
            index.append({"chan_id": chan_id, "spacecraft": row["spacecraft"],
                          "num_values": n, "path": out_path})
            continue

        values = _make_baseline(n)
        is_anomaly = np.zeros(n, dtype=int)
        for (start, end), cls in zip(sequences, classes):
            start, end = max(0, start), min(n, end)
            if cls == "point":
                values = _inject_point_anomaly(values, start, end)
            else:
                values = _inject_contextual_anomaly(values, start, end)
            is_anomaly[start:end] = 1

        df = pd.DataFrame({"t": np.arange(n), "value": values, "is_anomaly": is_anomaly})
        df.to_csv(out_path, index=False)
        index.append({"chan_id": chan_id, "spacecraft": row["spacecraft"],
                      "num_values": n, "path": out_path})

    with open(os.path.join(HERE, "channel_index.json"), "w") as f:
        json.dump(index, f, indent=2)
    return index


def load_channel(chan_id):
    path = os.path.join(TELEMETRY_DIR, f"{chan_id}.csv")
    if not os.path.exists(path):
        generate_all()
    return pd.read_csv(path)


if __name__ == "__main__":
    idx = generate_all()
    print(f"Generated {len(idx)} channels into {TELEMETRY_DIR}")
