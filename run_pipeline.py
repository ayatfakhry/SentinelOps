"""Quick end-to-end check: run the full multi-agent pipeline on one real
NASA SMAP/MSL channel and print the agent trace + final report.

Usage:
    python run_pipeline.py            # runs on channel P-1 by default
    python run_pipeline.py S-1        # or pick any channel from data/labeled_anomalies.csv
"""
import ast
import re
import sys

import pandas as pd

from data.generate_telemetry import load_channel, generate_all
from orchestrator import run_pipeline

DATA_DIR = "data"


def get_true_windows(chan_id: str):
    meta = pd.read_csv(f"{DATA_DIR}/labeled_anomalies.csv")
    row = meta[meta.chan_id == chan_id].iloc[0]
    return ast.literal_eval(row["anomaly_sequences"]), row["spacecraft"]


def main():
    chan_id = sys.argv[1] if len(sys.argv) > 1 else "P-1"
    generate_all(force=False)
    df = load_channel(chan_id)
    true_windows, spacecraft = get_true_windows(chan_id)

    print(f"Running SentinelOps pipeline on channel {chan_id} ({spacecraft}, {len(df)} points)\n")
    # auto_approve=None -> pipeline stops at the human gate for high-severity
    # actions instead of silently approving them itself
    result = run_pipeline(chan_id, spacecraft, df["value"].values, true_windows, auto_approve=None)

    print("=== Agent Trace ===")
    for line in result["trace"]:
        print(" ", line)

    if result.get("plan") and result["plan"]["needs_human_approval"] and result.get("approved") is None:
        answer = input("\n>>> This action needs human approval. Approve? [y/N]: ").strip().lower()
        approved = answer == "y"
        result = run_pipeline(chan_id, spacecraft, df["value"].values, true_windows, auto_approve=approved)
        print(f"\n[Human Gate] you {'APPROVED' if approved else 'REJECTED'} the action.")

    if result.get("report_text"):
        print("\n=== Final Incident Report ===")
        print(result["report_text"])
    else:
        print("\nNo anomaly window crossed the detection threshold — nothing to report.")


if __name__ == "__main__":
    main()
