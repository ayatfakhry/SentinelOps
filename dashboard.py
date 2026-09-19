"""SentinelOps — Streamlit mission-control dashboard.

Run with:  streamlit run dashboard.py
"""
import ast

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data.generate_telemetry import generate_all, load_channel
from orchestrator import run_pipeline

st.set_page_config(page_title="SentinelOps — Satellite Anomaly Response", layout="wide")


@st.cache_data
def get_metadata():
    generate_all(force=False)
    return pd.read_csv("data/labeled_anomalies.csv")


meta = get_metadata()

st.title("🛰️ SentinelOps")
st.caption(
    "Autonomous multi-agent satellite telemetry monitoring — anomaly windows and "
    "channel structure are the REAL NASA SMAP/MSL benchmark labels; telemetry values "
    "are reconstructed (see data/generate_telemetry.py for why)."
)

col_side, col_main = st.columns([1, 3])

with col_side:
    spacecraft = st.selectbox("Spacecraft", sorted(meta.spacecraft.unique()))
    channels = meta[meta.spacecraft == spacecraft].chan_id.tolist()
    chan_id = st.selectbox("Channel", channels)
    run_btn = st.button("▶ Run SentinelOps pipeline", type="primary", width='stretch')

    st.divider()
    st.markdown("**Pipeline**")
    st.markdown(
        "1. 🔭 Monitor Agent — detect anomaly windows\n"
        "2. 🩺 Diagnostic Agent — classify shape, propose cause\n"
        "3. 🧭 Planner Agent — recommend runbook action\n"
        "4. 🧑‍✈️ Human Gate — approve high-severity actions\n"
        "5. 📝 Report Agent — compile incident report"
    )

row = meta[meta.chan_id == chan_id].iloc[0]
true_windows = ast.literal_eval(row["anomaly_sequences"])
df = load_channel(chan_id)

with col_main:
    fig = go.Figure()
    fig.add_trace(go.Scatter(y=df["value"], mode="lines", name="telemetry", line=dict(color="#4C9AFF")))
    for s, e in true_windows:
        fig.add_vrect(x0=s, x1=e, fillcolor="red", opacity=0.15, line_width=0,
                       annotation_text="real anomaly", annotation_position="top left")
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=30, b=10),
                       title=f"{chan_id} ({spacecraft}) — {len(df)} timesteps")
    st.plotly_chart(fig, width='stretch')

    if run_btn:
        with st.spinner("Running agent pipeline..."):
            # auto_approve=None -> the pipeline genuinely pauses at the human
            # gate for high-severity actions instead of approving itself
            result = run_pipeline(chan_id, spacecraft, df["value"].values, true_windows, auto_approve=None)
        st.session_state["result"] = result
        st.session_state["pending_approval"] = (
            result.get("plan") and result["plan"]["needs_human_approval"] and result.get("approved") is None
        )

    result = st.session_state.get("result")
    if result:
        st.subheader("Agent trace")
        for line in result["trace"]:
            st.markdown(f"- {line}")

        if st.session_state.get("pending_approval"):
            st.warning("⏸️ This action needs human approval before the report is finalized.")
            c1, c2 = st.columns(2)
            if c1.button("✅ Approve", width='stretch'):
                result = run_pipeline(chan_id, spacecraft, df["value"].values, true_windows, auto_approve=True)
                st.session_state["result"] = result
                st.session_state["pending_approval"] = False
                st.rerun()
            if c2.button("❌ Reject", width='stretch'):
                result = run_pipeline(chan_id, spacecraft, df["value"].values, true_windows, auto_approve=False)
                st.session_state["result"] = result
                st.session_state["pending_approval"] = False
                st.rerun()
        elif result.get("report_text"):
            st.subheader("Incident report")
            st.markdown(result["report_text"])
            st.download_button("Download report (.md)", result["report_text"],
                                file_name=f"incident_{chan_id}.md")
        else:
            st.success("No anomaly crossed the detection threshold on this channel.")
    else:
        st.info("Pick a channel and press **Run SentinelOps pipeline** to see the agents work.")

st.divider()
with st.expander("How this generalizes beyond satellites"):
    st.markdown(
        "The four-agent pipeline (Monitor → Diagnose → Plan → Human Gate → Report) doesn't "
        "know anything about satellites specifically — swap `load_channel()` for any other "
        "sensor/metric stream (industrial equipment vibration, server latency, a delivery "
        "fleet's telemetry) and the same agents apply unchanged. That's the productization "
        "angle: this is really a generic **'Ops Agent'** for anomaly response on any time series."
    )
