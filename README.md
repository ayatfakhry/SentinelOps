# SentinelOps — Autonomous Multi-Agent Satellite Anomaly Response

A multi-agent system that watches spacecraft telemetry, detects anomalies,
diagnoses their probable cause, recommends a mission-ops action, gates
high-severity actions behind human approval, and compiles an incident report
— all as coordinated LangGraph agents, not one long prompt.

```
MonitorAgent → (anomaly?) → DiagnosticAgent → PlannerAgent → HumanGate → ReportAgent
```

## Why this project

Most "agentic AI" demos are a single LLM call wrapped in a loop. This one is
built as an actual **StateGraph** (`orchestrator.py`) with independent
agents, a real conditional edge, shared state, and a human-in-the-loop
approval gate — the parts that make "agentic" mean something architecturally,
not just as a buzzword.

It's also designed to generalize: the same four-agent pipeline works on any
time-series anomaly-response problem (see "Beyond satellites" below), which
is the productization angle if you want to offer this as a freelance/SaaS
template later.

## ⚠️ Data provenance — read before you present this anywhere

- `data/labeled_anomalies.csv` is the **real** metadata released with NASA's
  SMAP/MSL spacecraft anomaly benchmark (Hundman et al., KDD 2018,
  *"Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic
  Thresholding"*, https://arxiv.org/abs/1802.04431). The channel IDs,
  spacecraft, anomaly window indices, anomaly class, and series lengths are
  the actual published values for 82 real spacecraft telemetry channels.
- The **raw sensor value arrays are not in that file** — NASA distributes
  them separately via Kaggle, which needs an account/API key this build
  environment couldn't reach. So the telemetry *waveforms* in
  `data/telemetry/*.csv` are **synthetic**: generated with realistic
  spacecraft-signal shape (smooth baseline + noise) with an anomaly injected
  at the exact real window from the paper.
- **Be accurate about this if you present it**: "evaluated against real NASA
  SMAP/MSL anomaly windows and labels, with telemetry values reconstructed
  since the raw arrays require Kaggle access" is the honest framing — and
  it's still a legitimate way to test detection/diagnosis logic, since the
  ground-truth anomaly locations are real.
- **To use the real arrays instead**: get a Kaggle API key, download
  `patrickfleith/nasa-anomaly-detection-dataset-smap-msl`, and point
  `data/generate_telemetry.py::load_channel()` at those `.npy` files instead.
  No other file changes.

## Quickstart

```bash
pip install -r requirements.txt

# one channel, end to end, printed to console:
python run_pipeline.py P-1

# full interactive dashboard:
streamlit run dashboard.py
```

## Architecture

| Agent | File | What it does |
|---|---|---|
| Monitor | `agents/monitor_agent.py` | Detrended-residual z-score detector; flags candidate anomaly windows |
| Diagnostic | `agents/diagnostic_agent.py` | Classifies the anomaly's shape (spike/drift/dropout/oscillation), maps to probable causes |
| Planner | `agents/planner_agent.py` | Maps diagnosis → a runbook action, flags whether it needs human approval |
| Report | `agents/report_agent.py` | Compiles a markdown incident report, saves it to `outputs/` |
| Orchestrator | `orchestrator.py` | Wires the above into a LangGraph `StateGraph` with a human-approval gate |

Detection quality (rule-based baseline, tuned against real NASA labels
across a 30-channel sample): **~0.6 precision / ~0.26 recall**. That's well
below the original paper's trained-LSTM results — this uses a lightweight
statistical detector on purpose, to keep the project dependency-light and
fully explainable. Say this number as what it is (a simple baseline) rather
than implying it beats the published model.

## Going from local logic to a real LLM

Every "reasoning" step (diagnosis text, action refinement) calls
`agents/llm_adapter.py::get_llm_response()` first and only falls back to the
local rule-based knowledge base if no API key is set. To go live:

```bash
export ANTHROPIC_API_KEY=sk-ant-...
pip install anthropic
```

No other file changes — the agents pick it up automatically.

## Beyond satellites (the productization angle)

The pipeline doesn't know anything satellite-specific except its input data
loader. Point `load_channel()` at any other sensor/metric stream — industrial
equipment vibration, server latency, a delivery fleet's telemetry — and the
same Monitor → Diagnose → Plan → Human Gate → Report agents apply unchanged.
That's the pitch if you want to offer this as a freelance "AI Ops Agent"
template: swap the data source, keep the architecture.

## Tests

```bash
pip install pytest
pytest tests/ -v
```
20 tests across all four agents plus the orchestrator (detection, shape
classification, runbook/escalation logic, report formatting, the human-gate
pause behavior, and the LLM-adapter fallback). All passing as of this build.

## Demo

![SentinelOps demo](sentinelops_demo.gif)

This GIF is real captured terminal output from `python run_pipeline.py A-1`
(not staged/fabricated) — the actual detection, diagnosis, human-approval
prompt, and final report exactly as the program produced them. For the
dashboard, record your own screen when you run `streamlit run dashboard.py`
— it wasn't feasible to capture a live browser session in the build
environment, so don't present a dashboard screenshot you haven't taken
yourself.

## LLM connection — status

The `llm_adapter.py` plug-in point is implemented and unit-tested (falls
back to local logic cleanly with no key, and with a key but no SDK
installed). It has **not** been exercised against a live Anthropic/OpenAI
call in this build, since that requires your own API key — this environment
has no key of its own and one wasn't fabricated. To actually test it end to
end:
```bash
pip install anthropic
export ANTHROPIC_API_KEY=sk-ant-...
python run_pipeline.py A-1
```
Compare the `Recommended Action` / diagnosis text in the report — with a key
set it comes from the model; without one it comes straight from the runbook
tables in `agents/knowledge_base.py`.

## Deploying the dashboard (Streamlit Community Cloud, free)

This needs your own GitHub + Streamlit accounts — it can't be done for you
from here. Steps:
1. Push this folder to a new GitHub repo (`git init`, `git add .`,
   `git commit -m "SentinelOps"`, then create a repo on GitHub and push).
2. Go to https://share.streamlit.io, sign in with GitHub, click "New app".
3. Pick your repo, branch `main`, and set the main file path to
   `dashboard.py`.
4. Deploy. You'll get a public `*.streamlit.app` URL — that's what goes in
   the CV/portfolio link.
5. If you set an `ANTHROPIC_API_KEY`, add it under the app's **Settings →
   Secrets** rather than committing it to the repo.



```
mission-ops-agent/
├── data/
│   ├── labeled_anomalies.csv       # REAL NASA metadata
│   ├── generate_telemetry.py       # reconstructs waveform values
│   └── telemetry/                  # generated per-channel CSVs
├── agents/
│   ├── knowledge_base.py           # anomaly-signature → cause/action tables
│   ├── llm_adapter.py              # plug-in point for a real LLM
│   ├── monitor_agent.py
│   ├── diagnostic_agent.py
│   ├── planner_agent.py
│   └── report_agent.py
├── orchestrator.py                 # LangGraph StateGraph
├── run_pipeline.py                 # CLI demo
├── dashboard.py                    # Streamlit mission-control UI
├── tests/                          # pytest suite (20 tests)
├── sentinelops_demo.gif            # real captured CLI run
└── outputs/                        # generated incident reports
```
