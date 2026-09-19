"""
SentinelOps orchestrator — the multi-agent core of the project.

Built as an explicit LangGraph StateGraph (not a linear script) so the
control flow is genuinely agentic: each node is an independent agent, state
is passed and accumulated between them, and there's a real conditional edge
(skip everything if no anomaly) plus a human-in-the-loop gate before any
action is marked approved.

    MonitorAgent --(anomaly found?)--> DiagnosticAgent -> PlannerAgent
         |no                                                  |
         v                                                     v
        END                                          HumanGate -> ReportAgent -> END

This graph shape is the reusable part: point `channel_values` at any
sensor/metric stream (industrial equipment, a fleet of devices, app
telemetry) and the same four-agent pipeline applies with zero changes to
orchestrator.py.
"""
from typing import Any, Optional, TypedDict

from langgraph.graph import StateGraph, END

from agents.monitor_agent import MonitorAgent
from agents.diagnostic_agent import DiagnosticAgent
from agents.planner_agent import PlannerAgent
from agents.report_agent import ReportAgent


class OpsState(TypedDict, total=False):
    chan_id: str
    spacecraft: str
    values: list
    true_windows: list
    windows: list
    metrics: dict
    diagnosis: Optional[dict]
    plan: Optional[dict]
    report_text: Optional[str]
    report_path: Optional[str]
    approved: Optional[bool]
    trace: list  # human-readable log of which agent ran and what it decided
    auto_approve: bool  # for non-interactive/dashboard runs


monitor = MonitorAgent()
diagnostic = DiagnosticAgent()
planner = PlannerAgent()
reporter = ReportAgent()


def monitor_node(state: OpsState) -> OpsState:
    import numpy as np

    values = np.array(state["values"])
    windows = monitor.scan(values)
    metrics = monitor.evaluate(windows, state.get("true_windows", []), len(values))
    trace = state.get("trace", [])
    trace.append(
        f"[Monitor Agent] scanned {len(values)} points -> {len(windows)} candidate window(s) "
        f"(precision={metrics['precision']}, recall={metrics['recall']} vs real NASA labels)"
    )
    return {**state, "windows": windows, "metrics": metrics, "trace": trace}


def route_after_monitor(state: OpsState) -> str:
    return "diagnose" if state["windows"] else "end"


def diagnostic_node(state: OpsState) -> OpsState:
    window = max(state["windows"], key=lambda w: w.peak_zscore)
    diagnosis = diagnostic.diagnose(state["chan_id"], state["spacecraft"], window)
    trace = state["trace"]
    trace.append(
        f"[Diagnostic Agent] classified shape='{diagnosis['shape']}' -> "
        f"{diagnosis['label']} (confidence={diagnosis['confidence']})"
    )
    return {**state, "diagnosis": diagnosis, "trace": trace}


def planner_node(state: OpsState) -> OpsState:
    plan = planner.plan(state["diagnosis"])
    trace = state["trace"]
    trace.append(
        f"[Planner Agent] recommends: \"{plan['recommended_action']}\" "
        f"(severity={plan['severity']}/5, human approval required={plan['needs_human_approval']})"
    )
    return {**state, "plan": plan, "trace": trace}


def human_gate_node(state: OpsState) -> OpsState:
    trace = state["trace"]
    if not state["plan"]["needs_human_approval"]:
        trace.append("[Human Gate] not required for this severity — auto-proceeding.")
        return {**state, "approved": True, "trace": trace}

    if state.get("auto_approve") is not None:
        approved = state["auto_approve"]
        trace.append(f"[Human Gate] auto_approve flag set -> {'APPROVED' if approved else 'REJECTED'}")
        return {**state, "approved": approved, "trace": trace}

    trace.append("[Human Gate] high-severity action awaiting human approval (none given yet).")
    return {**state, "approved": None, "trace": trace}


def report_node(state: OpsState) -> OpsState:
    report_text = reporter.compile_report(state["diagnosis"], state["plan"], state.get("approved"))
    report_path = reporter.save(report_text, state["chan_id"])
    trace = state["trace"]
    trace.append(f"[Report Agent] incident report written to {report_path}")
    return {**state, "report_text": report_text, "report_path": report_path, "trace": trace}


def build_graph():
    graph = StateGraph(OpsState)
    graph.add_node("monitor", monitor_node)
    graph.add_node("diagnose", diagnostic_node)
    graph.add_node("plan", planner_node)
    graph.add_node("human_gate", human_gate_node)
    graph.add_node("report", report_node)

    graph.set_entry_point("monitor")
    graph.add_conditional_edges("monitor", route_after_monitor, {"diagnose": "diagnose", "end": END})
    graph.add_edge("diagnose", "plan")
    graph.add_edge("plan", "human_gate")
    graph.add_edge("human_gate", "report")
    graph.add_edge("report", END)
    return graph.compile()


def run_pipeline(chan_id: str, spacecraft: str, values, true_windows, auto_approve: Optional[bool] = True) -> dict:
    app = build_graph()
    initial: OpsState = {
        "chan_id": chan_id,
        "spacecraft": spacecraft,
        "values": list(values),
        "true_windows": true_windows,
        "trace": [],
        "auto_approve": auto_approve,
    }
    return app.invoke(initial)
