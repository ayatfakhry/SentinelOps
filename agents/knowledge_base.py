"""
Static knowledge the Diagnostic and Planner agents reason over.

This plays the role a vector-DB/RAG lookup would play in a full LLM-backed
build: a small, explicit, inspectable "manual" of anomaly signatures and
mission-ops runbook actions. Swapping this module for a RAG call over real
flight manuals later does not require touching orchestrator.py — see
llm_adapter.py for the plug-in point.
"""

# signature -> (label, probable causes ranked by likelihood, base_severity 1-5)
ANOMALY_SIGNATURES = {
    "spike": {
        "label": "Point anomaly (sharp transient spike/dip)",
        "causes": [
            "Sensor glitch / bit-flip in the ADC read",
            "Single-event upset (radiation-induced transient)",
            "Momentary RF interference on the downlink",
        ],
        "base_severity": 2,
    },
    "drift": {
        "label": "Contextual anomaly (slow level shift)",
        "causes": [
            "Thermal drift in the sensor's operating environment",
            "Sensor calibration degrading over time",
            "Power supply voltage sag affecting the reading",
        ],
        "base_severity": 3,
    },
    "dropout": {
        "label": "Signal dropout (flatlined / zero variance)",
        "causes": [
            "Sensor failure",
            "Loss of communication with the subsystem",
            "Component power-off or safe-mode entry",
        ],
        "base_severity": 5,
    },
    "oscillation": {
        "label": "Unstable oscillation (variance spike, no clear trend)",
        "causes": [
            "Control-loop instability",
            "Actuator wear or mechanical resonance",
            "Noisy ground reference / grounding fault",
        ],
        "base_severity": 4,
    },
}

# diagnosis label -> recommended runbook action
RUNBOOK = {
    "Point anomaly (sharp transient spike/dip)": {
        "action": "Log the event, flag for trend review. No immediate intervention.",
        "needs_human_approval": False,
    },
    "Contextual anomaly (slow level shift)": {
        "action": "Schedule a recalibration pass and notify the ops team; keep monitoring.",
        "needs_human_approval": False,
    },
    "Signal dropout (flatlined / zero variance)": {
        "action": "Switch to redundant sensor/channel if available; escalate to a human operator immediately.",
        "needs_human_approval": True,
    },
    "Unstable oscillation (variance spike, no clear trend)": {
        "action": "Hold actuator commands, freeze the control loop, and escalate to a human operator for review.",
        "needs_human_approval": True,
    },
}
