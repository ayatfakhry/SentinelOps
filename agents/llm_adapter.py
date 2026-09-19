"""
Single plug-in point for upgrading from local/simulated reasoning to a real
LLM call. Nothing else in the codebase needs to change: DiagnosticAgent and
PlannerAgent both call `get_llm_response()` first and fall back to their
rule-based logic whenever it returns None (no key configured).

To go live:
    export ANTHROPIC_API_KEY=sk-ant-...      # or OPENAI_API_KEY
    pip install anthropic                     # or: pip install openai
That's it — the agents will start using real model reasoning automatically.
"""
import os


def get_llm_response(prompt: str, system: str = "") -> str | None:
    """Return an LLM completion for `prompt`, or None if no API key is set
    (in which case the calling agent uses its local rule-based fallback)."""

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if api_key:
        try:
            import anthropic  # pip install anthropic

            client = anthropic.Anthropic(api_key=api_key)
            msg = client.messages.create(
                model="claude-sonnet-4-6",
                max_tokens=400,
                system=system,
                messages=[{"role": "user", "content": prompt}],
            )
            return "".join(b.text for b in msg.content if hasattr(b, "text"))
        except Exception as e:  # pragma: no cover - network/optional path
            print(f"[llm_adapter] Anthropic call failed, falling back to local logic: {e}")
            return None

    openai_key = os.environ.get("OPENAI_API_KEY")
    if openai_key:
        try:
            from openai import OpenAI  # pip install openai

            client = OpenAI(api_key=openai_key)
            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=400,
            )
            return resp.choices[0].message.content
        except Exception as e:  # pragma: no cover
            print(f"[llm_adapter] OpenAI call failed, falling back to local logic: {e}")
            return None

    return None
