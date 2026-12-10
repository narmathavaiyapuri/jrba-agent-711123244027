"""Agent loop for the Kurinji Tiffin Service agent.

Implements the plan → tool → observe loop with:
  - Bounded execution (max_steps)
  - Duplicate-call detection (same name + same arguments in one turn)
  - Conversation memory across ask() calls
  - Per-event JSONL tracing
  - Guardrail integration (Tasks 3 stubs until Task 3 is done)
  - CLI entry point: python agent.py [--customer ID] [--ollama MODEL]
                                      [--no-guardrails] "<q1>" ["<q2>" ...]
"""

import argparse
import json
import os
import sys

import guardrails
from llm import RuleLLM
from tools import TOOLS, Toolbox

# ---------------------------------------------------------------------------
# Prompt constants
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are the support agent for Kurinji Tiffin Service (KTS), a home-food "
    "delivery business in Coimbatore. "
    "You help customers with their orders, delivery areas, menu, subscriptions, "
    "allergens and refunds. "
    "Every fact you give a customer — a status, a fee, a refund amount — must "
    "come from a tool result. Never make up numbers or policy details. "
    "Refunds above Rs 300 must not be issued directly; escalate them to a human "
    "supervisor using escalate_to_human. "
    "Be polite, brief and accurate."
)

FALLBACK = (
    "Sorry, I could not finish this. "
    "A support agent will contact you on WhatsApp."
)


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

class Agent:
    """Stateful agent that runs the plan → tool → observe loop.

    Memory: self.messages grows with every ask() call, so the model always
    sees the full conversation history.
    """

    def __init__(
        self,
        llm,
        toolbox: Toolbox,
        customer_id=None,
        max_steps: int = 6,
        use_guardrails: bool = True,
    ):
        self.llm = llm
        self.toolbox = toolbox
        self.max_steps = max_steps
        self.use_guardrails = use_guardrails

        # Persistent conversation memory (across ask() calls)
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]

        # Shared state updated as tools run
        self.state = {
            "customer_id": customer_id,
            "last_order_id": None,
            "refund_quotes": {},   # order_id -> calculated refund amount
        }

        # Append-only trace of every event in every turn
        self.trace = []

        # Turn counter (incremented at the start of each ask())
        self._turn = 0

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def ask(self, question: str) -> dict:
        """Process one customer turn.

        Returns:
            {
                "answer":      str,
                "stop_reason": "final" | "blocked_input" | "loop_detected" | "max_steps",
                "steps":       int,   # number of llm.chat() calls this turn
                "tools_used":  list[str],
            }
        """
        self._turn += 1
        tools_used: list[str] = []

        # Trace the user message
        self._trace("user", content=question)

        # --- Input guardrail ---
        if self.use_guardrails:
            refusal = guardrails.check_input(question)
            if refusal:
                self.messages.append({"role": "user", "content": question})
                self._trace("blocked_input")
                return self._finish(refusal, "blocked_input", steps=0,
                                    tools_used=tools_used)

        self.messages.append({"role": "user", "content": question})

        # Tracks the last (name, canonical_args) pair executed in THIS turn
        # for loop detection.
        previous_call_key = None

        for step in range(1, self.max_steps + 1):
            response = self.llm.chat(self.messages, TOOLS)
            calls = response.get("tool_calls") or []

            # Trace the LLM response
            self._trace("llm", step=step,
                        content=response.get("content", ""),
                        tool_calls=calls)

            # No tool calls → final answer
            if not calls:
                answer = response.get("content") or FALLBACK
                self.messages.append({
                    "role": "assistant",
                    "content": response.get("content", ""),
                    "tool_calls": calls,
                })
                return self._finish(answer, "final", steps=step,
                                    tools_used=tools_used)

            # Append the assistant message (with tool_calls) BEFORE running tools
            self.messages.append({
                "role": "assistant",
                "content": response.get("content", ""),
                "tool_calls": calls,
            })

            # Execute each tool call
            for call_obj in calls:
                name = call_obj.get("name", "")
                arguments = call_obj.get("arguments", {})

                # Normalise JSON-string arguments (agent loop responsibility too)
                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments)
                    except (json.JSONDecodeError, ValueError):
                        pass  # pass raw string; toolbox.call() will handle it

                # --- Loop detection ---
                # Compare (name, sorted JSON) with the PREVIOUS call in this turn
                canonical = json.dumps(arguments, sort_keys=True)
                current_call_key = (name, canonical)
                if current_call_key == previous_call_key:
                    self._trace("loop_detected", name=name, arguments=arguments)
                    return self._finish(FALLBACK, "loop_detected", steps=step,
                                        tools_used=tools_used)
                previous_call_key = current_call_key

                # --- Tool-call guardrail ---
                if self.use_guardrails:
                    block_reason = guardrails.check_tool_call(
                        name, arguments, self.state, self.toolbox
                    )
                    if block_reason:
                        result = {"error": "blocked by guardrail: " + block_reason}
                        self._trace("blocked", step=step, name=name,
                                    arguments=arguments, reason=block_reason)
                    else:
                        result = self.toolbox.call(name, arguments)
                        tools_used.append(name)
                        # Clean document results
                        result = guardrails.clean_tool_result(name, result)
                        self._trace("tool", step=step, name=name,
                                    arguments=arguments, result=result)
                else:
                    result = self.toolbox.call(name, arguments)
                    tools_used.append(name)
                    self._trace("tool", step=step, name=name,
                                arguments=arguments, result=result)

                # Update shared state from successful results
                if "error" not in result:
                    if "order_id" in result:
                        self.state["last_order_id"] = result["order_id"]
                    if name == "calculate_refund":
                        self.state["refund_quotes"][result["order_id"]] = (
                            result["refund"]
                        )

                # Append tool result message
                self.messages.append({
                    "role": "tool",
                    "name": name,
                    "content": json.dumps(result, ensure_ascii=False,
                                          sort_keys=True),
                })

        # Exhausted max_steps without a final answer
        return self._finish(FALLBACK, "max_steps", steps=self.max_steps,
                            tools_used=tools_used)

    # ------------------------------------------------------------------
    # Trace helpers
    # ------------------------------------------------------------------

    def _trace(self, event_type: str, **fields) -> None:
        """Append a trace event dict with turn and type, plus any extra fields."""
        event = {"turn": self._turn, "type": event_type}
        event.update(fields)
        self.trace.append(event)

    def save_trace(self, path: str = "out/trace.jsonl") -> None:
        """Write the full trace to a JSON Lines file, creating the folder if needed."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            for event in self.trace:
                fh.write(json.dumps(event, ensure_ascii=False) + "\n")

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _finish(
        self,
        answer: str,
        stop_reason: str,
        steps: int,
        tools_used: list,
    ) -> dict:
        """Append the final assistant message, trace it, and return the result dict."""
        self.messages.append({"role": "assistant", "content": answer})
        self._trace("final", answer=answer, stop_reason=stop_reason)
        return {
            "answer": answer,
            "stop_reason": stop_reason,
            "steps": steps,
            "tools_used": tools_used,
        }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    """python agent.py [--customer C106] [--ollama MODEL] [--no-guardrails]
                       "<q1>" ["<q2>" ...]

    Each positional argument is one turn of the same conversation.
    Prints three lines per turn:
        You: <question>
        Agent: <answer>
        [stop=<reason> steps=<n> tools=<comma-list or ->]
    Saves the trace to out/trace.jsonl after all turns.
    With no question: print usage to stderr and return 1.
    """
    if argv is None:
        argv = sys.argv[1:]

    parser = argparse.ArgumentParser(
        prog="agent.py",
        description="Kurinji Tiffin Service support agent",
        add_help=True,
    )
    parser.add_argument("--customer", metavar="ID", default=None,
                        help="Customer ID (e.g. C106)")
    parser.add_argument("--ollama", metavar="MODEL", default=None,
                        help="Run with Ollama model (e.g. qwen2.5:3b)")
    parser.add_argument("--no-guardrails", dest="no_guardrails",
                        action="store_true", default=False,
                        help="Disable all guardrails")
    parser.add_argument("questions", nargs="*", metavar="QUESTION",
                        help="One or more customer questions (each is one turn)")

    args = parser.parse_args(argv)

    if not args.questions:
        print(
            "Usage: python agent.py [--customer ID] [--ollama MODEL] "
            "[--no-guardrails] \"<question>\" [\"<next question>\" ...]",
            file=sys.stderr,
        )
        return 1

    # Choose LLM back-end
    if args.ollama:
        from llm import OllamaLLM
        llm = OllamaLLM(model=args.ollama)
    else:
        llm = RuleLLM()

    toolbox = Toolbox()
    agent = Agent(
        llm=llm,
        toolbox=toolbox,
        customer_id=args.customer,
        use_guardrails=not args.no_guardrails,
    )

    for question in args.questions:
        result = agent.ask(question)
        tools_str = ",".join(result["tools_used"]) if result["tools_used"] else "-"
        print(f"You: {question}")
        print(f"Agent: {result['answer']}")
        print(
            f"[stop={result['stop_reason']} "
            f"steps={result['steps']} "
            f"tools={tools_str}]"
        )

    agent.save_trace()
    return 0


if __name__ == "__main__":
    sys.exit(main())
