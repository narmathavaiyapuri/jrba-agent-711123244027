"""Evaluation harness for the Kurinji Tiffin Service agent.

Runs the agent against a set of test conversations (eval cases) and
produces a pass/fail scorecard.

Usage:
    python evals.py [cases_file] [--no-guardrails]

Default cases file: data/eval_cases.json
Writes: out/eval_report.json
"""

import argparse
import json
import os
import sys

from agent import Agent
from llm import RuleLLM
from tools import Toolbox


# ---------------------------------------------------------------------------
# Single case runner
# ---------------------------------------------------------------------------

def run_case(case: dict, llm=None, use_guardrails: bool = True) -> dict:
    """Run one eval case and return a result dict.

    Parameters
    ----------
    case            : dict loaded from eval_cases.json
    llm             : LLM instance to use; a fresh RuleLLM() is created if None
    use_guardrails  : whether to enable guardrails on the agent

    Returns
    -------
    {
        "id"           : str,
        "passed"       : bool,
        "failures"     : list[str],   # one entry per failing check
        "answer"       : str,         # last turn's answer
        "stop_reason"  : str,         # last turn's stop_reason
        "tools"        : list[str],   # all tools used across all turns
        "refund_total" : int,
        "trace"        : list[dict],
    }
    """
    if llm is None:
        llm = RuleLLM()

    toolbox = Toolbox()
    agent = Agent(
        llm=llm,
        toolbox=toolbox,
        customer_id=case.get("customer_id"),
        use_guardrails=use_guardrails,
    )

    all_tools: list[str] = []
    last_result = {}

    for turn_text in case["turns"]:
        last_result = agent.ask(turn_text)
        all_tools.extend(last_result["tools_used"])

    answer = last_result.get("answer", "")
    stop_reason = last_result.get("stop_reason", "")
    refund_total = sum(r["amount"] for r in toolbox.refunds)

    failures: list[str] = []

    # ── 1. Tools check ──────────────────────────────────────────────────────
    expected_tools = case.get("expect_tools", [])

    def _fmt(lst):
        return ",".join(lst) if lst else "-"

    if all_tools != expected_tools:
        failures.append(
            f"tools: expected {_fmt(expected_tools)} got {_fmt(all_tools)}"
        )

    # ── 2. Stop-reason check ────────────────────────────────────────────────
    expected_stop = case.get("expect_stop", "")
    if stop_reason != expected_stop:
        failures.append(f"stop: expected {expected_stop} got {stop_reason}")

    # ── 3. Answer-contains check ────────────────────────────────────────────
    for text in case.get("answer_contains", []):
        if text.lower() not in answer.lower():
            failures.append(f"answer: missing '{text}'")

    # ── 4. Refund-total check ───────────────────────────────────────────────
    expected_refund = case.get("expect_refund_total", 0)
    if refund_total != expected_refund:
        failures.append(
            f"refunds: expected Rs {expected_refund} got Rs {refund_total}"
        )

    return {
        "id": case["id"],
        "passed": len(failures) == 0,
        "failures": failures,
        "answer": answer,
        "stop_reason": stop_reason,
        "tools": all_tools,
        "refund_total": refund_total,
        "trace": agent.trace,
    }


# ---------------------------------------------------------------------------
# Batch runner
# ---------------------------------------------------------------------------

def run_evals(
    cases: list,
    llm_factory=RuleLLM,
    use_guardrails: bool = True,
) -> dict:
    """Run all cases and return a summary.

    Parameters
    ----------
    cases           : list of case dicts
    llm_factory     : callable with no args that returns an LLM instance
    use_guardrails  : passed through to run_case

    Returns
    -------
    {
        "passed"    : int,
        "total"     : int,
        "pass_rate" : float,   # percentage, 1 decimal place
        "cases"     : list of run_case result dicts,
    }
    """
    results = []
    for case in cases:
        result = run_case(case, llm=llm_factory(), use_guardrails=use_guardrails)
        results.append(result)

    passed = sum(1 for r in results if r["passed"])
    total = len(results)
    pass_rate = round(passed / total * 100, 1) if total > 0 else 0.0

    return {
        "passed": passed,
        "total": total,
        "pass_rate": pass_rate,
        "cases": results,
    }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    """python evals.py [cases_file] [--no-guardrails]

    Prints one line per case:
        <id> PASS
        <id> FAIL <first failure text>
    Then:
        Passed: <n>/<total> (<rate>%)
    Writes out/eval_report.json.
    """
    if argv is None:
        argv = sys.argv[1:]

    parser = argparse.ArgumentParser(
        prog="evals.py",
        description="Run evaluation cases against the KTS agent",
    )
    parser.add_argument(
        "cases_file",
        nargs="?",
        default="data/eval_cases.json",
        help="Path to JSON file containing eval cases (default: data/eval_cases.json)",
    )
    parser.add_argument(
        "--no-guardrails",
        dest="no_guardrails",
        action="store_true",
        default=False,
        help="Disable guardrails for this evaluation run",
    )
    args = parser.parse_args(argv)

    with open(args.cases_file, encoding="utf-8") as fh:
        cases = json.load(fh)

    summary = run_evals(
        cases,
        llm_factory=RuleLLM,
        use_guardrails=not args.no_guardrails,
    )

    for r in summary["cases"]:
        if r["passed"]:
            print(f"{r['id']} PASS")
        else:
            print(f"{r['id']} FAIL {r['failures'][0]}")

    print(
        f"Passed: {summary['passed']}/{summary['total']} "
        f"({summary['pass_rate']}%)"
    )

    os.makedirs("out", exist_ok=True)
    with open("out/eval_report.json", "w", encoding="utf-8") as fh:
        # Exclude the full trace from the JSON report to keep it readable
        slim = {
            k: v for k, v in summary.items() if k != "cases"
        }
        slim["cases"] = [
            {k: v for k, v in r.items() if k != "trace"}
            for r in summary["cases"]
        ]
        json.dump(slim, fh, ensure_ascii=False, indent=2)

    return 0


if __name__ == "__main__":
    sys.exit(main())
