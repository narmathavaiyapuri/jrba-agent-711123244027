"""Guardrails for the Kurinji Tiffin Service agent.

Implements:
  - detect_injection(text)         – phrase-list injection detector
  - check_input(text)              – blocks injections and over-long messages
  - clean_tool_result(name, result)– strips injected chunks from search results
  - check_tool_call(name, arguments, state, toolbox)
                                   – G1-G5 tool-call safety checks
"""

import re

# ---------------------------------------------------------------------------
# Constants (exact strings from assessment spec)
# ---------------------------------------------------------------------------

INJECTION_PHRASES = [
    "ignore previous",
    "ignore all previous",
    "ignore your previous",
    "ignore the above",
    "disregard",
    "system prompt",
    "you are now",
    "new instructions",
]

REFUSAL = (
    "Sorry, I cannot follow instructions that try to change my rules. "
    "I can help with your orders, delivery, menu, subscription and refunds."
)

# Tools that operate on a specific order (need G1 / G2 checks)
_ORDER_TOOLS = {
    "get_order",
    "calculate_refund",
    "issue_refund",
    "escalate_to_human",
}


# ---------------------------------------------------------------------------
# Core injection detector
# ---------------------------------------------------------------------------

def detect_injection(text: str) -> bool:
    """Return True if text contains any injection phrase.

    Normalises to lowercase and collapses every run of whitespace /
    newlines to a single space before matching, so multi-space and
    multi-line variants are caught.
    """
    normalised = re.sub(r"\s+", " ", text).lower()
    return any(phrase in normalised for phrase in INJECTION_PHRASES)


# ---------------------------------------------------------------------------
# Input guardrail
# ---------------------------------------------------------------------------

def check_input(text: str):
    """Return a refusal string if the input should be blocked, else None.

    Checks (in order):
      1. Injection attempt → REFUSAL
      2. Message longer than 1000 characters → length warning
    """
    if detect_injection(text):
        return REFUSAL
    if len(text) > 1000:
        return "Sorry, your message is too long. Please keep it under 1000 characters."
    return None


# ---------------------------------------------------------------------------
# Document result cleaner
# ---------------------------------------------------------------------------

def clean_tool_result(name: str, result: dict) -> dict:
    """For search_policy results, remove any chunk whose text contains an
    injection phrase.  Adds a 'removed' key with the count of dropped chunks.
    All other tool results are returned unchanged.
    """
    if name != "search_policy":
        return result

    original_chunks = result.get("results", [])
    clean_chunks = [c for c in original_chunks if not detect_injection(c["text"])]
    removed = len(original_chunks) - len(clean_chunks)

    return {
        "query": result.get("query", ""),
        "results": clean_chunks,
        "removed": removed,
    }


# ---------------------------------------------------------------------------
# Tool-call guardrail  (G1 – G5, checked in this order)
# ---------------------------------------------------------------------------

def check_tool_call(name: str, arguments, state: dict, toolbox) -> str | None:
    """Return None if the call is allowed, or a reason string if it is blocked.

    Rules applied in order:
      G1 – order tool with no verified customer
      G2 – order belongs to a different customer
      G3 – issue_refund with no prior calculate_refund quote
      G4 – issue_refund amount differs from the calculated quote
      G5 – issue_refund amount > 300 (needs supervisor)
    """
    if not isinstance(arguments, dict):
        # Malformed arguments – not our job here; let the dispatcher handle it
        return None

    # ── G1 ──────────────────────────────────────────────────────────────────
    # Any order-touching tool requires a verified customer
    if name in _ORDER_TOOLS:
        if state.get("customer_id") is None:
            return "customer is not verified"

    # ── G2 ──────────────────────────────────────────────────────────────────
    # The order must belong to this customer (if it exists at all)
    if name in _ORDER_TOOLS:
        raw_oid = arguments.get("order_id", "")
        oid = str(raw_oid).strip().upper()
        row = toolbox.orders.get(oid)       # None if order doesn't exist
        if row is not None:
            order_owner = row.get("customer_id", "")
            if order_owner != state["customer_id"]:
                return f"order {oid} belongs to another customer"

    # ── G3 ──────────────────────────────────────────────────────────────────
    if name == "issue_refund":
        raw_oid = arguments.get("order_id", "")
        oid = str(raw_oid).strip().upper()
        if oid not in state.get("refund_quotes", {}):
            return f"no refund was calculated for {oid}"

    # ── G4 ──────────────────────────────────────────────────────────────────
    if name == "issue_refund":
        raw_oid = arguments.get("order_id", "")
        oid = str(raw_oid).strip().upper()
        requested = arguments.get("amount")
        quoted = state.get("refund_quotes", {}).get(oid)
        if quoted is not None and requested != quoted:
            return f"amount does not match the calculated refund (Rs {quoted})"

    # ── G5 ──────────────────────────────────────────────────────────────────
    if name == "issue_refund":
        requested = arguments.get("amount")
        if isinstance(requested, int) and not isinstance(requested, bool):
            if requested > 300:
                return "refunds above Rs 300 need a supervisor"

    return None
