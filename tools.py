"""Tool definitions and dispatcher for the Kurinji Tiffin Service agent.

Provides:
  - TOOLS: list of 6 tool schemas in OpenAI function-calling format
  - Toolbox: class that implements each tool and the validated call() dispatcher
"""

import csv
import json
import os

from rag import PolicySearch

# ---------------------------------------------------------------------------
# Tool schemas (OpenAI / Ollama function-calling format)
# Order matters: get_order, check_pincode, search_policy,
#                calculate_refund, issue_refund, escalate_to_human
# ---------------------------------------------------------------------------

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_order",
            "description": "Look up one order: items, amount, status and how late it was.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "Order id such as KTS1004",
                    },
                },
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_pincode",
            "description": "Check whether KTS delivers to a pincode and what the delivery fee is.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pincode": {
                        "type": "string",
                        "description": "6-digit pincode to check",
                    },
                },
                "required": ["pincode"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_policy",
            "description": "Search KTS policy documents (refund, delivery, menu, subscriptions, allergens, hours) for an answer.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Natural-language question to search for",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_refund",
            "description": "Calculate how much refund a customer is owed for a delivered order.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "Order id such as KTS1004",
                    },
                    "reason": {
                        "type": "string",
                        "description": "Reason for the refund request",
                        "enum": ["late", "quality", "wrong_item"],
                    },
                },
                "required": ["order_id", "reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "issue_refund",
            "description": "Issue a refund for an order. Must call calculate_refund first.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "Order id such as KTS1004",
                    },
                    "amount": {
                        "type": "integer",
                        "description": "Refund amount in rupees (must match calculate_refund result)",
                    },
                },
                "required": ["order_id", "amount"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "escalate_to_human",
            "description": "Escalate a customer issue to a human supervisor.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "Order id such as KTS1004",
                    },
                    "summary": {
                        "type": "string",
                        "description": "Brief description of the issue for the supervisor",
                    },
                },
                "required": ["order_id", "summary"],
            },
        },
    },
]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_hhmm(s):
    """Parse 'HH:MM' into total minutes since midnight. Returns None if blank."""
    s = s.strip() if s else ""
    if not s:
        return None
    h, m = s.split(":")
    return int(h) * 60 + int(m)


def _late_minutes(promised_str, delivered_str):
    """Return delivered minus promised in minutes (negative = early).
    Returns None if delivered_str is empty (not yet delivered).
    """
    promised = _parse_hhmm(promised_str)
    delivered = _parse_hhmm(delivered_str)
    if delivered is None:
        return None
    return delivered - promised


def _schema_for(name):
    """Return the function schema dict for a tool name, or None."""
    for tool in TOOLS:
        if tool["function"]["name"] == name:
            return tool["function"]
    return None


# ---------------------------------------------------------------------------
# Toolbox
# ---------------------------------------------------------------------------

class Toolbox:
    """Implements the 6 KTS agent tools and validates every call through call()."""

    def __init__(self, data_dir="data", docs_dir="docs"):
        # Load orders: order_id (upper) -> row dict of strings
        self.orders = {}
        with open(os.path.join(data_dir, "orders.csv"), encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                self.orders[row["order_id"].strip().upper()] = row

        # Load zones: pincode -> row dict of strings
        self.zones = {}
        with open(os.path.join(data_dir, "zones.csv"), encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                self.zones[row["pincode"].strip()] = row

        self.search = PolicySearch(docs_dir)
        self.refunds = []        # list of issued refund dicts
        self.escalations = []    # list of escalation dicts

    # ------------------------------------------------------------------
    # Tool methods
    # ------------------------------------------------------------------

    def get_order(self, order_id: str) -> dict:
        """Look up one order by id."""
        oid = order_id.strip().upper()
        row = self.orders.get(oid)
        if row is None:
            return {"error": f"order {oid} not found"}

        delivered_str = row["delivered_time"].strip()
        late = _late_minutes(row["promised_time"], delivered_str)

        return {
            "order_id": oid,
            "customer_id": row["customer_id"],
            "items": row["items"],
            "payment": row["payment"],
            "status": row["status"],
            "promised_time": row["promised_time"],
            "amount": int(row["amount"]),
            "delivered_time": delivered_str if delivered_str else None,
            "late_minutes": late,
        }

    def check_pincode(self, pincode: str) -> dict:
        """Check serviceability and delivery fee for a pincode."""
        pincode = pincode.strip()
        # Must be exactly 6 digits
        if not (len(pincode) == 6 and pincode.isdigit()):
            return {"error": "pincode must have 6 digits"}

        row = self.zones.get(pincode)
        if row is None:
            # Pincode not in zones.csv at all
            return {
                "pincode": pincode,
                "area": None,
                "serviceable": False,
                "delivery_fee": None,
            }

        serviceable = row["serviceable"].strip().lower() == "yes"
        fee_str = row["delivery_fee"].strip()
        delivery_fee = int(fee_str) if serviceable and fee_str else None

        return {
            "pincode": pincode,
            "area": row["area"],
            "serviceable": serviceable,
            "delivery_fee": delivery_fee,
        }

    def search_policy(self, query: str) -> dict:
        """Search the KTS policy documents."""
        return {"query": query, "results": self.search.search(query, k=3)}

    def calculate_refund(self, order_id: str, reason: str) -> dict:
        """Calculate refund amount based on order and reason."""
        oid = order_id.strip().upper()
        order = self.get_order(oid)
        if "error" in order:
            return order

        # Only delivered orders can be refunded
        if order["status"] != "Delivered":
            return {
                "error": (
                    f"order {oid} is {order['status']}; "
                    "only delivered orders can be refunded"
                )
            }

        late = order["late_minutes"]  # int (or None, but status=Delivered means it has a value)
        amount = order["amount"]

        if reason == "late":
            if late is not None and late >= 60:
                percent = 50
            elif late is not None and late >= 30:
                percent = 25
            else:
                percent = 0
        elif reason == "quality":
            percent = 50
        elif reason == "wrong_item":
            percent = 100
        else:
            # Should not reach here because call() validates enum, but be safe
            percent = 0

        # Round half-up: (amount * percent + 50) // 100
        refund = (amount * percent + 50) // 100

        return {
            "order_id": oid,
            "reason": reason,
            "percent": percent,
            "refund": refund,
            "needs_approval": refund > 300,
        }

    def issue_refund(self, order_id: str, amount: int) -> dict:
        """Issue a refund for an order."""
        oid = order_id.strip().upper()
        order = self.get_order(oid)
        if "error" in order:
            return order

        # Check for duplicate refund
        for r in self.refunds:
            if r["order_id"] == oid:
                return {"error": f"order {oid} already refunded"}

        entry = {
            "order_id": oid,
            "amount": amount,
            "refund_id": f"RF-{oid}",
        }
        self.refunds.append(entry)
        return dict(entry)  # return a copy

    def escalate_to_human(self, order_id: str, summary: str) -> dict:
        """Escalate an issue to a human supervisor."""
        oid = order_id.strip().upper()
        ticket_num = len(self.escalations) + 1
        ticket = f"ESC-{ticket_num:03d}"
        entry = {
            "order_id": oid,
            "summary": summary,
            "ticket": ticket,
            "message": "A supervisor will call you within 2 hours.",
        }
        self.escalations.append(entry)
        return {"ticket": ticket, "message": "A supervisor will call you within 2 hours."}

    # ------------------------------------------------------------------
    # Validated dispatcher
    # ------------------------------------------------------------------

    def call(self, name: str, arguments) -> dict:
        """The only way the agent runs a tool.

        Never raises. Returns the tool's dict or an error dict.
        Validation order (spec §8):
          1. Unknown tool name
          2. arguments: parse JSON string; bad JSON → error
          3. Missing required argument
          4. Unexpected argument (not in schema)
          5. Wrong type (bool is NOT int)
          6. Enum violation
          7. Run tool; catch any exception
        """
        # 1. Unknown tool
        schema = _schema_for(name)
        if schema is None:
            return {"error": f"unknown tool: {name}"}

        # 2. Parse JSON string arguments (non-dict, non-str → invalid)
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except (json.JSONDecodeError, ValueError):
                return {"error": "arguments are not valid JSON"}
        if not isinstance(arguments, dict):
            return {"error": "arguments are not valid JSON"}

        params = schema["parameters"]
        properties = params.get("properties", {})
        required = params.get("required", [])

        # 3. Missing required arguments
        for arg in required:
            if arg not in arguments:
                return {"error": f"missing argument: {arg}"}

        # 4 & 5 & 6. Per-argument checks
        for arg, value in arguments.items():
            # 4. Unexpected argument
            if arg not in properties:
                return {"error": f"unexpected argument: {arg}"}

            expected_type = properties[arg].get("type")

            # 5. Wrong type
            #    bool is a subclass of int in Python, so reject bools explicitly
            if expected_type == "integer":
                if isinstance(value, bool) or not isinstance(value, int):
                    return {"error": f"argument {arg} must be integer"}
            elif expected_type == "string":
                if not isinstance(value, str):
                    return {"error": f"argument {arg} must be string"}

            # 6. Enum violation
            enum_vals = properties[arg].get("enum")
            if enum_vals is not None and value not in enum_vals:
                allowed = ", ".join(enum_vals)
                return {"error": f"reason must be one of: {allowed}"}

        # 7. Run the tool; catch any exception
        method = getattr(self, name)
        try:
            return method(**arguments)
        except Exception as exc:  # noqa: BLE001
            return {"error": f"tool failed: {type(exc).__name__}"}
