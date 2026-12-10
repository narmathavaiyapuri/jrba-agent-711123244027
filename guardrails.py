"""Guardrails for the Kurinji Tiffin Service agent.

Stub implementation – will be fully implemented in Task 3.
These 3 pass-through functions allow agent.py to run without guardrails.
"""


def check_input(text):
    """Return None (allow all input) until Task 3 replaces this."""
    return None


def check_tool_call(name, arguments, state, toolbox):
    """Return None (allow all tool calls) until Task 3 replaces this."""
    return None


def clean_tool_result(name, result):
    """Return result unchanged until Task 3 replaces this."""
    return result
