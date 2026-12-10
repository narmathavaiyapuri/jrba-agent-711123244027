import agent_utils


def test_parse_tool_call_handles_nested_json():
    result = agent_utils.parse_tool_call(
        'Action: {"name": "get_order", "arguments": {"order_id": "KTS1004"}}'
    )
    assert result == ("get_order", {"order_id": "KTS1004"})
