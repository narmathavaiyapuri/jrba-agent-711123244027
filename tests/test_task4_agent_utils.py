import agent_utils


def test_parse_tool_call_handles_nested_json():
    result = agent_utils.parse_tool_call(
        'Action: {"name": "get_order", "arguments": {"order_id": "KTS1004"}}'
    )
    assert result == ("get_order", {"order_id": "KTS1004"})


def test_trim_history_preserves_system_message():
    messages = [
        {"role": "system", "content": "System prompt"},
        {"role": "user", "content": "old"},
        {"role": "assistant", "content": "reply"},
        {"role": "user", "content": "latest"},
    ]
    result = agent_utils.trim_history(messages, 2)
    assert result[0] == messages[0]
    assert len(result) == 2
