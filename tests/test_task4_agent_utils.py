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


def test_should_stop_handles_missing_tool_calls():
    assert agent_utils.should_stop(1, 6, {}) is True


def test_should_stop_at_max_steps_boundary():
    response = {"tool_calls": [{"name": "get_order", "arguments": {}}]}
    assert agent_utils.should_stop(6, 6, response) is True




def test_repeated_call_requires_same_name_and_arguments():
    previous = {"name": "get_order", "arguments": {"order_id": "KTS1004"}}
    current = {"name": "get_order", "arguments": {"order_id": "KTS2005"}}
    assert agent_utils.is_repeated_call(previous, current) is False


def test_estimate_tokens_rounds_up():
    assert agent_utils.estimate_tokens("12345") == 2


def test_redact_phone_handles_underscore_adjacent_number():
    text = "customer_9876543210_id"
    result = agent_utils.redact_phone(text)
    assert "9876543210" not in result
