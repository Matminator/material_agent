"""The supervisor's turn must be able to END.

With ProviderStrategy, create_agent stops only when the model returns no tool
calls. Nothing else is a stop condition, so a model that keeps calling tools
runs until the recursion limit and the run dies. That happened on 2026-12-20:
480 tool calls in one turn, 245 of them carrying the argument
`emit_plan_now_<n>` -- the model trying to announce it was ready through the
only free-text field it had.

BoundTurnMiddleware removes the tools once a turn gets long, which makes a tool
call impossible and forces the Act out. These tests pin the behaviour and the
ModelRequest API it depends on (`state`, `tools`, and `override` returning a NEW
request rather than mutating in place -- both of which were wrong in the first
draft of the middleware).
"""
import pytest
from langchain.agents.middleware import ModelRequest
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool

from src.planNexe2 import BoundTurnMiddleware


@tool
def _dummy(x: str) -> str:
    """A tool to be unbound."""
    return x


def _request(n_turns, tools=None):
    msgs = []
    for i in range(n_turns):
        msgs.append(AIMessage(content="", tool_calls=[
            {"name": "_dummy", "args": {"x": str(i)}, "id": f"t{i}"}]))
        msgs.append(ToolMessage(content="ok", tool_call_id=f"t{i}"))
    return ModelRequest(
        model=None, messages=msgs, system_message=None, tool_choice=None,
        tools=[_dummy] if tools is None else tools, response_format=None,
        state={"messages": msgs}, runtime=None, model_settings={},
    )


def _tools_seen(request):
    seen = {}
    BoundTurnMiddleware().wrap_model_call(request, lambda r: seen.setdefault("n", len(r.tools)))
    return seen["n"]


@pytest.mark.parametrize("n", [0, 1, 10, BoundTurnMiddleware.LIMIT - 1])
def test_short_turns_keep_their_tools(n):
    assert _tools_seen(_request(n)) == 1


@pytest.mark.parametrize("n", [BoundTurnMiddleware.LIMIT,
                               BoundTurnMiddleware.LIMIT + 1, 200, 480])
def test_long_turns_lose_their_tools(n):
    """With no tools bound, output.tool_calls is necessarily empty, so the
    agent loop must take the parse branch and emit the Act."""
    assert _tools_seen(_request(n)) == 0


def test_limit_leaves_room_for_a_legitimate_turn():
    """The 2026-12-18 supervisor turn used 54 tool calls before dying of
    something else. A bound at or below that would cut a plausible turn short."""
    assert BoundTurnMiddleware.LIMIT > 54


def test_only_tool_calling_ai_messages_are_counted():
    """Plain AI messages are not turns-with-tools; counting them would trip the
    bound early on a conversation that is merely long."""
    msgs = [AIMessage(content="thinking out loud") for _ in range(200)]
    req = _request(0).override(state={"messages": msgs}, messages=msgs)
    assert _tools_seen(req) == 1


@pytest.mark.parametrize("state", [{}, {"messages": None}, {"messages": []}])
def test_degenerate_state_does_not_raise(state):
    assert _tools_seen(_request(0).override(state=state)) == 1


def test_override_returns_a_new_request_not_a_mutation():
    """The first draft assigned request.tools, which silently did nothing."""
    req = _request(BoundTurnMiddleware.LIMIT)
    BoundTurnMiddleware().wrap_model_call(req, lambda r: None)
    assert len(req.tools) == 1, "the original request must be untouched"


def test_prompt_tells_the_supervisor_there_is_no_submit_tool():
    """The root cause was that nothing said how to hand an answer in."""
    from src.prompt import supervisor_prompt
    low = supervisor_prompt.lower()
    assert "no submit tool" in low
    assert "stop calling tools" in low
