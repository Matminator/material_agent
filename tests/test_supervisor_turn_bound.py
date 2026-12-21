"""The supervisor's turn must be able to END -- without breaking the request.

With ProviderStrategy, create_agent stops only when the model returns no tool
calls. Nothing else is a stop condition, so a model that keeps calling tools runs
until the recursion limit and the run dies. That happened on 2026-12-20: 480 tool
calls in one turn, 245 carrying the argument `emit_plan_now_<n>` -- the model
trying to announce it was ready through the only free-text field it had.

BoundTurnMiddleware forbids tool USE once a turn gets long, which makes a tool
call impossible and forces the Act out.

The mechanism matters as much as the threshold. The first draft used
`override(tools=[])`; changing `tools` invalidates every thinking block already
in the conversation (tools precede all of it in the compared prefix), and on
Sonnet 5.5 a failed prefix check is a possible 400 -- which would have traded a
turn-480 death for a turn-60 death. `tool_choice` is not part of the prefix, so
these tests pin BOTH that tool use is forbidden AND that `tools` is untouched.
"""
import pytest
from langchain.agents.middleware import ModelRequest
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool

from src.planNexe2 import BoundTurnMiddleware, DisableParallelToolCallsMiddleware


@tool
def _dummy(x: str) -> str:
    """A tool that must survive the bound."""
    return x


def _request(n_turns, settings=None):
    msgs = []
    for i in range(n_turns):
        msgs.append(AIMessage(content="", tool_calls=[
            {"name": "_dummy", "args": {"x": str(i)}, "id": f"t{i}"}]))
        msgs.append(ToolMessage(content="ok", tool_call_id=f"t{i}"))
    return ModelRequest(
        model=None, messages=msgs, system_message=None, tool_choice=None,
        tools=[_dummy], response_format=None, state={"messages": msgs},
        runtime=None, model_settings=dict(settings or {}),
    )


def _seen(request, with_chain=True):
    """What the model layer actually receives."""
    out = {}

    def inner(r):
        out["tools"] = len(r.tools)
        out["settings"] = dict(r.model_settings or {})
        return "RESP"

    if with_chain:
        # Real order: DisableParallelToolCalls outer, BoundTurn innermost.
        DisableParallelToolCallsMiddleware().wrap_model_call(
            request, lambda r: BoundTurnMiddleware().wrap_model_call(r, inner))
    else:
        BoundTurnMiddleware().wrap_model_call(request, inner)
    return out


@pytest.mark.parametrize("n", [0, 1, 10, BoundTurnMiddleware.LIMIT - 1])
def test_short_turns_are_untouched(n):
    s = _seen(_request(n))
    assert s["tools"] == 1
    assert s["settings"].get("tool_choice") is None


@pytest.mark.parametrize("n", [BoundTurnMiddleware.LIMIT,
                               BoundTurnMiddleware.LIMIT + 1, 200, 480])
def test_long_turns_forbid_tool_use(n):
    assert _seen(_request(n))["settings"]["tool_choice"] == {"type": "none"}


@pytest.mark.parametrize("n", [BoundTurnMiddleware.LIMIT, 480])
def test_tools_are_never_removed(n):
    """Removing tools invalidates the turn's thinking blocks -> possible 400.
    https://platform.claude.com/docs/en/build-with-claude/preserved-thinking/change-tools-or-instructions
    """
    assert _seen(_request(n))["tools"] == 1


@pytest.mark.parametrize("n", [BoundTurnMiddleware.LIMIT, 480])
def test_parallel_tool_calls_is_dropped(n):
    """ChatAnthropic folds parallel_tool_calls into tool_choice, but
    ToolChoiceNoneParam declares only `type`, so the merge would be malformed."""
    s = _seen(_request(n))["settings"]
    assert "parallel_tool_calls" not in s
    assert "disable_parallel_tool_use" not in str(s["tool_choice"])


def test_reapplying_stays_well_formed():
    """No 'already set' shortcut: an early return would skip the
    parallel_tool_calls strip and emit the malformed combination."""
    s = _seen(_request(BoundTurnMiddleware.LIMIT,
                       {"tool_choice": {"type": "none"}}))["settings"]
    assert s["tool_choice"] == {"type": "none"}
    assert "parallel_tool_calls" not in s


def test_limit_sits_between_the_healthy_turns_and_the_deaths():
    """Measured over all 531 Supervisor namespaces in the live run dir:
    largest turn that ENDED NORMALLY ~7 tool calls; the 2026-12-19 death was 29
    (context overflow); the 2026-12-20 death was 500 (recursion limit).

    So the bound must clear 7 comfortably AND fire below 29. An earlier draft
    used 60 on the belief that a healthy turn had taken 54 calls; that figure
    summed query_explog across all agents, and the turn was a death, not a
    healthy one. 60 would have fired on neither failure.
    """
    assert BoundTurnMiddleware.LIMIT > 7, "would cut short a normal turn"
    assert BoundTurnMiddleware.LIMIT < 29, "would not have fired before the 12-19 overflow"


def test_only_tool_calling_ai_messages_are_counted():
    msgs = [AIMessage(content="thinking out loud") for _ in range(200)]
    req = _request(0).override(state={"messages": msgs}, messages=msgs)
    assert _seen(req)["settings"].get("tool_choice") is None


@pytest.mark.parametrize("state", [{}, {"messages": None}, {"messages": []}])
def test_degenerate_state_does_not_raise(state):
    assert _seen(_request(0).override(state=state))["tools"] == 1


def test_override_returns_a_new_request_not_a_mutation():
    """The first draft assigned request.tools, which silently did nothing."""
    req = _request(BoundTurnMiddleware.LIMIT)
    _seen(req, with_chain=False)
    assert req.model_settings == {}, "the original request must be untouched"


def test_tool_choice_goes_through_model_settings():
    """factory.py's ProviderStrategy branch calls
    bind_tools(final_tools, **model_settings) and never passes
    request.tool_choice, so setting that attribute would be a silent no-op."""
    s = _seen(_request(BoundTurnMiddleware.LIMIT))
    assert s["settings"]["tool_choice"] == {"type": "none"}


def test_prompt_tells_the_supervisor_there_is_no_submit_tool():
    from src.prompt import supervisor_prompt
    low = supervisor_prompt.lower()
    assert "no submit tool" in low
    assert "stop calling tools" in low


def test_structured_response_guard_tests_for_None_not_absence():
    """factory.py writes state["structured_response"] = None on every model step
    that produced tool calls (500 such writes, all null, in the 2026-12-20
    namespace), so the key is always present. A `not in` test could never fire
    and the next line would raise AttributeError outside the try.
    """
    import inspect
    from src import planNexe2
    src = inspect.getsource(planNexe2)
    assert "agent_response.get('structured_response') is None" in src
    assert "if 'structured_response' not in agent_response" not in src


def test_a_400_is_retried_rather_than_fatal():
    """Both deaths that cost a run were 400s, and a retry gets a fresh subgraph
    namespace (empty message list), so starting the turn over is the cure."""
    import inspect
    from src import planNexe2
    src = inspect.getsource(planNexe2)
    assert "except (ContextOverflowError, ModelInvalidRequestError)" in src
    # and the concrete Anthropic errors must actually be caught by those
    from langchain_core.exceptions import ContextOverflowError, ModelInvalidRequestError
    from langchain_anthropic.chat_models import (
        AnthropicContextOverflowError, AnthropicInvalidRequestError)
    assert issubclass(AnthropicContextOverflowError, ContextOverflowError)
    assert issubclass(AnthropicInvalidRequestError, ModelInvalidRequestError)
