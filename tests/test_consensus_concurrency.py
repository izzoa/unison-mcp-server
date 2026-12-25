"""Overlapping consensus calls on the one tool instance a server keeps. Model calls are faked."""

from __future__ import annotations

import asyncio
import contextlib
import json

import pytest

from providers import claude_cli
from tests.test_consensus_teams import FLASH, PRO, THIRD, arguments, fakes  # noqa: F401  (a fixture)
from tools.consensus import ConsensusTool
from utils.conversation_memory import get_thread

FIRST, SECOND = "Should we adopt A?", "Should we adopt B?"


async def call(tool, **extra):
    return json.loads((await tool.execute_workflow(arguments(**extra)))[0].text)


def saved_steps(response):
    offer = response.get("continuation_offer")
    thread = get_thread(offer["continuation_id"] if offer else response["continuation_id"])
    return [step["step"] for step in thread.turns[-1].model_metadata["work_history"]]


async def test_a_call_made_while_another_waits_changes_nothing_of_it(fakes, monkeypatch):  # noqa: F811
    """The second member of the first call starts only after a whole second call has run."""

    waiting, release = asyncio.Event(), asyncio.Event()

    @contextlib.asynccontextmanager
    async def turn():
        waiting.set()
        await release.wait()
        yield

    monkeypatch.setattr(claude_cli, "turn", turn)
    monkeypatch.setattr(ConsensusTool, "_runs_in_claude_code", staticmethod(lambda model: model == THIRD))
    tool = ConsensusTool()

    first = asyncio.create_task(call(tool, step=FIRST, models=[{"model": FLASH}, {"model": THIRD}]))
    await waiting.wait()
    second = await call(tool, step=SECOND, models=[{"model": PRO}])
    release.set()
    response = await first

    assert [prompt for model, _, prompt in fakes.requests if model == THIRD] == [FIRST]
    assert response["complete_consensus"]["initial_prompt"] == FIRST
    assert response["metadata"]["models_consulted"] == [f"{FLASH}:neutral", f"{THIRD}:neutral"]
    assert saved_steps(response) == [FIRST] and saved_steps(second) == [SECOND]


@pytest.mark.parametrize("next_step_required", [True, False])
async def test_a_later_step_repeats_its_own_conversation(fakes, next_step_required):  # noqa: F811
    tool = ConsensusTool()
    first = await call(tool, step=FIRST, models=[{"model": FLASH}])
    await call(tool, step=SECOND, models=[{"model": PRO}])

    later = await call(
        tool,
        step="Synthesize",
        step_number=2,
        total_steps=2,
        next_step_required=next_step_required,
        continuation_id=first["continuation_offer"]["continuation_id"],
    )

    assert [r["model"] for r in later["accumulated_responses"]] == [FLASH]
    assert later["metadata"]["models_consulted"] == [f"{FLASH}:neutral"]
    if not next_step_required:
        assert later["complete_consensus"]["initial_prompt"] == FIRST
    assert saved_steps(later) == [FIRST, "Synthesize"]


async def test_a_continued_conversation_keeps_its_own_history(fakes):  # noqa: F811
    tool = ConsensusTool()
    first = await call(tool, step=FIRST, models=[{"model": FLASH}])
    await call(tool, step=SECOND, models=[{"model": PRO}])

    again = await call(
        tool,
        step="Once more",
        models=[{"model": FLASH}],
        continuation_id=first["continuation_offer"]["continuation_id"],
    )

    assert saved_steps(again) == [FIRST, "Once more"]
