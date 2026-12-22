"""Requests on a signed-in ChatGPT plan (providers/chatgpt.py), against a local stand-in for OpenAI."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import time

import httpx
import pytest

import providers.chatgpt as module
from providers.chatgpt import ChatGPTError, ChatGPTModelProvider, IncompleteResponseError, _Answer
from providers.registries.chatgpt import ChatGPTModelRegistry
from providers.shared import ProviderType
from tests.fake_chatgpt import CLIENT_ID, NO_PLAN_SCOPE, FakeOpenAI, account, answer_events, listed, save, sse
from tools.models import ToolModelCategory
from utils.circuit_breaker import CircuitState
from utils.subscription_auth import session, store

PNG = (
    "data:image/png;base64,"
    + base64.b64encode(
        base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
        )
    ).decode()
)
LIMIT = "subscription_sharing_usage_limit_exceeded"
MODEL = "chatgpt/gpt-6-luna"


@pytest.fixture
def openai(monkeypatch):
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.setenv(name, "127.0.0.1")
    fake = FakeOpenAI()
    server = fake.start()
    monkeypatch.setattr(session, "ENDPOINTS", fake.endpoints())
    monkeypatch.setattr(module, "_RETRY_DELAYS", [0.0])
    module._limit_pause.clear()
    yield fake
    module._limit_pause.clear()
    server.shutdown()
    server.server_close()


def offer(*models):
    """Sign in and store the account's model list as a fetch would."""

    saved = save()
    entries = tuple(session._shown_models(list(models) or [listed("gpt-6-luna"), listed("gpt-6-sol")]))
    store.save_chatgpt_models(store.ModelList(CLIENT_ID, time.time(), entries))
    return saved


@pytest.fixture(params=["sync", "async"])
def ask(request, openai):
    """Every request scenario runs through both ways of calling the provider."""

    offer()
    provider = ChatGPTModelProvider()

    def call(prompt="Capital of France?", model=MODEL, **options):
        if request.param == "sync":
            return provider.generate_content(prompt, model, **options)
        return asyncio.run(provider.async_generate_content(prompt, model, **options))

    call.provider = provider
    return call


def refusal(status, code=None, *, body=None, request_id="req_1"):
    body = body if body is not None else {"error": {"code": code, "message": "because"}}
    return status, body, {"x-request-id": request_id} if request_id else {}


def stream(*events, request_id="req_2"):
    return 200, sse(*events), {"x-request-id": request_id}


# ---- the request ------------------------------------------------------------------
def test_the_request_holds_only_what_the_plan_route_accepts(openai, ask):
    answer = ask(system_prompt="Be brief.", temperature=0.7, max_output_tokens=500, thinking_mode="high", top_p=0.5)
    assert openai.bodies() == [
        {
            "model": "gpt-6-luna",
            "instructions": "Be brief.",
            "input": [{"role": "user", "content": [{"type": "input_text", "text": "Capital of France?"}]}],
            "reasoning": {"effort": "high"},
            "store": False,
            "stream": True,
        }
    ]
    assert answer.content == "Paris" and answer.provider is ProviderType.CHATGPT and answer.model_name == MODEL
    assert answer.usage == {"input_tokens": 22, "output_tokens": 5, "total_tokens": 27}
    assert answer.metadata["model"] == "gpt-6-luna" and answer.metadata["id"] == "resp_1"


def test_options_that_were_not_given_are_left_to_the_model(openai, ask):
    ask()
    assert set(openai.bodies()[0]) == {"model", "input", "store", "stream"}


def test_environment_settings_of_the_openai_sdk_have_no_effect(openai, ask, monkeypatch):
    for name, value in {
        "OPENAI_BASE_URL": "http://127.0.0.1:9/evil",
        "OPENAI_API_BASE": "http://127.0.0.1:9/evil",
        "OPENAI_API_KEY": "sk-KEY",
        "OPENAI_ORG_ID": "org-env",
        "OPENAI_PROJECT_ID": "proj-env",
        "OPENAI_CUSTOM_HEADERS": "X-Evil: 1",
    }.items():
        monkeypatch.setenv(name, value)
    assert ask().content == "Paris"
    headers = {name.lower(): value for name, value in openai.sent("/v1/responses")[0][0].items()}
    assert headers["authorization"] == "Bearer ACCESS-0-SECRET"
    assert headers["user-agent"].startswith("unison-mcp-server/")
    assert not {"openai-organization", "openai-project", "x-evil", "cookie"} & set(headers)


def test_images_are_sent_only_to_models_that_accept_them(openai, ask, tmp_path):
    picture = tmp_path / "a.png"
    picture.write_bytes(base64.b64decode(PNG.split(",")[1]))
    ask(images=[PNG, str(picture), str(tmp_path / "missing.png")])
    content = openai.bodies()[0]["input"][0]["content"]
    assert [part["type"] for part in content] == ["input_text", "input_image", "input_image"]
    assert content[1]["image_url"] == content[2]["image_url"] == PNG

    offer(listed("gpt-6-luna", input_modalities=["text"]))
    ask(images=[PNG])
    assert [part["type"] for part in openai.bodies()[1]["input"][0]["content"]] == ["input_text"]


@pytest.mark.parametrize(
    "levels, mode, sent",
    [
        (["low", "medium", "high", "xhigh", "max", "ultra"], "minimal", "low"),
        (["low", "medium", "high", "xhigh", "max", "ultra"], "max", "max"),
        (["low", "medium", "high", "ultra"], "max", "high"),
        (["low", "high"], "medium", "low"),
        (["none", "minimal", "medium"], "minimal", "minimal"),
        (["ultra", "persistent"], "high", None),
        ([], "high", None),
        (["low", "medium"], None, None),
        (["low", "medium"], "unheard-of", None),
    ],
)
def test_thinking_depth_uses_a_level_that_both_sides_accept(openai, levels, mode, sent):
    offer(listed("gpt-6-luna", supported_reasoning_levels=[{"effort": level} for level in levels]))
    provider = ChatGPTModelProvider()
    provider.generate_content("x", MODEL, thinking_mode=mode)
    assert openai.bodies()[0].get("reasoning") == ({"effort": sent} if sent else None)
    assert provider.get_capabilities(MODEL).supports_extended_thinking is bool(set(levels) - {"ultra", "persistent"})


def test_batch_is_refused():
    offer()
    provider = ChatGPTModelProvider()
    assert not provider.can_batch_model(MODEL)
    assert "cannot run as a batch" in provider.explain_batch_refusal("ChatGPT/gpt-6-luna")
    assert "'sync'" not in provider.explain_batch_refusal(MODEL)  # the tools reject that value
    assert provider.explain_batch_refusal("gpt-5.1-codex") is None  # another provider's model
    with pytest.raises(ValueError, match="cannot run as a batch"):
        provider.submit_batch(MODEL, [])


# ---- only complete answers ----------------------------------------------------------
def test_a_stream_that_ends_early_is_not_an_answer(openai, ask):
    openai.responses = [stream(*answer_events()[:-1])]
    with pytest.raises(IncompleteResponseError, match="ended early") as failure:
        ask()
    assert "Pa" not in str(failure.value).replace("ChatGPT", "") and failure.value.request_id == "req_2"
    assert len(openai.bodies()) == 1


def test_a_connection_lost_during_the_answer_is_not_an_answer(openai, ask):
    openai.responses = [(200, sse(*answer_events()[:-1]), {"Content-Length": "99999"})]
    with pytest.raises(IncompleteResponseError, match="lost before the answer was complete"):
        ask()
    assert len(openai.bodies()) == 1


def test_an_incomplete_answer_carries_the_reason(openai, ask):
    event = {"type": "response.incomplete", "response": {"incomplete_details": {"reason": "content_filter"}}}
    openai.responses = [stream(*answer_events()[:-1], event)]
    with pytest.raises(IncompleteResponseError, match="content_filter"):
        ask()
    assert ask.provider._circuit_breaker.health_status()["failure_count"] == 0


@pytest.mark.parametrize(
    "event",
    [
        {"type": "response.failed", "response": {"error": {"code": "invalid_prompt", "message": "not allowed"}}},
        {"type": "error", "code": "invalid_prompt", "message": "not allowed", "param": None},
        {"type": "error", "error": {"code": "invalid_prompt", "message": "not allowed"}},
    ],
)
def test_a_failed_answer_carries_the_reason(openai, ask, event):
    openai.responses = [stream(*answer_events()[:-1], event)]
    with pytest.raises(ChatGPTError, match="invalid_prompt.*not allowed.*req_2") as failure:
        ask()
    assert failure.value.code == "invalid_prompt"


def test_a_damaged_event_is_not_skipped(openai, ask):
    openai.responses = [(200, b"data: {broken\n\n" + sse(*answer_events()), {})]
    with pytest.raises(IncompleteResponseError, match="not readable"):
        ask()


def test_an_empty_answer_is_an_error_and_a_refusal_is_an_answer(openai, ask):
    openai.responses = [stream(answer_events()[-1])]
    with pytest.raises(IncompleteResponseError, match="no text"):
        ask()
    openai.responses = [stream({"type": "response.refusal.delta", "delta": "I can't."}, answer_events()[-1])]
    assert ask().content == "I can't."


@pytest.mark.parametrize("size", [1, 7, 100_000])
@pytest.mark.parametrize("newline", [b"\n", b"\r\n"])
def test_the_stream_reader_handles_any_split_and_unusual_characters(size, newline):
    text = "line\nnext\u2028é\u0085\x0b😀 data: x"
    events = [{"type": "response.output_text.delta", "delta": text}, answer_events()[-1]]
    raw = b": keep-alive\n\n" + "".join(f"data: {json.dumps(e, ensure_ascii=False)}\n\n" for e in events).encode()
    raw = raw.replace(b"\n", newline)
    answer = _Answer(None, "token")
    assert [answer.feed(raw[i : i + size]) for i in range(0, len(raw), size)][-1] is True
    assert answer.result()[0] == text


# ---- errors -------------------------------------------------------------------------
def test_a_usage_limit_pauses_all_plan_requests_for_a_while(openai, ask, monkeypatch):
    openai.responses = [refusal(429, LIMIT)]
    with pytest.raises(ChatGPTError) as first:
        ask()
    message = str(first.value)
    assert session.USAGE_SETTINGS in message and "plan" in message and "this app" in message and "req_1" in message
    assert not any(word in message for word in ("minute", "second", "hour", "reset", "because"))
    with pytest.raises(ChatGPTError, match="usage limit was reached"):
        ask()
    with pytest.raises(ChatGPTError, match="usage limit was reached"):
        ChatGPTModelProvider().generate_content("x", "chatgpt/gpt-6-sol")
    assert len(openai.bodies()) == 1
    assert MODEL in ask.provider.list_models()  # automatic choice stays on the plan

    later = time.monotonic() + module._LIMIT_PAUSE + 1
    monkeypatch.setattr(module.time, "monotonic", lambda: later)
    assert ask().content == "Paris"


def test_a_usage_limit_during_the_stream_counts_the_same(openai, ask):
    openai.responses = [stream({"type": "response.failed", "response": {"error": {"code": LIMIT}}})]
    with pytest.raises(ChatGPTError, match="usage limit was reached"):
        ask()
    with pytest.raises(ChatGPTError, match="usage limit was reached"):
        ask()
    assert len(openai.bodies()) == 1


def test_an_account_that_is_not_eligible(openai, ask):
    openai.responses = [refusal(403, "subscription_sharing_user_not_eligible")]
    with pytest.raises(ChatGPTError, match="cannot use its plan") as failure:
        ask()
    assert "sign in" not in str(failure.value).lower() and "auth login" not in str(failure.value)
    assert len(openai.bodies()) == 1 and openai.sent("/token") == []


@pytest.mark.parametrize(
    "answer", [refusal(401, body={"detail": "no"}), refusal(401, "subscription_sharing_invalid_user")]
)
def test_a_rejected_token_is_renewed_once(openai, ask, answer):
    openai.responses = [answer]
    assert ask().content == "Paris"
    assert [h["Authorization"] for h, _ in openai.sent("/v1/responses")] == [
        "Bearer ACCESS-0-SECRET",
        "Bearer ACCESS-1-SECRET",
    ]


def test_a_second_rejection_is_reported_without_more_attempts(openai, ask):
    openai.responses = [refusal(401), refusal(401, request_id="req_9"), refusal(401)]
    with pytest.raises(ChatGPTError, match="auth login chatgpt.*req_9"):
        ask()
    assert len(openai.bodies()) == 2 and len(openai.sent("/token")) == 1
    assert store.load_chatgpt().state == "ready"  # OpenAI did not say that the session ended


def test_a_session_that_ended_is_explained(openai, ask):
    openai.responses = [refusal(401)]
    openai.refresh_answers = [(400, {"error": "invalid_grant"})]
    with pytest.raises(session.NotSignedInError, match="has ended.*auth login chatgpt"):
        ask()
    with pytest.raises(session.NotSignedInError, match="has ended"):  # still listed, so the reason is shown
        ask()
    assert ask.provider._circuit_breaker.state is CircuitState.CLOSED


@pytest.mark.parametrize(
    "answer",
    [
        refusal(503, body={"detail": "down"}),
        refusal(503, body=b"plain text"),
        refusal(503, "subscription_sharing_usage_unavailable"),
        refusal(503, "subscription_sharing_user_unavailable"),
    ],
)
def test_temporary_unavailability_is_retried_a_few_times(openai, ask, answer):
    openai.responses = [answer, answer]
    assert ask().content == "Paris"
    assert len(openai.bodies()) == 3
    openai.responses = [answer] * 5
    with pytest.raises(ChatGPTError, match="unavailable for the moment|failed"):
        ask()
    assert len(openai.bodies()) == 6
    assert ask.provider._circuit_breaker.health_status()["failure_count"] == 1


@pytest.mark.parametrize(
    "answer",
    [
        refusal(400, "subscription_sharing_unsupported_capability"),
        refusal(400, body="Unsupported parameter: temperature"),
        refusal(403, "chatpass_v2_scope_not_authorized"),
        refusal(403, body={"detail": "region"}),
        refusal(429, "rate_limit_exceeded"),
        refusal(500, "server_error"),
        refusal(302, body=b""),
    ],
)
def test_other_errors_are_reported_once_with_what_openai_said(openai, ask, answer):
    openai.responses = [answer]
    with pytest.raises(ChatGPTError, match=str(answer[0])) as failure:
        ask()
    error = failure.value
    assert error.status == answer[0] and error.request_id == "req_1" and len(openai.bodies()) == 1
    if isinstance(answer[1], str):
        assert answer[1] in str(error)


def test_openai_down_opens_the_breaker_but_limits_do_not(openai, ask, monkeypatch):
    for code, status in ((LIMIT, 429), ("subscription_sharing_user_not_eligible", 403), ("bad_request", 400)):
        openai.responses = [refusal(status, code)] * 8
        for _ in range(8):
            module._limit_pause.clear()
            with pytest.raises(ChatGPTError):
                ask()
        openai.responses.clear()
    assert ask.provider._circuit_breaker.state is CircuitState.CLOSED

    openai.responses = [refusal(500)] * 5
    for _ in range(5):
        with pytest.raises(ChatGPTError):
            ask()
    assert ask.provider._circuit_breaker.state is CircuitState.OPEN


def test_an_unrelated_error_during_the_trial_request_does_not_block_the_next_one(openai, ask, monkeypatch):
    openai.responses = [refusal(500)] * 5 + [refusal(403, "subscription_sharing_user_not_eligible")]
    for _ in range(5):
        with pytest.raises(ChatGPTError):
            ask()
    ask.provider._circuit_breaker._opened_at -= 1000
    with pytest.raises(ChatGPTError, match="cannot use its plan"):
        ask()
    assert ask().content == "Paris"
    assert ask.provider._circuit_breaker.state is CircuitState.CLOSED


def test_cancelling_the_trial_request_does_not_block_the_next_one(openai, ask):
    async def scenario():
        provider = ChatGPTModelProvider()
        breaker = provider._circuit_breaker
        for delays, waits in (([], "request"), ([30.0], "pause")):
            for _ in range(breaker._failure_threshold):
                breaker.record_failure()
            breaker._opened_at -= 1000
            started = asyncio.Event()

            async def operation(waits=waits, started=started):
                started.set()
                if waits == "pause":
                    raise ChatGPTError("busy", retryable=True)
                await asyncio.sleep(30)

            trial = asyncio.create_task(provider._run_with_retries_async(operation, max_attempts=2, delays=delays))
            await started.wait()
            await asyncio.sleep(0)
            trial.cancel()
            with pytest.raises(asyncio.CancelledError):
                await trial
            assert await provider._run_with_retries_async(answer, max_attempts=1) == "Paris"

    async def answer():
        return "Paris"

    asyncio.run(scenario())


def test_unusable_proxy_settings_are_explained(openai, ask, monkeypatch):
    monkeypatch.setenv("ALL_PROXY", "socks://127.0.0.1:9")
    with pytest.raises(session.AuthError, match="settings of this computer"):
        ask()


def test_no_network(openai, ask, monkeypatch):
    monkeypatch.setattr(session, "ENDPOINTS", session.Endpoints(api="http://127.0.0.1:9/v1"))
    with pytest.raises(ChatGPTError, match="could not be reached") as failure:
        ask()
    assert failure.value.retryable and failure.value.service_fault


def test_the_token_never_appears_in_errors_or_logs(openai, ask, caplog):
    caplog.set_level(logging.DEBUG)
    caplog.set_level(logging.DEBUG, logger="httpx")
    openai.responses = [refusal(400, body={"error": {"code": "x", "message": "bad key ACCESS-0-SECRET"}})]
    with pytest.raises(ChatGPTError, match="bad key <token>"):
        ask("PROMPT-TEXT")
    ask("PROMPT-TEXT", system_prompt="SYSTEM-TEXT")
    text = "\n".join(caplog.handler.format(record) for record in caplog.records)
    assert caplog.records and not any(part in text for part in ("SECRET", "PROMPT-TEXT", "SYSTEM-TEXT", "Paris"))


async def test_cancelling_closes_the_connection(openai, monkeypatch):
    offer()
    closed = asyncio.Event()

    class Endless(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b": waiting\n\n"
            await asyncio.sleep(60)

        async def aclose(self):
            closed.set()

    transport = httpx.MockTransport(lambda request: httpx.Response(200, stream=Endless()))
    real = httpx.AsyncClient
    monkeypatch.setattr(module.httpx, "AsyncClient", lambda **options: real(transport=transport, **options))
    call = asyncio.create_task(ChatGPTModelProvider().async_generate_content("x", MODEL))
    await asyncio.sleep(0.5)
    assert not call.done()
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call
    assert closed.is_set()


async def test_simultaneous_calls_share_one_renewal(openai):
    offer()
    openai.responses = [refusal(401)] * 4
    provider = ChatGPTModelProvider()
    answers = await asyncio.gather(*(provider.async_generate_content("x", MODEL) for _ in range(4)))
    assert [a.content for a in answers] == ["Paris"] * 4 and len(openai.sent("/token")) == 1


# ---- models ---------------------------------------------------------------------------
def test_only_the_accounts_own_models_are_offered(openai):
    offer(
        listed("gpt-6-sol", context_window=111_000),
        listed("gpt-9-nova", display_name="GPT-9 Nova", context_window=99_000),
        listed("gpt-6-luna", visibility="hide"),
    )
    provider = ChatGPTModelProvider()
    models = provider.get_all_model_capabilities()
    assert set(models) == {"chatgpt/gpt-6-sol", "chatgpt/gpt-9-nova"}
    assert models["chatgpt/gpt-6-sol"].context_window == 111_000
    new = provider.get_capabilities("CHATGPT/gpt-9-nova")
    assert (new.context_window, new.max_output_tokens, new.intelligence_score) == (99_000, 32_000, 12)
    assert "GPT-9 Nova" in new.friendly_name and not new.aliases and not new.supports_temperature
    with pytest.raises(ValueError, match="does not offer 'chatgpt/gpt-6-luna'.*chatgpt/gpt-6-sol"):
        provider.get_capabilities("chatgpt/gpt-6-luna")
    assert not provider.validate_model_name("gpt-6-sol")  # the plain name belongs to API-key providers
    assert provider.generate_content("x", "chatgpt/gpt-9-nova").content == "Paris"
    assert openai.bodies()[0]["model"] == "gpt-9-nova"


def test_starting_and_listing_need_no_network(monkeypatch):
    offer()

    def forbidden(*args, **kwargs):
        raise AssertionError("network used")

    monkeypatch.setattr(httpx.Client, "send", forbidden)
    monkeypatch.setattr(httpx.AsyncClient, "send", forbidden)
    provider = ChatGPTModelProvider()
    assert provider.list_models() == ["chatgpt/gpt-6-sol", "chatgpt/gpt-6-luna"]
    assert provider.count_tokens("Hello there", MODEL) > 0
    assert provider.get_preferred_model(ToolModelCategory.BALANCED, provider.list_models()) == "chatgpt/gpt-6-sol"


def test_an_old_list_is_renewed_on_the_first_request_even_when_that_fails(openai):
    offer()
    old = store.load_chatgpt_models(CLIENT_ID)
    store.save_chatgpt_models(store.ModelList(CLIENT_ID, 1.0, old.models))
    provider = ChatGPTModelProvider()
    openai.models_status = 500
    assert provider.generate_content("x", MODEL).content == "Paris"
    assert provider.list_models() == ["chatgpt/gpt-6-sol", "chatgpt/gpt-6-luna"]
    openai.models_status, openai.models = 200, [listed("gpt-9-nova")]
    provider.generate_content("x", MODEL)
    assert provider.list_models() == ["chatgpt/gpt-9-nova"]


def test_a_sign_in_or_sign_out_elsewhere_counts_at_once():
    provider = ChatGPTModelProvider()
    assert provider.list_models() == [] and provider.get_capabilities_by_rank() == []
    with pytest.raises(ValueError, match="not signed in.*auth login chatgpt"):
        provider.get_capabilities(MODEL)
    offer()
    assert [name for name, _ in provider.get_capabilities_by_rank()] == ["chatgpt/gpt-6-sol", "chatgpt/gpt-6-luna"]
    save(scopes=tuple(NO_PLAN_SCOPE.split()))
    assert provider.list_models() == []
    with pytest.raises(ValueError, match="plan use is off"):
        provider.get_capabilities(MODEL)
    store.save_chatgpt(account().signed_out())
    assert provider.get_capabilities_by_rank() == []


@pytest.mark.skipif(os.name != "posix", reason="Unix permissions")
def test_repaired_permissions_count_at_once(caplog):
    offer()
    provider = ChatGPTModelProvider()
    store.auth_dir().chmod(0o755)
    assert provider.list_models() == [] == provider.list_models()
    assert caplog.text.count("chmod 700") == 1
    with pytest.raises(ValueError, match="chmod 700"):
        provider.get_capabilities(MODEL)
    store.auth_dir().chmod(0o700)
    assert MODEL in provider.list_models()


def test_a_list_from_another_registration_is_not_used():
    offer()
    save(client_id="oaiapp_other")
    assert ChatGPTModelProvider().list_models() == []


# ---- catalog --------------------------------------------------------------------------
# What a real account listed on 2026-12-22 (task 1.1): slug and context size.
RECORDED = {
    "gpt-6.3-astra": 272_000,
    "gpt-6.2-astra": 272_000,
    "gpt-6.2-sol": 500_000,
    "gpt-6.1-terra": 500_000,
    "gpt-6.1-sol": 500_000,
    "gpt-6-astra": 272_000,
    "gpt-6-sol": 272_000,
    "gpt-6-luna": 272_000,
    "gpt-5.6-luna": 272_000,
}


def test_the_catalog_matches_the_recorded_account_list():
    registry = ChatGPTModelRegistry()
    entries = {extras["upstream_model"]: (name, caps, extras) for name, caps, extras in registry.iter_entries()}
    assert {slug: caps.context_window for slug, (_, caps, _) in entries.items()} == RECORDED
    for slug, (name, caps, extras) in entries.items():
        assert name == f"chatgpt/{slug}" and extras["preferred_aliases"] == [slug] and caps.aliases == []
        assert caps.provider is ProviderType.CHATGPT and caps.supports_images and not caps.supports_temperature
        assert not caps.supports_batch


@pytest.mark.parametrize(
    "entry, message",
    [
        ({"model_name": "chatgpt/a"}, "upstream_model"),
        ({"model_name": "a", "upstream_model": "a"}, "must be named"),
        ({"model_name": "chatgpt/a", "upstream_model": "a", "aliases": ["a"]}, "preferred_aliases"),
    ],
)
def test_catalog_mistakes_are_reported(tmp_path, entry, message):
    path = tmp_path / "models.json"
    path.write_text(json.dumps({"models": [entry]}))
    with pytest.raises(ValueError, match=message):
        ChatGPTModelRegistry(str(path))
