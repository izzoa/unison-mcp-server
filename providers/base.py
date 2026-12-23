"""Base interfaces and common behaviour for model providers."""

import asyncio
import logging
import re
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Generator, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from tools.models import ToolModelCategory

from utils.circuit_breaker import CircuitBreaker, CircuitState, ProviderUnavailable

from .shared import (
    BatchListing,
    BatchOutcome,
    BatchRequest,
    BatchStatus,
    CancelOutcome,
    ModelCapabilities,
    ModelResponse,
    ProviderType,
    UnsupportedBatchOperation,
)
from .shared.batch_catalog import warn_once
from .shared.library_loader import ProviderLibraryError
from .shared.published_limits import apply_published_limits
from .shared.token_counting import count_text_tokens


@dataclass
class StreamChunk:
    """A single chunk yielded by ``generate_content_stream()``.

    Attributes:
        text: The incremental content from the model for this chunk.
        is_final: ``True`` when this is the last chunk in the stream.
            The final chunk may have empty ``text`` if all content was
            sent in prior chunks.
        usage: Token usage metadata (input_tokens, output_tokens,
            total_tokens).  Present only on the final chunk when the
            provider reports usage information; ``None`` otherwise.
    """

    text: str
    is_final: bool = False
    usage: dict | None = field(default=None)


try:
    import httpx

    _HttpxTimeoutException = httpx.TimeoutException
    _HttpxConnectError = httpx.ConnectError
    _HttpxHTTPStatusError = httpx.HTTPStatusError
except ImportError:
    _HttpxTimeoutException = None
    _HttpxConnectError = None
    _HttpxHTTPStatusError = None

logger = logging.getLogger(__name__)


class ModelProvider(ABC):
    """Abstract base class for all model backends in the MCP server.

    Role
        Defines the interface every provider must implement so the registry,
        restriction service, and tools have a uniform surface for listing
        models, resolving aliases, and executing requests.

    Responsibilities
        * expose static capability metadata for each supported model via
          :class:`ModelCapabilities`
        * accept user prompts, forward them to the underlying SDK, and wrap
          responses in :class:`ModelResponse`
        * report tokenizer counts for budgeting and validation logic
        * advertise provider identity (``ProviderType``) so restriction
          policies can map environment configuration onto providers
        * validate whether a model name or alias is recognised by the provider

    Shared helpers like temperature validation, alias resolution, and
    restriction-aware ``list_models`` live here so concrete subclasses only
    need to supply their catalogue and wire up SDK-specific behaviour.
    """

    # All concrete providers must define their supported models
    MODEL_CAPABILITIES: dict[str, Any] = {}

    _RETRYABLE_STATUS_CODES = {408, 500, 502, 503, 504, 529}
    _NON_RETRYABLE_STATUS_CODES = {400, 401, 403, 404, 422}

    def __init__(self, api_key: str, **kwargs):
        """Initialize the provider with API key and optional configuration."""
        self.api_key = api_key
        self.config = kwargs
        self._sorted_capabilities_cache: list[tuple[str, ModelCapabilities]] | None = None
        self._circuit_breaker = self._create_circuit_breaker()

    def _create_circuit_breaker(self) -> CircuitBreaker:
        """Create a circuit breaker with env-var-configurable thresholds."""
        import os

        def _env_int(key: str, default: int) -> int:
            raw = os.environ.get(key)
            if raw is None:
                return default
            try:
                return int(raw)
            except ValueError:
                logger.warning(
                    "Invalid value '%s' for %s, using default %d",
                    raw,
                    key,
                    default,
                )
                return default

        def _env_float(key: str, default: float) -> float:
            raw = os.environ.get(key)
            if raw is None:
                return default
            try:
                return float(raw)
            except ValueError:
                logger.warning(
                    "Invalid value '%s' for %s, using default %s",
                    raw,
                    key,
                    default,
                )
                return default

        return CircuitBreaker(
            failure_threshold=_env_int("CIRCUIT_FAILURE_THRESHOLD", 5),
            reset_timeout_seconds=_env_float("CIRCUIT_RESET_TIMEOUT_SECONDS", 60.0),
            half_open_max_calls=_env_int("CIRCUIT_HALF_OPEN_MAX_CALLS", 1),
            provider_name=self.__class__.__name__,
        )

    # ------------------------------------------------------------------
    # Provider identity & capability surface
    # ------------------------------------------------------------------
    @abstractmethod
    def get_provider_type(self) -> ProviderType:
        """Return the concrete provider identity."""

    def get_capabilities(self, model_name: str) -> ModelCapabilities:
        """Resolve capability metadata for a model name.

        This centralises the alias resolution → lookup → restriction check
        pipeline so providers only override the pieces they genuinely need to
        customise. Subclasses usually only override ``_lookup_capabilities`` to
        integrate a registry or dynamic source, or ``_finalise_capabilities`` to
        tweak the returned object.

        Args:
            model_name: Canonical model name or its alias
        """

        resolved_model_name = self._resolve_model_name(model_name)
        capabilities = self._lookup_capabilities(resolved_model_name, model_name)

        if capabilities is None:
            self._raise_unsupported_model(model_name)

        self._ensure_model_allowed(capabilities, resolved_model_name, model_name)
        finalised = self._finalise_capabilities(capabilities, resolved_model_name, model_name)
        # The one choke point every tool, provider and path reads a model's limits through: the output cap and the
        # temperature rules are checked against what LiteLLM publishes, min only (providers/shared/published_limits.py;
        # the OpenRouter batch listing bounds a batch request only, never a capability read here: D17). Same object
        # back when nothing changes.
        return apply_published_limits(self.get_provider_type(), resolved_model_name, finalised)

    def _bound_output_tokens(
        self, capabilities: ModelCapabilities | None, requested: int | None, model_name: str
    ) -> int | None:
        """A caller's ``max_output_tokens`` reduced to the model's effective output cap (D12, D16).

        The cap is ``capabilities.max_output_tokens``, already the smallest of the curated and the published figures
        (see :func:`providers.shared.published_limits.apply_published_limits`), so a request is never sent above a
        published limit. A request at or below it, no request, and a model whose cap is unknown go through
        unchanged, and so does a request to a generic (uncurated) capability whose default cap is a stand-in unless a
        figure was published for it. One WARNING per model and cap per process names a reduction.
        """

        if not requested or capabilities is None or capabilities.max_output_tokens <= 0:
            return requested
        cap = capabilities.max_output_tokens
        if getattr(capabilities, "_is_generic", False):
            # A generic (uncurated) capability carries a made-up default cap, which is not a limit and must never
            # shrink a request. Only a figure somebody PUBLISHED for the model bounds it.
            cap = getattr(capabilities, "_published_output_cap", 0)
            if not isinstance(cap, int) or cap <= 0:
                return requested
        if requested <= cap:
            return requested
        warn_once(
            ("output-request-clamp", self.get_provider_type().value, model_name, cap),
            "%s model %s: max_output_tokens %d is above the model's output limit (%d) and is reduced to it",
            self.get_provider_type().value,
            model_name,
            requested,
            cap,
        )
        return cap

    # True when async_generate_content does its own waiting instead of using a thread, so cancelling it stops the request
    NATIVE_ASYNC = False

    def availability_problem(self) -> str | None:
        """Why this provider cannot be used right now and what to run, or ``None``. Local checks only."""

        return None

    def get_all_model_capabilities(self) -> dict[str, ModelCapabilities]:
        """Return statically declared capabilities when available."""

        model_map = getattr(self, "MODEL_CAPABILITIES", None)
        if isinstance(model_map, dict) and model_map:
            return {k: v for k, v in model_map.items() if isinstance(v, ModelCapabilities)}
        return {}

    def get_capabilities_by_rank(self) -> list[tuple[str, ModelCapabilities]]:
        """Return model capabilities sorted by effective capability rank."""

        if self._sorted_capabilities_cache is not None:
            return list(self._sorted_capabilities_cache)

        model_configs = self.get_all_model_capabilities()
        if not model_configs:
            self._sorted_capabilities_cache = []
            return []

        items = list(model_configs.items())
        items.sort(key=lambda item: (-item[1].get_effective_capability_rank(), item[0]))
        self._sorted_capabilities_cache = items
        return list(items)

    def _invalidate_capability_cache(self) -> None:
        """Clear cached sorted capability data (call after dynamic updates)."""

        self._sorted_capabilities_cache = None

    def list_models(
        self,
        *,
        respect_restrictions: bool = True,
        include_aliases: bool = True,
        lowercase: bool = False,
        unique: bool = False,
    ) -> list[str]:
        """Return formatted model names supported by this provider."""

        model_configs = self.get_all_model_capabilities()
        if not model_configs:
            return []

        restriction_service = None
        if respect_restrictions:
            from utils.model_restrictions import get_restriction_service

            restriction_service = get_restriction_service()

        if restriction_service:
            allowed_configs = {}
            for model_name, config in model_configs.items():
                if restriction_service.is_allowed(self.get_provider_type(), model_name):
                    allowed_configs[model_name] = config
            model_configs = allowed_configs

        if not model_configs:
            return []

        return ModelCapabilities.collect_model_names(
            model_configs,
            include_aliases=include_aliases,
            lowercase=lowercase,
            unique=unique,
        )

    # ------------------------------------------------------------------
    # Capability-based model selection
    # ------------------------------------------------------------------

    # Words in a model name that indicate a fast-tier model. Whole words only: "gemini" contains "mini".
    _FAST_TIER_WORDS = frozenset({"flash", "mini", "lite", "fast", "nano", "luna", "terra"})

    def select_preferred_model(
        self,
        category: "ToolModelCategory",
        allowed_models: list[str],
    ) -> str | None:
        """Select the best model from *allowed_models* for a tool category.

        Uses ``intelligence_score`` and capability flags from
        :class:`ModelCapabilities` instead of hardcoded preference lists.

        Subclasses can override ``get_preferred_model`` if truly custom
        logic is needed, but the default implementation delegates here.
        """
        from tools.models import ToolModelCategory

        if not allowed_models:
            return None

        if len(allowed_models) == 1:
            return allowed_models[0]

        caps_map = self.get_all_model_capabilities()

        # A model nobody has reviewed (it may even be retired) is chosen only when no reviewed one is allowed.
        reviewed = [m for m in allowed_models if (cap := caps_map.get(m)) and not cap.auto_discovered]
        allowed_models = reviewed or allowed_models

        def _score(model: str) -> int:
            cap = caps_map.get(model)
            return cap.intelligence_score if cap else 0

        def _has_thinking(model: str) -> bool:
            cap = caps_map.get(model)
            return bool(cap and cap.supports_extended_thinking)

        def _is_fast_tier(model: str) -> bool:
            return not self._FAST_TIER_WORDS.isdisjoint(re.split(r"[^a-z0-9]+", model.lower()))

        if category == ToolModelCategory.EXTENDED_REASONING:
            thinking = [m for m in allowed_models if _has_thinking(m)]
            pool = thinking if thinking else allowed_models
            return max(pool, key=lambda m: (_score(m), m))

        if category == ToolModelCategory.FAST_RESPONSE:
            fast = [m for m in allowed_models if _is_fast_tier(m)]
            if fast:
                return max(fast, key=lambda m: (_score(m), m))
            # No fast-tier → pick the lowest-scored (cheapest) model
            return min(allowed_models, key=lambda m: (_score(m), m))

        # BALANCED or default — highest intelligence_score
        return max(allowed_models, key=lambda m: (_score(m), m))

    # ------------------------------------------------------------------
    # Request execution
    # ------------------------------------------------------------------
    @abstractmethod
    def generate_content(
        self,
        prompt: str,
        model_name: str,
        system_prompt: str | None = None,
        temperature: float = 0.3,
        max_output_tokens: int | None = None,
        **kwargs,
    ) -> ModelResponse:
        """Generate content using the model.

        This is the core method that all providers must implement to generate responses
        from their models. Providers should handle model-specific capabilities and
        constraints appropriately.

        Args:
            prompt: The main user prompt/query to send to the model
            model_name: Canonical model name or its alias that the provider supports
            system_prompt: Optional system instructions to prepend to the prompt for
                          establishing context, behavior, or role
            temperature: Sampling randomness (0.0 = most deterministic; the tools accept up to 2.0 and each model's
                        own rule then applies), default 0.3. Some models may not support temperature control
            max_output_tokens: Optional maximum number of tokens to generate in the response.
                              If not specified, uses the model's default limit
            **kwargs: Additional provider-specific parameters that vary by implementation
                     (e.g., thinking_mode for Gemini and Anthropic, top_p for OpenAI, images for vision models)

        Returns:
            ModelResponse: Standardized response object containing:
                - content: The generated text response
                - usage: Token usage statistics (input/output/total)
                - model_name: The model that was actually used
                - friendly_name: Human-readable provider/model identifier
                - provider: The ProviderType enum value
                - metadata: Provider-specific metadata (finish_reason, safety info, etc.)

        Raises:
            ValueError: If the model is not supported, parameters are invalid,
                       or the model is restricted by policy
            RuntimeError: If the API call fails after retries
        """

    # ------------------------------------------------------------------
    # Batch execution (asynchronous, single-model)
    # ------------------------------------------------------------------
    # Additive to the single-phase generate_content* surfaces. Providers that can
    # batch override all four; the defaults fail loudly rather than silently
    # running the work synchronously at standard prices.
    def submit_batch(self, model_name: str, requests: list[BatchRequest], resolution: Any = None) -> str:
        """Submit ``requests`` as one batch for a single model.

        Returns exactly one provider-issued batch identifier without waiting for any
        result. Splitting work across models or batches is the caller's concern.

        ``resolution`` is the value :meth:`resolve_batch_model` returned for ``model_name`` at admission. A
        provider that produces one MUST submit under it (no second resolution) so the slug and limits applied to
        the call cannot differ from the ones sent. Callers pass it only when the provider produced one.
        """

        raise UnsupportedBatchOperation(self._batch_provider_name(), "submit_batch")

    def poll_batch(self, batch_id: str) -> BatchStatus:
        """Report the processing state of a previously submitted batch."""

        raise UnsupportedBatchOperation(self._batch_provider_name(), "poll_batch")

    def fetch_batch(self, batch_id: str, expected_custom_ids: Sequence[str] | None = None) -> list[BatchOutcome]:
        """Return one outcome per submitted request once the batch is terminal.

        ``expected_custom_ids`` are the ids that were submitted. When given, every one of
        them gets exactly one outcome: a request the provider returned no result for is
        reported as a failed outcome rather than silently absent. Callers that persist the
        submitted ids (the durable store) should always pass them.
        """

        raise UnsupportedBatchOperation(self._batch_provider_name(), "fetch_batch")

    def cancel_batch(self, batch_id: str) -> CancelOutcome:
        """Request cancellation, reporting honestly whether the batch continues."""

        raise UnsupportedBatchOperation(self._batch_provider_name(), "cancel_batch")

    def list_batches(self, limit: int = 100) -> BatchListing:
        """List the caller's recent batches (metadata only, newest first).

        Optional: used solely by reconciliation to look for a batch whose submission
        outcome was never recorded. A provider without it makes such intent
        ``indeterminate`` rather than guessed at.
        """

        raise UnsupportedBatchOperation(self._batch_provider_name(), "list_batches")

    def can_batch_model(self, model_name: str) -> bool:
        """True when ``submit_batch`` would accept ``model_name`` rather than refuse it locally.

        Provider selection under batch execution asks this instead of reading the capability flag,
        so admission and the adapter cannot disagree about a model: a request admitted here must not
        be refused at submit time (which, partway through a multi-model call, would strand the
        batches already accepted). The default trusts the model's ``supports_batch`` capability; a
        provider whose adapter applies further rules (OpenRouter's variant-identifier rule) overrides.
        """

        try:
            capabilities = self.get_capabilities(model_name)
        except Exception:
            return False
        return bool(getattr(capabilities, "supports_batch", False))

    def resolve_batch_model(self, model_name: str) -> Any:
        """What ``model_name`` resolves to under batch: the slug, the limits that apply to it, and a note.

        Called once, at admission, inside :meth:`batch_resolution_scope`; the value is handed to the call's
        planning (token budgets, temperature validation) and to :meth:`submit_batch`, and persisted with the child
        record. The default has no such value (``None``): the model's own capabilities apply as they always did.
        May raise what :meth:`can_batch_model` would have refused.
        """

        return None

    def batch_submission_model(self, model_name: str) -> str:
        """Model identifier ``submit_batch`` would actually send for ``model_name``.

        Recorded with submission intent so reconciliation can match a listed batch.
        Providers that rewrite the identifier (alias resolution, suffix mapping) override.
        """

        return model_name

    def batch_resolution_scope(self) -> AbstractContextManager[None]:
        """Context in which every model of one submission resolves against the same data.

        The coordinator enters it around a whole submission (intent recording and every ``submit_batch``).
        Providers whose batch model resolution depends on data that can change between calls (OpenRouter's
        catalog of batch listings) pin that data for the duration; the default pins nothing.
        """

        return nullcontext()

    def explain_batch_refusal(self, model_name: str) -> str | None:
        """Why this provider deliberately refuses ``model_name`` under batch, for the caller; else ``None``.

        Used to say something more useful than "no provider can batch it" when the refusal has a specific
        reason (a variant identifier, a model family with no batch listing). ``None`` means no specific
        reason to add.
        """

        return None

    def _batch_provider_name(self) -> str:
        try:
            return self.get_provider_type().value
        except Exception:
            return type(self).__name__

    def generate_content_stream(
        self,
        prompt: str,
        model_name: str,
        system_prompt: str | None = None,
        temperature: float = 0.3,
        max_output_tokens: int | None = None,
        **kwargs,
    ) -> Generator[StreamChunk, None, None]:
        """Yield response chunks incrementally as the model generates output.

        This method has the same parameter signature as
        :meth:`generate_content`.  It returns a generator that yields one or
        more :class:`StreamChunk` objects.  The **last** chunk always has
        ``is_final=True``.

        The default implementation calls :meth:`generate_content`
        synchronously and yields the full response as a single
        ``StreamChunk``.  Concrete providers **MAY** override this method
        with a native streaming implementation that uses the provider
        SDK's streaming API for reduced time-to-first-token.

        Streaming contract:
            * Every chunk has a ``text`` field with incremental content.
            * Intermediate chunks have ``is_final=False`` and
              ``usage=None``.
            * The last chunk has ``is_final=True`` and ``usage`` set to
              token usage metadata when available from the provider.
            * Concatenating all chunk ``text`` values produces the same
              string as the ``content`` field of the :class:`ModelResponse`
              that :meth:`generate_content` would return for the same
              input.
            * If the provider errors mid-stream, the generator raises the
              exception; any chunks already yielded remain valid.

        Args:
            prompt: The main user prompt/query to send to the model.
            model_name: Canonical model name or alias.
            system_prompt: Optional system instructions.
            temperature: Sampling temperature (tools accept 0.0-2.0; each model's own rule then applies), default 0.3.
            max_output_tokens: Optional cap on generated tokens.
            **kwargs: Additional provider-specific parameters.

        Yields:
            StreamChunk: Incremental response chunks.
        """
        response = self.generate_content(
            prompt,
            model_name,
            system_prompt=system_prompt,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            **kwargs,
        )
        yield StreamChunk(
            text=response.content,
            is_final=True,
            usage=response.usage,
        )

    async def async_generate_content(
        self,
        prompt: str,
        model_name: str,
        system_prompt: str | None = None,
        temperature: float = 0.3,
        max_output_tokens: int | None = None,
        **kwargs,
    ) -> ModelResponse:
        """Async wrapper for content generation.

        Default implementation delegates to the synchronous ``generate_content()``
        via ``asyncio.to_thread()`` so the event loop is not blocked.  Concrete
        providers MAY override this with a native async implementation when their
        SDK provides an async client.

        Thread-safety note: providers used with the async path (e.g. concurrent
        consensus) MUST have thread-safe SDK clients because multiple calls may
        execute concurrently in the default thread-pool executor.
        """
        return await asyncio.to_thread(
            self.generate_content,
            prompt,
            model_name,
            system_prompt=system_prompt,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            **kwargs,
        )

    def count_tokens(self, text: str, model_name: str) -> int:
        """Estimate the tokens of ``text`` locally.

        Uses ``tiktoken`` with tokenizer files that are already on this computer. Without them, the estimate comes
        from the length of the text (code ~3 chars/token, prose ~4 chars/token).
        """
        if not text:
            return 0

        resolved_model = self._resolve_model_name(model_name)
        count = count_text_tokens(text, resolved_model)
        if count is not None:
            return count
        return self._heuristic_count_tokens(text, resolved_model)

    def _heuristic_count_tokens(self, text: str, resolved_model: str) -> int:
        """Content-aware character heuristic for token estimation.

        Detects code density via simple indicator scan and adjusts the ratio:
        - Code-heavy text: ~3 chars/token
        - Prose: ~4 chars/token
        """
        # Simple code indicator scan on a sample
        sample = text[:2000]
        code_indicators = sum(1 for ch in sample if ch in "{}();[]")
        indentation_lines = sum(1 for line in sample.split("\n") if line.startswith("    ") or line.startswith("\t"))
        total_lines = max(1, sample.count("\n") + 1)

        code_density = (code_indicators / max(1, len(sample))) + (indentation_lines / total_lines)

        if code_density > 0.05:
            estimated = max(1, len(text) // 3)
        else:
            estimated = max(1, len(text) // 4)

        logger.debug(
            "Estimating %s tokens for model %s via character heuristic (code_density=%.3f)",
            estimated,
            resolved_model,
            code_density,
        )
        return estimated

    def close(self) -> None:
        """Clean up any resources held by the provider."""

        return

    # ------------------------------------------------------------------
    # Circuit breaker health
    # ------------------------------------------------------------------
    def get_health_status(self) -> dict:
        """Return diagnostic health info including circuit breaker state."""
        status = self._circuit_breaker.health_status()
        status["provider_type"] = self.get_provider_type().value
        status["healthy"] = self._circuit_breaker.state is CircuitState.CLOSED
        return status

    # ------------------------------------------------------------------
    # Retry helpers
    # ------------------------------------------------------------------
    def _extract_status_code(self, error: Exception) -> int | None:
        """Extract an HTTP status code from an exception, if available."""
        for attr in ("status_code", "code"):
            val = getattr(error, attr, None)
            if isinstance(val, int):
                return val
        resp = getattr(error, "response", None)
        if resp is not None:
            val = getattr(resp, "status_code", None)
            if isinstance(val, int):
                return val
        return None

    def _is_provider_unhealthy_error(self, error: Exception) -> bool:
        """Whether *error* indicates the PROVIDER is unhealthy (vs a caller-fault
        request error), used to decide if a non-retryable failure should trip the
        circuit breaker.

        Conservative by design: only a positively-identified 4xx caller fault
        (a structured status code in [400, 500) other than 408/429) is treated as
        breaker-neutral. Timeouts, connection errors, 5xx, and anything without a
        clear status code default to "provider unhealthy" so real outages still
        open the breaker. Subclasses with richer error typing may override.
        """
        # A client library that cannot be loaded says nothing about the provider.
        if isinstance(error, ProviderLibraryError):
            return False
        # Timeouts / connection problems are unambiguously provider-side.
        if _HttpxTimeoutException is not None and isinstance(error, _HttpxTimeoutException):
            return True
        if _HttpxConnectError is not None and isinstance(error, _HttpxConnectError):
            return True
        code = self._extract_status_code(error)
        if code is not None and 400 <= code < 500 and code not in (408, 429):
            return False
        return True

    def _is_error_retryable(self, error: Exception) -> bool:
        """Three-tier error classification: class hierarchy -> status code -> string fallback."""

        error_str = str(error).lower()

        # Pre-check: 429/rate-limit is never retried by this layer
        if "429" in error_str or "rate limit" in error_str:
            return False

        # Tier 1: Exception class hierarchy (most reliable)
        if _HttpxTimeoutException is not None and isinstance(error, _HttpxTimeoutException):
            return True
        if _HttpxConnectError is not None and isinstance(error, _HttpxConnectError):
            return True
        if _HttpxHTTPStatusError is not None and isinstance(error, _HttpxHTTPStatusError):
            code = self._extract_status_code(error)
            if code is not None:
                if code in self._RETRYABLE_STATUS_CODES:
                    return True
                if code in self._NON_RETRYABLE_STATUS_CODES:
                    return False

        # Tier 2: Numeric status code from error attributes
        code = self._extract_status_code(error)
        if code is not None:
            if code in self._RETRYABLE_STATUS_CODES:
                return True
            if code in self._NON_RETRYABLE_STATUS_CODES:
                return False

        # Tier 3: String pattern fallback (least reliable, kept for compatibility)
        retryable_indicators = [
            "timeout",
            "connection",
            "temporary",
            "unavailable",
            "retry",
            "reset",
            "refused",
            "broken pipe",
            "tls",
            "handshake",
            "network",
            "500",
            "502",
            "503",
            "504",
        ]
        return any(indicator in error_str for indicator in retryable_indicators)

    def _run_with_retries(
        self,
        operation: Callable[[], Any],
        *,
        max_attempts: int,
        delays: list[float] | None = None,
        log_prefix: str = "",
    ):
        """Execute ``operation`` with circuit breaker and retry semantics.

        The circuit breaker is checked before entering the retry loop.
        On success (even after retries), the breaker records success.
        When all retries are exhausted, the breaker records a failure.

        Args:
            operation: Callable returning the provider result.
            max_attempts: Maximum number of attempts (>=1).
            delays: Optional list of sleep durations between attempts.
            log_prefix: Optional identifier for log clarity.

        Returns:
            Whatever ``operation`` returns.

        Raises:
            ProviderUnavailable: If the circuit breaker is open.
            The last exception when all retries fail or the error is not retryable.
        """

        # Circuit breaker check — fail fast if the provider is known-down
        if not self._circuit_breaker.allow_request():
            raise ProviderUnavailable(
                provider_name=self._circuit_breaker._provider_name,
                circuit_state=self._circuit_breaker.state.value,
            )

        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")

        attempts = max_attempts
        delays = delays or []
        last_exc: Exception | None = None

        for attempt_index in range(attempts):
            try:
                result = operation()
                self._circuit_breaker.record_success()
                return result
            except ProviderLibraryError:
                # A fault of this installation: trying again would not help, and the provider itself may be healthy.
                self._circuit_breaker.record_neutral()
                raise
            except Exception as exc:  # noqa: BLE001 - bubble exact provider errors
                last_exc = exc
                attempt_number = attempt_index + 1

                # Decide whether to retry based on subclass hook
                retryable = self._is_error_retryable(exc)
                if not retryable:
                    # A non-retryable error may be a caller-fault request error
                    # (400/404/422, bad image, context-length) rather than a
                    # provider-health problem. Only trip the breaker for the
                    # latter, so a run of bad requests cannot lock out a healthy
                    # provider.
                    if self._is_provider_unhealthy_error(exc):
                        self._circuit_breaker.record_failure()
                    else:
                        self._circuit_breaker.record_neutral()
                    raise
                if attempt_number >= attempts:
                    # Retryable error that exhausted all attempts => the provider
                    # really is failing; count it.
                    self._circuit_breaker.record_failure()
                    raise

                delay_idx = min(attempt_index, len(delays) - 1) if delays else -1
                delay = delays[delay_idx] if delay_idx >= 0 else 0.0

                if delay > 0:
                    logger.warning(
                        "%s retryable error (attempt %s/%s): %s. Retrying in %ss...",
                        log_prefix or self.__class__.__name__,
                        attempt_number,
                        attempts,
                        exc,
                        delay,
                    )
                    time.sleep(delay)
                else:
                    logger.warning(
                        "%s retryable error (attempt %s/%s): %s. Retrying...",
                        log_prefix or self.__class__.__name__,
                        attempt_number,
                        attempts,
                        exc,
                    )

        # Should never reach here because loop either returns or raises
        self._circuit_breaker.record_failure()
        raise last_exc if last_exc else RuntimeError("Retry loop exited without result")

    async def _run_with_retries_async(
        self,
        operation: Callable[[], Any],
        *,
        max_attempts: int,
        delays: list[float] | None = None,
        log_prefix: str = "",
    ):
        """Async counterpart of ``_run_with_retries()``.

        Accepts an **async** callable and uses ``asyncio.sleep()`` for
        inter-attempt delays so the event loop is not blocked.  Intended for
        providers that override ``async_generate_content()`` with a native
        async implementation — the default thread-wrapped path uses the sync
        ``_run_with_retries()`` inside the thread where blocking is fine.

        Thread-safety note: this helper shares the same circuit-breaker
        instance as the sync variant.  Providers must ensure their async
        client is safe for concurrent access.
        """
        if not self._circuit_breaker.allow_request():
            raise ProviderUnavailable(
                provider_name=self._circuit_breaker._provider_name,
                circuit_state=self._circuit_breaker.state.value,
            )

        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")

        delays = delays or []
        last_exc: Exception | None = None

        for attempt_index in range(max_attempts):
            try:
                result = await operation()
                self._circuit_breaker.record_success()
                return result
            except asyncio.CancelledError:
                self._circuit_breaker.record_neutral()
                raise
            except ProviderLibraryError:
                # A fault of this installation: trying again would not help, and the provider itself may be healthy.
                self._circuit_breaker.record_neutral()
                raise
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                attempt_number = attempt_index + 1

                retryable = self._is_error_retryable(exc)
                if not retryable:
                    if self._is_provider_unhealthy_error(exc):
                        self._circuit_breaker.record_failure()
                    else:
                        self._circuit_breaker.record_neutral()
                    raise
                if attempt_number >= max_attempts:
                    self._circuit_breaker.record_failure()
                    raise

                delay_idx = min(attempt_index, len(delays) - 1) if delays else -1
                delay = delays[delay_idx] if delay_idx >= 0 else 0.0

                if delay > 0:
                    logger.warning(
                        "%s retryable error (attempt %s/%s): %s. Retrying in %ss...",
                        log_prefix or self.__class__.__name__,
                        attempt_number,
                        max_attempts,
                        exc,
                        delay,
                    )
                    try:
                        await asyncio.sleep(delay)
                    except asyncio.CancelledError:
                        self._circuit_breaker.record_neutral()
                        raise
                else:
                    logger.warning(
                        "%s retryable error (attempt %s/%s): %s. Retrying...",
                        log_prefix or self.__class__.__name__,
                        attempt_number,
                        max_attempts,
                        exc,
                    )

        self._circuit_breaker.record_failure()
        raise last_exc if last_exc else RuntimeError("Retry loop exited without result")

    # ------------------------------------------------------------------
    # Validation hooks
    # ------------------------------------------------------------------
    def validate_model_name(self, model_name: str) -> bool:
        """
        Return ``True`` when the model resolves to an allowed capability.

        Args:
            model_name: Canonical model name or its alias
        """

        try:
            self.get_capabilities(model_name)
        except ValueError:
            return False
        return True

    def validate_parameters(self, model_name: str, temperature: float, **kwargs) -> None:
        """
        Validate model parameters against capabilities.

        Args:
            model_name: Canonical model name or its alias
        """

        capabilities = self.get_capabilities(model_name)

        if not capabilities.temperature_constraint.validate(temperature):
            constraint_desc = capabilities.temperature_constraint.get_description()
            raise ValueError(f"Temperature {temperature} is invalid for model {model_name}. {constraint_desc}")

    # ------------------------------------------------------------------
    # Preference / registry hooks
    # ------------------------------------------------------------------
    def get_preferred_model(self, category: "ToolModelCategory", allowed_models: list[str]) -> str | None:
        """Get the preferred model from this provider for a given category."""

        return None

    def get_model_registry(self) -> dict[str, Any] | None:
        """Return the model registry backing this provider, if any."""

        return None

    # ------------------------------------------------------------------
    # Capability lookup pipeline
    # ------------------------------------------------------------------
    def _lookup_capabilities(
        self,
        canonical_name: str,
        requested_name: str | None = None,
    ) -> ModelCapabilities | None:
        """Return ``ModelCapabilities`` for the canonical model name."""

        return self.get_all_model_capabilities().get(canonical_name)

    def _ensure_model_allowed(
        self,
        capabilities: ModelCapabilities,
        canonical_name: str,
        requested_name: str,
    ) -> None:
        """Raise ``ValueError`` if the model violates restriction policy."""

        try:
            from utils.model_restrictions import get_restriction_service
        except Exception:  # pragma: no cover - only triggered if service import breaks
            return

        restriction_service = get_restriction_service()
        if not restriction_service:
            return

        if restriction_service.is_allowed(self.get_provider_type(), canonical_name, requested_name):
            return

        raise ValueError(
            f"{self.get_provider_type().value} model '{canonical_name}' is not allowed by restriction policy."
        )

    def _finalise_capabilities(
        self,
        capabilities: ModelCapabilities,
        canonical_name: str,
        requested_name: str,
    ) -> ModelCapabilities:
        """Allow subclasses to adjust capability metadata before returning."""

        return capabilities

    def explain_retired(self, model_name: str) -> str | None:
        """Why a retired model name is refused and what replaces it; ``None`` for every other name."""

        return None

    def _raise_unsupported_model(self, model_name: str) -> None:
        """Raise the canonical unsupported-model error."""

        raise ValueError(f"Unsupported model '{model_name}' for provider {self.get_provider_type().value}.")

    def _resolve_model_name(self, model_name: str) -> str:
        """Resolve model shorthand to full name.

        This implementation uses the hook methods to support different
        model configuration sources.

        Args:
            model_name: Canonical model name or its alias

        Returns:
            Resolved model name
        """
        # Get model configurations from the hook method
        model_configs = self.get_all_model_capabilities()

        # First check if it's already a base model name (case-sensitive exact match)
        if model_name in model_configs:
            return model_name

        # Check case-insensitively for both base models and aliases
        model_name_lower = model_name.lower()

        # Check base model names case-insensitively
        for base_model in model_configs:
            if base_model.lower() == model_name_lower:
                return base_model

        # Check aliases from the model configurations
        alias_map = ModelCapabilities.collect_aliases(model_configs)
        for base_model, aliases in alias_map.items():
            if any(alias.lower() == model_name_lower for alias in aliases):
                return base_model

        # If not found, return as-is
        return model_name
