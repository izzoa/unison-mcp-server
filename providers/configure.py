"""
Provider configuration for the Unison MCP Server.

Validates API keys and registers providers using a single-pass data-driven
approach. Handles special cases (Azure, Custom, OpenRouter) and provider
cleanup, restriction validation, and auto-mode checks.
"""

import atexit
import logging
from dataclasses import dataclass
from typing import Any

from utils.env import get_custom_api_url, get_env, get_env_bool

logger = logging.getLogger(__name__)


@dataclass
class ProviderSpec:
    """Declarative specification for a standard provider."""

    env_key: str
    display_name: str
    provider_type: Any  # ProviderType enum value
    provider_class: Any  # Provider class or factory
    library: str = "openai"  # the client library, loaded on the first request
    is_native: bool = True


def _warn_if_library_missing(display_name: str, library: str) -> None:
    """Say at start that requests will fail. The provider stays registered.

    Without it, its model names would go to another provider, such as OpenRouter, and to another account's bill.
    """
    from providers.shared.library_loader import ProviderLibraryError, library_installed

    if not library_installed(library):
        logger.warning("%s", ProviderLibraryError(library, display_name, "it is not installed"))


def configure_providers(registry=None):
    """
    Configure and validate AI providers based on available API keys.

    Uses a single-pass data-driven approach for standard providers,
    with special handling for Azure, Custom, and OpenRouter.

    Args:
        registry: A :class:`ModelProviderRegistry` instance to configure.
                  If *None*, the module-level default registry is used.

    Raises:
        ValueError: If no valid API keys are found or conflicting configurations detected
    """
    from providers.registry import get_default_registry

    if registry is None:
        registry = get_default_registry()
    from providers.anthropic import AnthropicModelProvider
    from providers.azure_openai import AzureOpenAIProvider
    from providers.chatgpt import ChatGPTModelProvider
    from providers.claude_cli import ClaudeCLIModelProvider
    from providers.custom import CustomProvider
    from providers.dial import DIALModelProvider
    from providers.gemini import GeminiModelProvider
    from providers.openai import OpenAIModelProvider
    from providers.openrouter import OpenRouterProvider
    from providers.shared import ProviderType
    from providers.shared.plan_names import prefer_subscriptions
    from providers.xai import XAIModelProvider
    from utils.model_restrictions import get_restriction_service
    from utils.subscription_auth import claude, session

    if get_env_bool("UNISON_LIVE_MODEL_LIST"):
        from providers.litellm_adapter import use_live_list

        if use_live_list():
            # These registries were built when their modules were imported. All others are built later.
            for provider_class in (OpenAIModelProvider, GeminiModelProvider, XAIModelProvider):
                provider_class.reload_registry()

    # Log environment variable status for debugging
    logger.debug("Checking environment variables for API keys...")
    api_keys_to_check = [
        "OPENAI_API_KEY",
        "OPENROUTER_API_KEY",
        "GEMINI_API_KEY",
        "ANTHROPIC_API_KEY",
        "XAI_API_KEY",
        "CUSTOM_API_URL",
    ]
    for key in api_keys_to_check:
        value = get_env(key)
        logger.debug(f"  {key}: {'[PRESENT]' if value else '[MISSING]'}")

    # Standard providers: single-pass validation + registration
    STANDARD_PROVIDERS = [
        ProviderSpec("GEMINI_API_KEY", "Gemini", ProviderType.GOOGLE, GeminiModelProvider, "google.genai"),
        ProviderSpec("OPENAI_API_KEY", "OpenAI", ProviderType.OPENAI, OpenAIModelProvider),
        ProviderSpec("XAI_API_KEY", "X.AI (GROK)", ProviderType.XAI, XAIModelProvider),
        ProviderSpec("ANTHROPIC_API_KEY", "Anthropic", ProviderType.ANTHROPIC, AnthropicModelProvider, "anthropic"),
        ProviderSpec("DIAL_API_KEY", "DIAL", ProviderType.DIAL, DIALModelProvider),
    ]

    valid_providers = []
    registered_providers = []
    has_native_apis = False
    has_openrouter = False
    has_custom = False

    # Single-pass: validate key and register in one step
    for spec in STANDARD_PROVIDERS:
        key = get_env(spec.env_key)
        placeholder = f"your_{spec.env_key.lower()}_here"
        if key and key != placeholder:
            valid_providers.append(spec.display_name)
            has_native_apis = True
            registry.register_provider(spec.provider_type, spec.provider_class)
            registered_providers.append(spec.provider_type.value)
            logger.info(f"{spec.display_name} API key found")
            logger.debug(f"Registered provider: {spec.provider_type.value}")
            _warn_if_library_missing(spec.display_name, spec.library)
        else:
            if not key:
                logger.debug(f"{spec.display_name} API key not found in environment")
            else:
                logger.debug(f"{spec.display_name} API key is placeholder value")

    # Special case: Azure OpenAI (requires model registry check)
    azure_key = get_env("AZURE_OPENAI_API_KEY")
    azure_endpoint = get_env("AZURE_OPENAI_ENDPOINT")
    if azure_key and azure_key != "your_azure_openai_key_here" and azure_endpoint:
        try:
            from providers.registries.azure import AzureModelRegistry

            azure_registry = AzureModelRegistry()
            if azure_registry.list_models():
                valid_providers.append("Azure OpenAI")
                has_native_apis = True
                registry.register_provider(ProviderType.AZURE, AzureOpenAIProvider)
                registered_providers.append(ProviderType.AZURE.value)
                logger.info("Azure OpenAI configuration detected")
                logger.debug(f"Registered provider: {ProviderType.AZURE.value}")
                _warn_if_library_missing("Azure OpenAI", "openai")
            else:
                logger.warning(
                    "Azure OpenAI models configuration is empty. Populate conf/azure_models.json or set AZURE_MODELS_CONFIG_PATH."
                )
        except Exception as exc:
            logger.warning(f"Failed to load Azure OpenAI models: {exc}")

    # Special case: Custom provider (Ollama, vLLM, etc.)
    # get_custom_api_url treats the .env template placeholder as unset — the
    # same rule listmodels applies, so registration and introspection agree.
    custom_url = get_custom_api_url()
    if custom_url:
        # IMPORTANT: Always read CUSTOM_API_KEY even if empty
        # - Some providers (vLLM, LM Studio, enterprise APIs) require authentication
        # - Others (Ollama) work without authentication (empty key)
        # - DO NOT remove this variable - it's needed for provider factory function
        custom_key = get_env("CUSTOM_API_KEY", "") or ""  # Default to empty (Ollama doesn't need auth)
        if custom_key == "your_custom_api_key_here":
            custom_key = ""  # Placeholder means keyless, not a bearer token
        custom_model = get_env("CUSTOM_MODEL_NAME", "llama3.2") or "llama3.2"
        if custom_model == "your_custom_model_name_here":
            custom_model = "llama3.2"
        valid_providers.append(f"Custom API ({custom_url})")
        has_custom = True
        logger.info(f"Custom API endpoint found: {custom_url} with model {custom_model}")
        if custom_key:
            logger.debug("Custom API key provided for authentication")
        else:
            logger.debug("No custom API key provided (using unauthenticated access)")

        # Factory function that creates CustomProvider with proper parameters
        def custom_provider_factory(api_key=None):
            base_url = get_custom_api_url() or ""
            return CustomProvider(api_key=api_key or "", base_url=base_url)

        registry.register_provider(ProviderType.CUSTOM, custom_provider_factory)
        registered_providers.append(ProviderType.CUSTOM.value)
        logger.debug(f"Registered provider: {ProviderType.CUSTOM.value}")
        _warn_if_library_missing("Custom API", "openai")

    # Special case: OpenRouter last (catch-all for everything else)
    openrouter_key = get_env("OPENROUTER_API_KEY")
    logger.debug(f"OpenRouter key check: key={'[PRESENT]' if openrouter_key else '[MISSING]'}")
    if openrouter_key and openrouter_key != "your_openrouter_api_key_here":
        valid_providers.append("OpenRouter")
        has_openrouter = True
        registry.register_provider(ProviderType.OPENROUTER, OpenRouterProvider)
        registered_providers.append(ProviderType.OPENROUTER.value)
        logger.info("OpenRouter API key found - Multiple models available via OpenRouter")
        logger.debug(f"Registered provider: {ProviderType.OPENROUTER.value}")
        _warn_if_library_missing("OpenRouter", "openai")
    else:
        if not openrouter_key:
            logger.debug("OpenRouter API key not found in environment")
        else:
            logger.debug("OpenRouter API key is placeholder value")

    # Special case: ChatGPT plan. Always registered, because the user can sign in or out while the server runs.
    # It counts as configured only when the saved sign-in is usable. Local files only, no network.
    registry.register_provider(ProviderType.CHATGPT, ChatGPTModelProvider)
    chatgpt_problem = session.plan_problem()
    if chatgpt_problem is None:
        valid_providers.append("ChatGPT plan")
        registered_providers.append(ProviderType.CHATGPT.value)
        logger.info("ChatGPT sign-in found - chatgpt/ models use your ChatGPT account")
        if get_env("OPENAI_ALLOWED_MODELS") and not get_env("CHATGPT_ALLOWED_MODELS"):
            logger.warning(
                "OPENAI_ALLOWED_MODELS does not cover ChatGPT plan models, so all of them are allowed. "
                "Set CHATGPT_ALLOWED_MODELS to restrict them."
            )
    elif session.is_connected():
        logger.warning(f"ChatGPT plan models cannot be used. {chatgpt_problem}")
        if prefer_subscriptions():
            if registry.get_provider(ProviderType.CHATGPT).list_models(respect_restrictions=False):
                logger.warning("UNISON_PREFER_SUBSCRIPTIONS is on, so ordinary names of these models fail until then.")
            else:
                logger.warning("UNISON_PREFER_SUBSCRIPTIONS is on, but ordinary model names now use other providers.")

    # Special case: Claude plan, through the user's own Claude Code. Off until the user accepts the warning about it.
    registry.register_provider(ProviderType.CLAUDE_CLI, ClaudeCLIModelProvider)
    claude_problem = claude.plan_problem()
    if claude_problem is None:
        valid_providers.append("Claude plan")
        registered_providers.append(ProviderType.CLAUDE_CLI.value)
        logger.warning(claude.short_warning())
        registry.get_provider(ProviderType.CLAUDE_CLI).list_models()  # notes that the program was there at the start
        if get_env("ANTHROPIC_ALLOWED_MODELS") and not get_env("CLAUDE_CLI_ALLOWED_MODELS"):
            logger.warning(
                "ANTHROPIC_ALLOWED_MODELS does not cover Claude plan models, so all of them are allowed. "
                "Set CLAUDE_CLI_ALLOWED_MODELS to restrict them."
            )
    elif claude.was_enabled():
        logger.warning(f"Claude plan models cannot be used. {claude_problem}")
        if prefer_subscriptions():
            if registry.get_provider(ProviderType.CLAUDE_CLI).list_models(respect_restrictions=False):
                logger.warning("UNISON_PREFER_SUBSCRIPTIONS is on, so ordinary names of these models fail until then.")
            else:
                logger.warning("UNISON_PREFER_SUBSCRIPTIONS is on, but ordinary Claude names now use other providers.")

    # Log all registered providers
    if registered_providers:
        logger.info(f"Registered providers: {', '.join(registered_providers)}")

    # Require at least one valid provider
    if not valid_providers:
        raise ValueError(
            "At least one API configuration is required. Please set either:\n"
            "- GEMINI_API_KEY for Gemini models\n"
            "- OPENAI_API_KEY for OpenAI models\n"
            "- ANTHROPIC_API_KEY for Anthropic Claude models\n"
            "- XAI_API_KEY for X.AI GROK models\n"
            "- DIAL_API_KEY for DIAL models\n"
            "- OPENROUTER_API_KEY for OpenRouter (multiple models)\n"
            "- CUSTOM_API_URL for local models (Ollama, vLLM, etc.)\n"
            f"Or use your ChatGPT plan (not in Docker). {chatgpt_problem}\n"
            f"Or use your Claude plan (not in Docker). {claude_problem}"
        )

    logger.info(f"Available providers: {', '.join(valid_providers)}")

    # Log provider priority
    priority_info = []
    if has_native_apis:
        priority_info.append("Native APIs (Gemini, OpenAI, Azure, Anthropic, X.AI, DIAL)")
    if has_custom:
        priority_info.append("Custom endpoints")
    if has_openrouter:
        priority_info.append("OpenRouter (catch-all)")
    plans = [name for name in ("ChatGPT plan", "Claude plan") if name in valid_providers]
    priority_info = plans + priority_info if prefer_subscriptions() else priority_info + plans

    if len(priority_info) > 1:
        logger.info(f"Provider priority: {' → '.join(priority_info)}")

    # Register cleanup function for providers
    _registry_for_cleanup = registry

    def cleanup_providers():
        """Clean up all registered providers on shutdown."""
        try:
            if hasattr(_registry_for_cleanup, "_initialized_providers"):
                for provider in list(_registry_for_cleanup._initialized_providers.values()):
                    try:
                        if provider and hasattr(provider, "close"):
                            provider.close()
                    except Exception:
                        pass
        except Exception:
            pass

    atexit.register(cleanup_providers)

    # Check and log model restrictions
    restriction_service = get_restriction_service()
    restrictions = restriction_service.get_restriction_summary()

    if restrictions:
        logger.info("Model restrictions configured:")
        for provider_name, allowed_models in restrictions.items():
            if isinstance(allowed_models, list):
                logger.info(f"  {provider_name}: {', '.join(allowed_models)}")
            else:
                logger.info(f"  {provider_name}: {allowed_models}")

        # Validate restrictions against known models
        provider_instances = {}
        provider_types_to_validate = [
            ProviderType.GOOGLE,
            ProviderType.OPENAI,
            ProviderType.ANTHROPIC,
            ProviderType.XAI,
            ProviderType.DIAL,
        ]
        if chatgpt_problem is None:
            provider_types_to_validate.append(ProviderType.CHATGPT)
        if claude_problem is None:
            provider_types_to_validate.append(ProviderType.CLAUDE_CLI)
        for provider_type in provider_types_to_validate:
            provider = registry.get_provider(provider_type)
            if provider:
                provider_instances[provider_type] = provider

        if provider_instances:
            restriction_service.validate_against_known_models(provider_instances)
    else:
        logger.info("No model restrictions configured - all models allowed")

    # Check if auto mode has any models available after restrictions
    from config import IS_AUTO_MODE

    if IS_AUTO_MODE:
        available_models = registry.get_available_models(respect_restrictions=True)
        if not available_models:
            logger.error(
                "Auto mode is enabled but no models are available after applying restrictions. "
                "Please check your OPENAI_ALLOWED_MODELS and GOOGLE_ALLOWED_MODELS settings."
            )
            raise ValueError(
                "No models available for auto mode due to restrictions. "
                "Please adjust your allowed model settings or disable auto mode."
            )
