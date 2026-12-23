"""Tests for model restriction functionality."""

import os
from unittest.mock import MagicMock, patch

import pytest

from providers.gemini import GeminiModelProvider
from providers.openai import OpenAIModelProvider
from providers.shared import ProviderType
from utils.model_restrictions import ModelRestrictionService


class TestModelRestrictionService:
    """Test cases for ModelRestrictionService."""

    def test_no_restrictions_by_default(self):
        """Test that no restrictions exist when env vars are not set."""
        _provider = GeminiModelProvider(api_key="test-key")
        flash_target = _provider._resolve_model_name("flash")
        pro_target = _provider._resolve_model_name("pro")
        with patch.dict(os.environ, {}, clear=True):
            service = ModelRestrictionService()

            # Should allow all models
            assert service.is_allowed(ProviderType.OPENAI, "gpt-6.2-sol")
            assert service.is_allowed(ProviderType.OPENAI, "gpt-6-luna")
            assert service.is_allowed(ProviderType.GOOGLE, pro_target)
            assert service.is_allowed(ProviderType.GOOGLE, flash_target)
            assert service.is_allowed(ProviderType.OPENROUTER, "anthropic/claude-opus-4")
            assert service.is_allowed(ProviderType.OPENROUTER, "openai/gpt-6.2-sol")

            # Should have no restrictions
            assert not service.has_restrictions(ProviderType.OPENAI)
            assert not service.has_restrictions(ProviderType.GOOGLE)
            assert not service.has_restrictions(ProviderType.OPENROUTER)

    def test_load_single_model_restriction(self):
        """Test loading a single allowed model."""
        with patch.dict(os.environ, {"OPENAI_ALLOWED_MODELS": "gpt-6-luna"}):
            service = ModelRestrictionService()

            # Should only allow gpt-6-luna
            assert service.is_allowed(ProviderType.OPENAI, "gpt-6-luna")
            assert not service.is_allowed(ProviderType.OPENAI, "gpt-6.2-sol")
            assert not service.is_allowed(ProviderType.OPENAI, "gpt-6.1-terra")

            # Google and OpenRouter should have no restrictions
            assert service.is_allowed(ProviderType.GOOGLE, "gemini-4-carbon")
            assert service.is_allowed(ProviderType.OPENROUTER, "anthropic/claude-opus-4")

    def test_anthropic_allowed_models_restriction(self):
        """ANTHROPIC_ALLOWED_MODELS drives the service like every sibling provider."""
        with patch.dict(os.environ, {"ANTHROPIC_ALLOWED_MODELS": "Claude-Sonnet-5, haiku"}):
            service = ModelRestrictionService()

            assert service.has_restrictions(ProviderType.ANTHROPIC)
            assert service.is_allowed(ProviderType.ANTHROPIC, "claude-sonnet-5")
            assert service.is_allowed(ProviderType.ANTHROPIC, "claude-haiku-4-5", "haiku")
            assert not service.is_allowed(ProviderType.ANTHROPIC, "claude-opus-5")

            # Other providers remain unrestricted
            assert service.is_allowed(ProviderType.OPENAI, "gpt-6.2-sol")

    def test_load_multiple_models_restriction(self):
        """Test loading multiple allowed models."""
        with patch.dict(
            os.environ, {"OPENAI_ALLOWED_MODELS": "gpt-6-luna,gpt-6.1-terra", "GOOGLE_ALLOWED_MODELS": "flash,pro"}
        ):
            # Instantiate providers so alias resolution for allow-lists is available
            openai_provider = OpenAIModelProvider(api_key="test-key")
            gemini_provider = GeminiModelProvider(api_key="test-key")

            from providers.registry import ModelProviderRegistry

            def fake_get_provider(provider_type, force_new=False):
                mapping = {
                    ProviderType.OPENAI: openai_provider,
                    ProviderType.GOOGLE: gemini_provider,
                }
                return mapping.get(provider_type)

            with patch.object(ModelProviderRegistry, "get_provider", side_effect=fake_get_provider):

                service = ModelRestrictionService()

                # Check OpenAI models
                assert service.is_allowed(ProviderType.OPENAI, "gpt-6-luna")
                assert service.is_allowed(ProviderType.OPENAI, "gpt-6.1-terra")
                assert not service.is_allowed(ProviderType.OPENAI, "gpt-6.2-sol")

                # Check Google models
                assert service.is_allowed(ProviderType.GOOGLE, "flash")
                assert service.is_allowed(ProviderType.GOOGLE, "pro")
                # "pro" alias resolves to the highest-ranked pro model
                pro_target = gemini_provider._resolve_model_name("pro")
                assert service.is_allowed(ProviderType.GOOGLE, pro_target)

    def test_case_insensitive_and_whitespace_handling(self):
        """Test that model names are case-insensitive and whitespace is trimmed."""
        with patch.dict(os.environ, {"OPENAI_ALLOWED_MODELS": " GPT-6-Luna , gpt-6.1-Terra "}):
            service = ModelRestrictionService()

            # Should work with any case
            assert service.is_allowed(ProviderType.OPENAI, "gpt-6-luna")
            assert service.is_allowed(ProviderType.OPENAI, "GPT-6-Luna")
            assert service.is_allowed(ProviderType.OPENAI, "gpt-6.1-terra")
            assert service.is_allowed(ProviderType.OPENAI, "GPT-6.1-Terra")

    def test_empty_string_allows_all(self):
        """Test that empty string allows all models (same as unset)."""
        _prov = GeminiModelProvider(api_key="test-key")
        flash_target = _prov._resolve_model_name("flash")
        pro_target = _prov._resolve_model_name("pro")
        with patch.dict(os.environ, {"OPENAI_ALLOWED_MODELS": "", "GOOGLE_ALLOWED_MODELS": "flash"}):
            service = ModelRestrictionService()

            # OpenAI should allow all models (empty string = no restrictions)
            assert service.is_allowed(ProviderType.OPENAI, "gpt-6.2-sol")
            assert service.is_allowed(ProviderType.OPENAI, "gpt-6-luna")
            assert service.is_allowed(ProviderType.OPENAI, "gpt-6.1-terra")

            # Google should only allow flash (and its resolved name)
            assert service.is_allowed(ProviderType.GOOGLE, "flash")
            assert service.is_allowed(ProviderType.GOOGLE, flash_target, "flash")
            assert not service.is_allowed(ProviderType.GOOGLE, "pro")
            assert not service.is_allowed(ProviderType.GOOGLE, pro_target, "pro")

    def test_filter_models(self):
        """Test filtering a list of models based on restrictions."""
        with patch.dict(os.environ, {"OPENAI_ALLOWED_MODELS": "gpt-6-luna,gpt-6.1-terra"}):
            service = ModelRestrictionService()

            models = ["gpt-6.2-sol", "gpt-6-luna", "gpt-6.1-terra", "gpt-5.2-pro"]
            filtered = service.filter_models(ProviderType.OPENAI, models)

            assert filtered == ["gpt-6-luna", "gpt-6.1-terra"]

    def test_get_allowed_models(self):
        """Test getting the set of allowed models."""
        with patch.dict(os.environ, {"OPENAI_ALLOWED_MODELS": "gpt-6-luna,gpt-6.1-terra"}):
            service = ModelRestrictionService()

            allowed = service.get_allowed_models(ProviderType.OPENAI)
            assert allowed == {"gpt-6-luna", "gpt-6.1-terra"}

            # No restrictions for Google
            assert service.get_allowed_models(ProviderType.GOOGLE) is None

    def test_shorthand_names_in_restrictions(self):
        """Test that shorthand names work in restrictions."""
        with patch.dict(os.environ, {"OPENAI_ALLOWED_MODELS": "mini,nano", "GOOGLE_ALLOWED_MODELS": "flash,pro"}):
            # Instantiate providers so the registry can resolve aliases
            OpenAIModelProvider(api_key="test-key")
            GeminiModelProvider(api_key="test-key")

            service = ModelRestrictionService()

            # When providers check models, they pass both resolved and original names
            # OpenAI: 'mini' shorthand allows gpt-6.1-terra
            assert service.is_allowed(ProviderType.OPENAI, "gpt-6.1-terra", "mini")  # How providers actually call it
            assert service.is_allowed(ProviderType.OPENAI, "gpt-6.1-terra")  # Canonical should also be allowed

            # OpenAI: gpt-6-luna allowed directly
            assert service.is_allowed(ProviderType.OPENAI, "gpt-6-luna")
            assert not service.is_allowed(ProviderType.OPENAI, "gpt-6.2-sol")

            # Google should allow both models via shorthands
            _gemini_prov = GeminiModelProvider(api_key="test-key")
            _flash_tgt = _gemini_prov._resolve_model_name("flash")
            _pro_tgt = _gemini_prov._resolve_model_name("pro")
            assert service.is_allowed(ProviderType.GOOGLE, _flash_tgt, "flash")
            assert service.is_allowed(ProviderType.GOOGLE, _pro_tgt, "pro")

            # Also test that full names work when specified in restrictions
            assert service.is_allowed(ProviderType.OPENAI, "gpt-6-luna", "nano")  # Even with shorthand

    def test_validation_against_known_models(self, caplog):
        """Test validation warnings for unknown models."""
        with patch.dict(os.environ, {"OPENAI_ALLOWED_MODELS": "gpt-6-luna,o4-mimi"}):  # Note the typo: o4-mimi
            service = ModelRestrictionService()

            # Create mock provider with known models
            mock_provider = MagicMock()
            mock_provider.MODEL_CAPABILITIES = {
                "gpt-6.2-sol": {"context_window": 200000},
                "gpt-6-luna": {"context_window": 200000},
                "gpt-6.1-terra": {"context_window": 200000},
            }
            mock_provider.list_models.return_value = ["gpt-6.2-sol", "gpt-6-luna", "gpt-6.1-terra"]

            provider_instances = {ProviderType.OPENAI: mock_provider}
            service.validate_against_known_models(provider_instances)

            # Should have logged a warning about the typo
            assert "o4-mimi" in caplog.text
            assert "not a recognized" in caplog.text

    def test_openrouter_model_restrictions(self):
        """Test OpenRouter model restrictions functionality."""
        with patch.dict(os.environ, {"OPENROUTER_ALLOWED_MODELS": "opus,sonnet"}):
            service = ModelRestrictionService()

            # Should only allow specified OpenRouter models
            assert service.is_allowed(ProviderType.OPENROUTER, "opus")
            assert service.is_allowed(ProviderType.OPENROUTER, "sonnet")
            assert service.is_allowed(ProviderType.OPENROUTER, "anthropic/claude-opus-4", "opus")  # With original name
            assert not service.is_allowed(ProviderType.OPENROUTER, "haiku")
            assert not service.is_allowed(ProviderType.OPENROUTER, "anthropic/claude-3-haiku")
            assert not service.is_allowed(ProviderType.OPENROUTER, "mistral-large")

            # Other providers should have no restrictions
            assert service.is_allowed(ProviderType.OPENAI, "gpt-6.2-sol")
            assert service.is_allowed(ProviderType.GOOGLE, "pro")

            # Should have restrictions for OpenRouter
            assert service.has_restrictions(ProviderType.OPENROUTER)
            assert not service.has_restrictions(ProviderType.OPENAI)
            assert not service.has_restrictions(ProviderType.GOOGLE)

    def test_openrouter_filter_models(self):
        """Test filtering OpenRouter models based on restrictions."""
        with patch.dict(os.environ, {"OPENROUTER_ALLOWED_MODELS": "opus,mistral"}):
            service = ModelRestrictionService()

            models = ["opus", "sonnet", "haiku", "mistral", "llama"]
            filtered = service.filter_models(ProviderType.OPENROUTER, models)

            assert filtered == ["opus", "mistral"]

    def test_combined_provider_restrictions(self):
        """Test that restrictions work correctly when set for multiple providers."""
        with patch.dict(
            os.environ,
            {
                "OPENAI_ALLOWED_MODELS": "gpt-6-luna",
                "GOOGLE_ALLOWED_MODELS": "flash",
                "OPENROUTER_ALLOWED_MODELS": "opus,sonnet",
            },
        ):
            service = ModelRestrictionService()

            # OpenAI restrictions
            assert service.is_allowed(ProviderType.OPENAI, "gpt-6-luna")
            assert not service.is_allowed(ProviderType.OPENAI, "gpt-6.2-sol")

            # Google restrictions
            assert service.is_allowed(ProviderType.GOOGLE, "flash")
            assert not service.is_allowed(ProviderType.GOOGLE, "pro")

            # OpenRouter restrictions
            assert service.is_allowed(ProviderType.OPENROUTER, "opus")
            assert service.is_allowed(ProviderType.OPENROUTER, "sonnet")
            assert not service.is_allowed(ProviderType.OPENROUTER, "haiku")

            # All providers should have restrictions
            assert service.has_restrictions(ProviderType.OPENAI)
            assert service.has_restrictions(ProviderType.GOOGLE)
            assert service.has_restrictions(ProviderType.OPENROUTER)


class TestProviderIntegration:
    """Test integration with actual providers."""

    @patch.dict(os.environ, {"OPENAI_ALLOWED_MODELS": "gpt-6-luna"})
    def test_openai_provider_respects_restrictions(self):
        """Test that OpenAI provider respects restrictions."""
        # Clear any cached restriction service
        import utils.model_restrictions

        utils.model_restrictions._restriction_service = None

        provider = OpenAIModelProvider(api_key="test-key")

        # Should validate allowed model
        assert provider.validate_model_name("gpt-6-luna")

        # Should not validate disallowed model
        assert not provider.validate_model_name("gpt-6.2-sol")

        # get_capabilities should raise for disallowed model
        with pytest.raises(ValueError) as exc_info:
            provider.get_capabilities("gpt-6.2-sol")
        assert "not allowed by restriction policy" in str(exc_info.value)

    def test_gemini_provider_respects_restrictions(self):
        """Test that Gemini provider respects restrictions."""
        flash_target = GeminiModelProvider(api_key="test-key")._resolve_model_name("flash")
        with patch.dict(os.environ, {"GOOGLE_ALLOWED_MODELS": f"{flash_target},flash"}):
            # Clear any cached restriction service
            import utils.model_restrictions

            utils.model_restrictions._restriction_service = None

            provider = GeminiModelProvider(api_key="test-key")

            # Should validate allowed models (both shorthand and full name allowed)
            assert provider.validate_model_name("flash")
            assert provider.validate_model_name(flash_target)

            # Should not validate disallowed model
            assert not provider.validate_model_name("pro")

            # get_capabilities should raise for disallowed model
            with pytest.raises(ValueError) as exc_info:
                provider.get_capabilities("pro")
            assert "not allowed by restriction policy" in str(exc_info.value)

    @patch.dict(os.environ, {"GOOGLE_ALLOWED_MODELS": "flash"})
    def test_gemini_parameter_order_regression_protection(self):
        """Test that prevents regression of parameter order bug in is_allowed calls.

        This test specifically catches the bug where parameters were incorrectly
        passed as (provider, user_input, resolved_name) instead of
        (provider, resolved_name, user_input).

        The bug was subtle because the is_allowed method uses OR logic, so it
        worked in most cases by accident. This test creates a scenario where
        the parameter order matters.
        """
        # Clear any cached restriction service
        import utils.model_restrictions

        utils.model_restrictions._restriction_service = None

        provider = GeminiModelProvider(api_key="test-key")

        from providers.registry import ModelProviderRegistry

        with patch.object(ModelProviderRegistry, "get_provider", return_value=provider):

            # Test case: Only alias "flash" is allowed, not the full name
            # If parameters are in wrong order, this test will catch it

            # Should allow "flash" alias
            assert provider.validate_model_name("flash")

            # Should allow getting capabilities for "flash"
            capabilities = provider.get_capabilities("flash")
            flash_target = provider._resolve_model_name("flash")
            assert capabilities.model_name == flash_target

            # Canonical form should also be allowed now that alias is on the allowlist
            assert provider.validate_model_name(flash_target)
            # Unrelated models remain blocked
            assert not provider.validate_model_name("pro")
            pro_target = provider._resolve_model_name("pro")
            assert not provider.validate_model_name(pro_target)

    def test_gemini_parameter_order_edge_case_full_name_only(self):
        """Test parameter order with only full name allowed, not alias.

        This is the reverse scenario - only the full canonical name is allowed,
        not the shorthand alias. This tests that the parameter order is correct
        when resolving aliases.
        """
        flash_target = GeminiModelProvider(api_key="test-key")._resolve_model_name("flash")
        with patch.dict(os.environ, {"GOOGLE_ALLOWED_MODELS": flash_target}):
            # Clear any cached restriction service
            import utils.model_restrictions

            utils.model_restrictions._restriction_service = None

            provider = GeminiModelProvider(api_key="test-key")

            # Should allow full name
            assert provider.validate_model_name(flash_target)

            # Should also allow alias that resolves to allowed full name
            # This works because is_allowed checks both resolved_name and original_name
            assert provider.validate_model_name("flash")

            # Should not allow "pro" alias
            assert not provider.validate_model_name("pro")
            pro_target = provider._resolve_model_name("pro")
            assert not provider.validate_model_name(pro_target)


class TestCustomProviderOpenRouterRestrictions:
    """Test custom provider integration with OpenRouter restrictions."""

    @patch.dict(os.environ, {"OPENROUTER_ALLOWED_MODELS": "opus,sonnet", "OPENROUTER_API_KEY": "test-key"})
    def test_custom_provider_respects_openrouter_restrictions(self):
        """Test that custom provider correctly defers OpenRouter models to OpenRouter provider."""
        # Clear any cached restriction service
        import utils.model_restrictions

        utils.model_restrictions._restriction_service = None

        from providers.custom import CustomProvider

        provider = CustomProvider(base_url="http://test.com/v1")

        # CustomProvider should NOT validate OpenRouter models - they should be deferred to OpenRouter
        assert not provider.validate_model_name("opus")
        assert not provider.validate_model_name("sonnet")
        assert not provider.validate_model_name("haiku")

        # Should still validate custom models defined in conf/custom_models.json
        assert provider.validate_model_name("local-llama")

    @patch.dict(os.environ, {"OPENROUTER_ALLOWED_MODELS": "opus", "OPENROUTER_API_KEY": "test-key"})
    def test_custom_provider_openrouter_capabilities_restrictions(self):
        """Test that custom provider's get_capabilities correctly handles OpenRouter models."""
        # Clear any cached restriction service
        import utils.model_restrictions

        utils.model_restrictions._restriction_service = None

        from providers.custom import CustomProvider

        provider = CustomProvider(base_url="http://test.com/v1")

        # For OpenRouter models, CustomProvider should defer by raising
        with pytest.raises(ValueError):
            provider.get_capabilities("opus")

        # Should raise for disallowed OpenRouter model (still defers)
        with pytest.raises(ValueError):
            provider.get_capabilities("haiku")

        # Should still work for custom models
        capabilities = provider.get_capabilities("local-llama")
        assert capabilities.provider == ProviderType.CUSTOM

    @patch.dict(os.environ, {"OPENROUTER_ALLOWED_MODELS": "opus"}, clear=False)
    def test_custom_provider_no_openrouter_key_ignores_restrictions(self):
        """Test that when OpenRouter key is not set, cloud models are rejected regardless of restrictions."""
        # Make sure OPENROUTER_API_KEY is not set
        if "OPENROUTER_API_KEY" in os.environ:
            del os.environ["OPENROUTER_API_KEY"]
        # Clear any cached restriction service
        import utils.model_restrictions

        utils.model_restrictions._restriction_service = None

        from providers.custom import CustomProvider

        provider = CustomProvider(base_url="http://test.com/v1")

        # Should not validate OpenRouter models when key is not available
        assert not provider.validate_model_name("opus")  # Even though it's in allowed list
        assert not provider.validate_model_name("haiku")

        # Should still validate custom models
        assert provider.validate_model_name("local-llama")

    @patch.dict(os.environ, {"OPENROUTER_ALLOWED_MODELS": "", "OPENROUTER_API_KEY": "test-key"})
    def test_custom_provider_empty_restrictions_allows_all_openrouter(self):
        """Test that custom provider correctly defers OpenRouter models regardless of restrictions."""
        # Clear any cached restriction service
        import utils.model_restrictions

        utils.model_restrictions._restriction_service = None

        from providers.custom import CustomProvider

        provider = CustomProvider(base_url="http://test.com/v1")

        # CustomProvider should NOT validate OpenRouter models - they should be deferred to OpenRouter
        assert not provider.validate_model_name("opus")
        assert not provider.validate_model_name("sonnet")
        assert not provider.validate_model_name("haiku")


class TestRegistryIntegration:
    """Test integration with ModelProviderRegistry."""

    @patch.dict(os.environ, {"OPENAI_ALLOWED_MODELS": "mini", "GOOGLE_ALLOWED_MODELS": "flash"})
    def test_registry_with_shorthand_restrictions(self):
        """Test that registry handles shorthand restrictions correctly."""
        # Clear cached restriction service
        import utils.model_restrictions

        utils.model_restrictions._restriction_service = None

        from providers.registry import get_default_registry

        # Clear registry cache
        get_default_registry().clear_cache()

        # Get available models with restrictions
        # This test documents current behavior - get_available_models doesn't handle aliases
        get_default_registry().get_available_models(respect_restrictions=True)

        # Currently, this will be empty because get_available_models doesn't
        # recognize that "mini" allows "gpt-6.1-terra"
        # This is a known limitation that should be documented

    @patch("providers.registry.ModelProviderRegistry.get_provider")
    def test_get_available_models_respects_restrictions(self, mock_get_provider):
        """Test that registry filters models based on restrictions."""
        from providers.registry import get_default_registry

        # Mock providers
        mock_openai = MagicMock()
        mock_openai.MODEL_CAPABILITIES = {
            "gpt-6.2-sol": {"context_window": 200000},
            "gpt-6-luna": {"context_window": 200000},
        }
        mock_openai.get_provider_type.return_value = ProviderType.OPENAI

        def openai_list_models(
            *,
            respect_restrictions: bool = True,
            include_aliases: bool = True,
            lowercase: bool = False,
            unique: bool = False,
        ):
            from utils.model_restrictions import get_restriction_service

            restriction_service = get_restriction_service() if respect_restrictions else None
            models = []
            for model_name, config in mock_openai.MODEL_CAPABILITIES.items():
                if isinstance(config, str):
                    target_model = config
                    if restriction_service and not restriction_service.is_allowed(ProviderType.OPENAI, target_model):
                        continue
                    if include_aliases:
                        models.append(model_name)
                else:
                    if restriction_service and not restriction_service.is_allowed(ProviderType.OPENAI, model_name):
                        continue
                    models.append(model_name)
            if lowercase:
                models = [m.lower() for m in models]
            if unique:
                seen = set()
                ordered = []
                for name in models:
                    if name in seen:
                        continue
                    seen.add(name)
                    ordered.append(name)
                models = ordered
            return models

        mock_openai.list_models = MagicMock(side_effect=openai_list_models)

        mock_gemini = MagicMock()
        mock_gemini.MODEL_CAPABILITIES = {
            "gemini-4-carbon": {"context_window": 1048576},
            "gemini-3.8-flash": {"context_window": 1048576},
        }
        mock_gemini.get_provider_type.return_value = ProviderType.GOOGLE

        def gemini_list_models(
            *,
            respect_restrictions: bool = True,
            include_aliases: bool = True,
            lowercase: bool = False,
            unique: bool = False,
        ):
            from utils.model_restrictions import get_restriction_service

            restriction_service = get_restriction_service() if respect_restrictions else None
            models = []
            for model_name, config in mock_gemini.MODEL_CAPABILITIES.items():
                if isinstance(config, str):
                    target_model = config
                    if restriction_service and not restriction_service.is_allowed(ProviderType.GOOGLE, target_model):
                        continue
                    if include_aliases:
                        models.append(model_name)
                else:
                    if restriction_service and not restriction_service.is_allowed(ProviderType.GOOGLE, model_name):
                        continue
                    models.append(model_name)
            if lowercase:
                models = [m.lower() for m in models]
            if unique:
                seen = set()
                ordered = []
                for name in models:
                    if name in seen:
                        continue
                    seen.add(name)
                    ordered.append(name)
                models = ordered
            return models

        mock_gemini.list_models = MagicMock(side_effect=gemini_list_models)

        def get_provider_side_effect(provider_type):
            if provider_type == ProviderType.OPENAI:
                return mock_openai
            elif provider_type == ProviderType.GOOGLE:
                return mock_gemini
            return None

        mock_get_provider.side_effect = get_provider_side_effect

        # Set up registry with providers
        registry = get_default_registry()
        registry._providers = {
            ProviderType.OPENAI: type(mock_openai),
            ProviderType.GOOGLE: type(mock_gemini),
        }

        # Use a model name from the mock capabilities directly since these are mock providers
        _mock_flash = "gemini-3.8-flash"
        _mock_pro = "gemini-4-carbon"
        with patch.dict(os.environ, {"OPENAI_ALLOWED_MODELS": "gpt-6-luna", "GOOGLE_ALLOWED_MODELS": _mock_flash}):
            # Clear cached restriction service
            import utils.model_restrictions

            utils.model_restrictions._restriction_service = None

            available = get_default_registry().get_available_models(respect_restrictions=True)

            # Should only include allowed models
            assert "gpt-6-luna" in available
            assert "gpt-6.2-sol" not in available
            assert _mock_flash in available
            # Non-flash Gemini models should be blocked
            assert _mock_pro not in available


class TestShorthandRestrictions:
    """Test that shorthand model names work correctly in restrictions."""

    @patch.dict(os.environ, {"OPENAI_ALLOWED_MODELS": "mini", "GOOGLE_ALLOWED_MODELS": "flash"})
    def test_providers_validate_shorthands_correctly(self):
        """Test that providers correctly validate shorthand names."""
        # Clear cached restriction service
        import utils.model_restrictions

        utils.model_restrictions._restriction_service = None

        # Test OpenAI provider
        openai_provider = OpenAIModelProvider(api_key="test-key")
        gemini_provider = GeminiModelProvider(api_key="test-key")

        mini_target = openai_provider._resolve_model_name("mini")
        flash_target = gemini_provider._resolve_model_name("flash")

        from providers.registry import ModelProviderRegistry

        def registry_side_effect(provider_type, force_new=False):
            mapping = {
                ProviderType.OPENAI: openai_provider,
                ProviderType.GOOGLE: gemini_provider,
            }
            return mapping.get(provider_type)

        with patch.object(ModelProviderRegistry, "get_provider", side_effect=registry_side_effect):  # patches class
            assert openai_provider.validate_model_name("mini")  # Should work with shorthand
            assert openai_provider.validate_model_name(mini_target)  # Canonical resolved from shorthand
            assert not openai_provider.validate_model_name("gpt-6-luna")  # Unrelated model still blocked

            # Test Gemini provider
            assert gemini_provider.validate_model_name("flash")  # Should work with shorthand
            assert gemini_provider.validate_model_name(flash_target)  # Canonical allowed
            assert not gemini_provider.validate_model_name("pro")  # Not allowed

    @patch.dict(os.environ, {"OPENAI_ALLOWED_MODELS": "nano,mini,gpt-6.1-terra"})
    def test_multiple_shorthands_for_same_model(self):
        """Test that multiple shorthands work correctly."""
        # Clear cached restriction service
        import utils.model_restrictions

        utils.model_restrictions._restriction_service = None

        openai_provider = OpenAIModelProvider(api_key="test-key")
        o3mini_target = openai_provider._resolve_model_name("nano")

        # Both shorthands should work
        assert openai_provider.validate_model_name("mini")
        assert openai_provider.validate_model_name("nano")

        # Resolved names should be allowed when their shorthands are present
        assert openai_provider.validate_model_name("gpt-6.1-terra")  # Explicitly allowed
        assert openai_provider.validate_model_name(o3mini_target)  # Allowed via shorthand

        # Other models should not work
        assert not openai_provider.validate_model_name("gpt-6.2-sol")
        assert not openai_provider.validate_model_name("gpt-5.2-pro")

    def test_both_shorthand_and_full_name_allowed(self):
        """Test that we can allow both shorthand and full names."""
        openai_provider = OpenAIModelProvider(api_key="test-key")
        mini_target = openai_provider._resolve_model_name("mini")
        flash_target = GeminiModelProvider(api_key="test-key")._resolve_model_name("flash")

        with patch.dict(
            os.environ,
            {"OPENAI_ALLOWED_MODELS": f"mini,{mini_target}", "GOOGLE_ALLOWED_MODELS": f"flash,{flash_target}"},
        ):
            # Clear cached restriction service
            import utils.model_restrictions

            utils.model_restrictions._restriction_service = None

            # OpenAI - both alias and canonical are allowed
            assert openai_provider.validate_model_name("mini")
            assert openai_provider.validate_model_name(mini_target)

            # Gemini - both flash and full name are allowed
            gemini_provider = GeminiModelProvider(api_key="test-key")
            assert gemini_provider.validate_model_name("flash")
            assert gemini_provider.validate_model_name(flash_target)


class TestAutoModeWithRestrictions:
    """Test auto mode behavior with restrictions."""

    @patch("providers.registry.ModelProviderRegistry.get_provider")
    def test_fallback_model_respects_restrictions(self, mock_get_provider):
        """Test that fallback model selection respects restrictions."""
        from providers.registry import get_default_registry
        from tools.models import ToolModelCategory

        # Mock providers
        mock_openai = MagicMock()
        mock_openai.MODEL_CAPABILITIES = {
            "gpt-6.2-sol": {"context_window": 200000},
            "gpt-6-luna": {"context_window": 200000},
            "gpt-6.1-terra": {"context_window": 200000},
        }
        mock_openai.get_provider_type.return_value = ProviderType.OPENAI

        def openai_list_models(
            *,
            respect_restrictions: bool = True,
            include_aliases: bool = True,
            lowercase: bool = False,
            unique: bool = False,
        ):
            from utils.model_restrictions import get_restriction_service

            restriction_service = get_restriction_service() if respect_restrictions else None
            models = []
            for model_name, config in mock_openai.MODEL_CAPABILITIES.items():
                if isinstance(config, str):
                    target_model = config
                    if restriction_service and not restriction_service.is_allowed(ProviderType.OPENAI, target_model):
                        continue
                    if include_aliases:
                        models.append(model_name)
                else:
                    if restriction_service and not restriction_service.is_allowed(ProviderType.OPENAI, model_name):
                        continue
                    models.append(model_name)
            if lowercase:
                models = [m.lower() for m in models]
            if unique:
                seen = set()
                ordered = []
                for name in models:
                    if name in seen:
                        continue
                    seen.add(name)
                    ordered.append(name)
                models = ordered
            return models

        mock_openai.list_models = MagicMock(side_effect=openai_list_models)

        # Add get_preferred_model method to mock to match new implementation
        def get_preferred_model(category, allowed_models):
            # Simple preference logic for testing - just return first allowed model
            return allowed_models[0] if allowed_models else None

        mock_openai.get_preferred_model = get_preferred_model

        def get_provider_side_effect(provider_type):
            if provider_type == ProviderType.OPENAI:
                return mock_openai
            return None

        mock_get_provider.side_effect = get_provider_side_effect

        # Set up registry
        registry = get_default_registry()
        registry._providers = {ProviderType.OPENAI: type(mock_openai)}

        with patch.dict(os.environ, {"OPENAI_ALLOWED_MODELS": "gpt-6.1-terra"}):
            # Clear cached restriction service
            import utils.model_restrictions

            utils.model_restrictions._restriction_service = None

            # Should pick gpt-6.1-terra instead of gpt-6-luna for fast response
            model = get_default_registry().get_preferred_fallback_model(ToolModelCategory.FAST_RESPONSE)
            assert model == "gpt-6.1-terra"

    def test_fallback_with_shorthand_restrictions(self, monkeypatch):
        """Test fallback model selection with shorthand restrictions."""
        # Use monkeypatch to set environment variables with automatic cleanup
        monkeypatch.setenv("OPENAI_ALLOWED_MODELS", "mini")
        monkeypatch.setenv("GEMINI_API_KEY", "")
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")

        # Clear caches and reset registry
        import utils.model_restrictions
        from providers.registry import get_default_registry
        from tools.models import ToolModelCategory

        utils.model_restrictions._restriction_service = None

        # Store original providers for restoration
        registry = get_default_registry()
        original_providers = registry._providers.copy()
        original_initialized = registry._initialized_providers.copy()

        try:
            # Clear registry and register only OpenAI and Gemini providers
            registry.clear_cache()
            for pt in list(registry._providers.keys()):
                registry.unregister_provider(pt)
            from providers.gemini import GeminiModelProvider
            from providers.openai import OpenAIModelProvider

            registry.register_provider(ProviderType.OPENAI, OpenAIModelProvider)
            registry.register_provider(ProviderType.GOOGLE, GeminiModelProvider)

            # Even with "mini" restriction, fallback should work if provider handles it correctly
            # This tests the real-world scenario
            model = registry.get_preferred_fallback_model(ToolModelCategory.FAST_RESPONSE)

            # The fallback will depend on how get_available_models handles aliases
            # When "mini" is allowed, it's returned as the allowed model
            # "mini" is now an alias for gpt-6.1-terra, but the list shows "mini" itself
            # The fallback should return a valid model from an available provider
            assert model is not None
            # It could be the allowed OpenAI model or a Gemini model (no restrictions)
            _gemini_prov = GeminiModelProvider(api_key="test-key")
            _flash_tgt = _gemini_prov._resolve_model_name("flash")
            _openai_prov = OpenAIModelProvider(api_key="test-key")
            _mini_tgt = _openai_prov._resolve_model_name("mini")
            assert model in ["mini", _mini_tgt, "gpt-6.1-terra", _flash_tgt]
        finally:
            # Restore original registry state
            registry = get_default_registry()
            registry._providers.clear()
            registry._initialized_providers.clear()
            registry._providers.update(original_providers)
            registry._initialized_providers.update(original_initialized)
