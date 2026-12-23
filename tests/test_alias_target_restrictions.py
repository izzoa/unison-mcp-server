"""
Tests for alias and target model restriction validation.

This test suite ensures that the restriction service properly validates
both alias names and their target models, preventing policy bypass vulnerabilities.
"""

import os
from unittest.mock import patch

from providers.gemini import GeminiModelProvider
from providers.openai import OpenAIModelProvider
from providers.shared import ProviderType
from utils.model_restrictions import ModelRestrictionService


class TestAliasTargetRestrictions:
    """Test that restriction validation works for both aliases and their targets."""

    def test_openai_alias_target_validation_comprehensive(self):
        """Test OpenAI provider includes both aliases and targets in validation."""
        provider = OpenAIModelProvider(api_key="test-key")

        # Get all known models including aliases and targets
        all_known = provider.list_models(respect_restrictions=False, include_aliases=True, lowercase=True, unique=True)

        # Dynamically resolve expected targets
        mini_target = provider._resolve_model_name("mini")
        o3mini_target = provider._resolve_model_name("nano")

        # Should include both aliases and their targets
        assert "mini" in all_known  # alias
        assert mini_target in all_known  # target of 'mini'
        assert "nano" in all_known  # alias
        assert o3mini_target in all_known  # target of 'nano'

    def test_gemini_alias_target_validation_comprehensive(self):
        """Test Gemini provider includes both aliases and targets in validation."""
        provider = GeminiModelProvider(api_key="test-key")

        # Get all known models including aliases and targets
        all_known = provider.list_models(respect_restrictions=False, include_aliases=True, lowercase=True, unique=True)

        # Dynamically resolve expected targets using the provider's own resolution
        flash_target = provider._resolve_model_name("flash")
        pro_target = provider._resolve_model_name("pro")

        # Should include both aliases and their targets
        assert "flash" in all_known  # alias
        assert flash_target in all_known  # target of 'flash'
        assert "pro" in all_known  # alias
        assert pro_target in all_known  # target of 'pro'

    @patch.dict(os.environ, {"OPENAI_ALLOWED_MODELS": "gpt-5.2"})  # Allow target
    def test_restriction_policy_allows_alias_when_target_allowed(self):
        """Test that restriction policy allows alias when target model is allowed.

        This is the correct user-friendly behavior - if you allow 'gpt-5.2',
        you should be able to use its aliases 'gpt5.2' and 'gpt-5.2'.
        Note: 'mini' is now an alias for 'gpt-6.1-terra', not 'gpt-5.2'.
        """
        # Clear cached restriction service
        import utils.model_restrictions

        utils.model_restrictions._restriction_service = None

        provider = OpenAIModelProvider(api_key="test-key")

        # Both target and its actual aliases should be allowed
        assert provider.validate_model_name("gpt-5.2")
        assert provider.validate_model_name("gpt5.2")

    @patch.dict(os.environ, {"OPENAI_ALLOWED_MODELS": "mini"})  # Allow alias only
    def test_restriction_policy_alias_allows_canonical(self):
        """Alias-only allowlists should permit both the alias and its canonical target."""
        import utils.model_restrictions

        utils.model_restrictions._restriction_service = None

        provider = OpenAIModelProvider(api_key="test-key")
        mini_target = provider._resolve_model_name("mini")

        assert provider.validate_model_name("mini")
        assert provider.validate_model_name(mini_target)
        # A different model not covered by the "mini" alias should be blocked
        assert not provider.validate_model_name("gpt-5.2-pro")

    @patch.dict(os.environ, {"OPENAI_ALLOWED_MODELS": "gpt5.2"})
    def test_restriction_policy_alias_allows_short_name(self):
        """Common aliases like 'gpt5.2' should allow their canonical forms."""
        import utils.model_restrictions

        utils.model_restrictions._restriction_service = None

        provider = OpenAIModelProvider(api_key="test-key")
        gpt5_target = provider._resolve_model_name("gpt5.2")

        assert provider.validate_model_name("gpt5.2")
        assert provider.validate_model_name(gpt5_target)

    def test_gemini_restriction_policy_allows_alias_when_target_allowed(self):
        """Test Gemini restriction policy allows alias when target is allowed."""
        # Use the provider's own resolution to get the canonical target for "flash"
        _provider = GeminiModelProvider(api_key="test-key")
        flash_target = _provider._resolve_model_name("flash")

        import utils.model_restrictions

        utils.model_restrictions._restriction_service = None
        with patch.dict(os.environ, {"GOOGLE_ALLOWED_MODELS": flash_target}, clear=False):
            utils.model_restrictions._restriction_service = None

            provider = GeminiModelProvider(api_key="test-key")

            # Both target and alias should be allowed
            assert provider.validate_model_name(flash_target)
            assert provider.validate_model_name("flash")

    @patch.dict(os.environ, {"GOOGLE_ALLOWED_MODELS": "flash"})  # Allow alias only
    def test_gemini_restriction_policy_alias_allows_canonical(self):
        """Gemini alias allowlists should permit canonical forms."""
        import utils.model_restrictions

        utils.model_restrictions._restriction_service = None

        provider = GeminiModelProvider(api_key="test-key")
        flash_target = provider._resolve_model_name("flash")

        assert provider.validate_model_name("flash")
        assert provider.validate_model_name(flash_target)

    def test_restriction_service_validation_includes_all_targets(self):
        """Test that restriction service validation knows about all aliases and targets."""
        with patch.dict(os.environ, {"OPENAI_ALLOWED_MODELS": "gpt-5.2,invalid-model"}):
            service = ModelRestrictionService()

            # Create real provider instances
            provider_instances = {ProviderType.OPENAI: OpenAIModelProvider(api_key="test-key")}

            # Capture warnings
            with patch("utils.model_restrictions.logger") as mock_logger:
                service.validate_against_known_models(provider_instances)

                # Should have warned about the invalid model
                warning_calls = [call for call in mock_logger.warning.call_args_list if "invalid-model" in str(call)]
                assert len(warning_calls) > 0, "Should have warned about invalid-model"

                # The warning should include both aliases and targets in known models
                warning_message = str(warning_calls[0])
                assert "gpt5.2" in warning_message or "gpt-5.2" in warning_message  # aliases should be in known models

    def test_both_alias_and_target_allowed_when_both_specified(self):
        """Test that both alias and target work when both are explicitly allowed."""
        provider = OpenAIModelProvider(api_key="test-key")
        mini_target = provider._resolve_model_name("mini")
        o4mini_target = provider._resolve_model_name("gpt5.2")

        with patch.dict(os.environ, {"OPENAI_ALLOWED_MODELS": f"mini,{mini_target},{o4mini_target},gpt5.2"}):
            # Clear cached restriction service
            import utils.model_restrictions

            utils.model_restrictions._restriction_service = None

            # All should be allowed since we explicitly allowed them
            assert provider.validate_model_name("mini")  # alias
            assert provider.validate_model_name(mini_target)  # target
            assert provider.validate_model_name(o4mini_target)  # target
            assert provider.validate_model_name("gpt5.2")  # alias

    @patch.dict(
        os.environ,
        {"OPENAI_ALLOWED_MODELS": "gpt5.2", "OPENAI_API_KEY": "test-key"},
        clear=True,
    )
    def test_service_alias_allows_canonical_openai(self):
        """ModelRestrictionService should permit canonical names resolved from aliases."""
        import utils.model_restrictions

        utils.model_restrictions._restriction_service = None
        provider = OpenAIModelProvider(api_key="test-key")
        gpt5_target = provider._resolve_model_name("gpt5.2")
        service = ModelRestrictionService()

        assert service.is_allowed(ProviderType.OPENAI, gpt5_target)
        assert provider.validate_model_name(gpt5_target)

    @patch.dict(
        os.environ,
        {"GOOGLE_ALLOWED_MODELS": "flash", "GEMINI_API_KEY": "test-key"},
        clear=True,
    )
    def test_service_alias_allows_canonical_gemini(self):
        """Gemini alias allowlists should permit canonical forms."""
        import utils.model_restrictions

        utils.model_restrictions._restriction_service = None
        provider = GeminiModelProvider(api_key="test-key")
        flash_target = provider._resolve_model_name("flash")
        service = ModelRestrictionService()

        assert service.is_allowed(ProviderType.GOOGLE, flash_target)
        assert provider.validate_model_name(flash_target)

    def test_alias_target_policy_regression_prevention(self):
        """Regression test to ensure aliases and targets are both validated properly.

        This test specifically prevents the bug where list_models() only returned
        aliases but not their targets, causing restriction validation to miss
        deny-list entries for target models.
        """
        # Test OpenAI provider
        openai_provider = OpenAIModelProvider(api_key="test-key")
        openai_all_known = openai_provider.list_models(
            respect_restrictions=False, include_aliases=True, lowercase=True, unique=True
        )

        # Verify that for each alias, its target is also included
        for model_name, config in openai_provider.MODEL_CAPABILITIES.items():
            assert model_name.lower() in openai_all_known
            if isinstance(config, str):  # This is an alias
                # The target should also be in the known models
                assert (
                    config.lower() in openai_all_known
                ), f"Target '{config}' for alias '{model_name}' not in known models"

        # Test Gemini provider
        gemini_provider = GeminiModelProvider(api_key="test-key")
        gemini_all_known = gemini_provider.list_models(
            respect_restrictions=False, include_aliases=True, lowercase=True, unique=True
        )

        # Verify that for each alias, its target is also included
        for model_name, config in gemini_provider.MODEL_CAPABILITIES.items():
            assert model_name.lower() in gemini_all_known
            if isinstance(config, str):  # This is an alias
                # The target should also be in the known models
                assert (
                    config.lower() in gemini_all_known
                ), f"Target '{config}' for alias '{model_name}' not in known models"

    def test_no_duplicate_models_in_alias_aware_listing(self):
        """Test that alias-aware list_models variant doesn't return duplicates."""
        # Test all providers
        providers = [
            OpenAIModelProvider(api_key="test-key"),
            GeminiModelProvider(api_key="test-key"),
        ]

        for provider in providers:
            all_known = provider.list_models(
                respect_restrictions=False, include_aliases=True, lowercase=True, unique=True
            )
            # Should not have duplicates
            assert len(all_known) == len(set(all_known)), f"{provider.__class__.__name__} returns duplicate models"

    def test_restriction_validation_uses_polymorphic_interface(self):
        """Test that restriction validation uses the clean polymorphic interface."""
        service = ModelRestrictionService()

        # Create a mock provider
        from unittest.mock import MagicMock

        mock_provider = MagicMock()
        mock_provider.list_models.return_value = ["model1", "model2", "target-model"]

        # Set up a restriction that should trigger validation
        service.restrictions = {ProviderType.OPENAI: {"invalid-model"}}

        provider_instances = {ProviderType.OPENAI: mock_provider}

        # Should call the polymorphic method
        service.validate_against_known_models(provider_instances)

        # Verify the polymorphic method was called
        mock_provider.list_models.assert_called_once_with(
            respect_restrictions=False,
            include_aliases=True,
            lowercase=True,
            unique=True,
        )

    @patch.dict(os.environ, {"OPENAI_ALLOWED_MODELS": "gpt-5.2"})  # Restrict to specific model
    def test_complex_alias_chains_handled_correctly(self):
        """Test that complex alias chains are handled correctly in restrictions."""
        # Clear cached restriction service
        import utils.model_restrictions

        utils.model_restrictions._restriction_service = None

        provider = OpenAIModelProvider(api_key="test-key")

        # Only gpt-5.2 should be allowed
        assert provider.validate_model_name("gpt-5.2")

        # Other models should be blocked
        assert not provider.validate_model_name("codex")
        assert not provider.validate_model_name("gpt-6-luna")

    def test_critical_regression_validation_sees_alias_targets(self):
        """CRITICAL REGRESSION TEST: Ensure validation can see alias target models.

        This test prevents the specific bug where list_models() only returned
        alias keys but not their targets, causing validate_against_known_models()
        to miss restrictions on target model names.

        Before the fix:
        - list_models() returned ["mini", "nano"] (aliases only)
        - validate_against_known_models() only checked against ["mini", "nano"]
        - A restriction on "gpt-5.2" (target) would not be recognized as valid

        After the fix:
        - list_models(respect_restrictions=False, include_aliases=True, lowercase=True, unique=True) returns ["mini", "nano", "gpt-5.2", "gpt-6-luna"] (aliases + targets)
        - validate_against_known_models() checks against all names
        - A restriction on "gpt-5.2" is recognized as valid
        """
        # This test specifically validates the HIGH-severity bug that was found
        service = ModelRestrictionService()

        # Create provider instance
        provider = OpenAIModelProvider(api_key="test-key")
        provider_instances = {ProviderType.OPENAI: provider}

        # Get all known models - should include BOTH aliases AND targets
        all_known = provider.list_models(respect_restrictions=False, include_aliases=True, lowercase=True, unique=True)

        # Critical check: should contain both aliases and their targets
        assert "mini" in all_known  # alias
        mini_target = provider._resolve_model_name("mini")
        o3mini_target = provider._resolve_model_name("nano")
        assert mini_target in all_known  # target of mini - THIS WAS MISSING BEFORE
        assert "nano" in all_known  # alias
        assert o3mini_target in all_known  # target of nano - THIS WAS MISSING BEFORE

        # Simulate restriction validation with a target model name
        # This should NOT warn because "gpt-5.2" is a valid target
        with patch("utils.model_restrictions.logger") as mock_logger:
            # Set restriction to target model (not alias)
            service.restrictions = {ProviderType.OPENAI: {"gpt-5.2"}}

            # This should NOT generate warnings because gpt-5.2 is known
            service.validate_against_known_models(provider_instances)

            # Should NOT have any warnings about gpt-5.2 being unrecognized
            warning_calls = [
                call
                for call in mock_logger.warning.call_args_list
                if "gpt-5.2" in str(call) and "not a recognized" in str(call)
            ]
            assert len(warning_calls) == 0, "gpt-5.2 should be recognized as valid target model"

        # Test the reverse: alias in restriction should also be recognized
        with patch("utils.model_restrictions.logger") as mock_logger:
            # Set restriction to alias name
            service.restrictions = {ProviderType.OPENAI: {"mini"}}

            # This should NOT generate warnings because mini is known
            service.validate_against_known_models(provider_instances)

            # Should NOT have any warnings about mini being unrecognized
            warning_calls = [
                call
                for call in mock_logger.warning.call_args_list
                if "mini" in str(call) and "not a recognized" in str(call)
            ]
            assert len(warning_calls) == 0, "mini should be recognized as valid alias"

    def test_critical_regression_prevents_policy_bypass(self):
        """CRITICAL REGRESSION TEST: Prevent policy bypass through missing target validation.

        This test ensures that if an admin restricts access to a target model name,
        the restriction is properly enforced and the target is recognized as a valid
        model to restrict.

        The bug: If list_models(respect_restrictions=False, include_aliases=True, lowercase=True, unique=True) doesn't include targets, then validation
        would incorrectly warn that target model names are "not recognized", making
        it appear that target-based restrictions don't work.
        """
        # Test with a made-up restriction scenario
        with patch.dict(os.environ, {"OPENAI_ALLOWED_MODELS": "gpt-5.2,gpt-6-luna"}):
            # Clear cached restriction service
            import utils.model_restrictions

            utils.model_restrictions._restriction_service = None

            service = ModelRestrictionService()
            provider = OpenAIModelProvider(api_key="test-key")

            # These specific target models should be recognized as valid
            all_known = provider.list_models(
                respect_restrictions=False, include_aliases=True, lowercase=True, unique=True
            )
            assert "gpt-5.2" in all_known, "Target model gpt-5.2 should be known"
            assert "gpt-6-luna" in all_known, "Target model gpt-6-luna should be known"

            # Validation should not warn about these being unrecognized
            with patch("utils.model_restrictions.logger") as mock_logger:
                provider_instances = {ProviderType.OPENAI: provider}
                service.validate_against_known_models(provider_instances)

                # Should not warn about our allowed models being unrecognized
                all_warnings = [str(call) for call in mock_logger.warning.call_args_list]
                for warning in all_warnings:
                    assert "gpt-5.2" not in warning or "not a recognized" not in warning
                    assert "gpt-6-luna" not in warning or "not a recognized" not in warning

            # The restriction should actually work
            assert provider.validate_model_name("gpt-5.2")
            assert provider.validate_model_name("gpt-6-luna")
            assert not provider.validate_model_name("gpt-5.2-pro")  # not in allowed list
            assert not provider.validate_model_name("codex")  # not in allowed list
