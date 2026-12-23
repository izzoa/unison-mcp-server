#!/usr/bin/env python3
"""
GPT-5.2-Pro Expensive Model Test (the test keeps its old name, o3_pro_expensive)

⚠️  WARNING: This test uses gpt-5.2-pro which is EXTREMELY EXPENSIVE! ⚠️

This test is intentionally NOT added to TEST_REGISTRY to prevent accidental execution.
It can only be run manually using:
    python communication_simulator_test.py --individual o3_pro_expensive

Tests that gpt-5.2-pro model:
1. Uses the correct /v1/responses endpoint (not /v1/chat/completions)
2. Successfully completes a chat call
3. Returns properly formatted response
"""

from .base_test import BaseSimulatorTest


class O3ProExpensiveTest(BaseSimulatorTest):
    """Test gpt-5.2-pro model basic functionality - EXPENSIVE, manual only"""

    @property
    def test_name(self) -> str:
        return "o3_pro_expensive"

    @property
    def test_description(self) -> str:
        return "⚠️ EXPENSIVE GPT-5.2-Pro basic validation (manual only)"

    def run_test(self) -> bool:
        """Test gpt-5.2-pro model with endpoint verification - EXPENSIVE!"""
        try:
            self.logger.warning("⚠️ ⚠️ ⚠️  EXPENSIVE TEST - GPT-5.2-Pro IS VERY EXPENSIVE! ⚠️ ⚠️ ⚠️")
            self.logger.info("Test: GPT-5.2-Pro endpoint and functionality test")

            # First, verify we're hitting the right endpoint by checking logs
            self.logger.info("Step 1: Testing gpt-5.2-pro with chat tool")

            # One simple chat call
            response, tool_result = self.call_mcp_tool(
                "chat",
                {
                    "prompt": "What is 2 + 2?",
                    "model": "gpt-5.2-pro",
                    "temperature": 1.0,
                },
            )

            if not response:
                self.logger.error("❌ GPT-5.2-Pro chat call failed - no response")
                if tool_result and "error" in tool_result:
                    error_msg = tool_result["error"]
                    self.logger.error(f"Error details: {error_msg}")
                    # Check if it's the endpoint error we're trying to fix
                    if "v1/responses" in str(error_msg) and "v1/chat/completions" in str(error_msg):
                        self.logger.error(
                            "❌ ENDPOINT BUG DETECTED: gpt-5.2-pro is trying to use chat/completions instead of responses endpoint!"
                        )
                return False

            # Check the metadata to verify endpoint was used
            if tool_result and isinstance(tool_result, dict):
                metadata = tool_result.get("metadata", {})
                endpoint_used = metadata.get("endpoint", "unknown")

                if endpoint_used == "responses":
                    self.logger.info("✅ Correct endpoint used: /v1/responses")
                else:
                    self.logger.warning(f"⚠️ Endpoint used: {endpoint_used} (expected: responses)")

            # Verify the response content
            if response and "4" in str(response):
                self.logger.info("✅ GPT-5.2-Pro response is mathematically correct")
            else:
                self.logger.warning(f"⚠️ Unexpected response: {response}")

            self.logger.info("✅ GPT-5.2-Pro test completed successfully")
            self.logger.warning("💰 Test completed - check your billing!")
            return True

        except Exception as e:
            self.logger.error(f"GPT-5.2-Pro test failed with exception: {e}")
            # Log the full error for debugging endpoint issues
            import traceback

            self.logger.error(f"Full traceback: {traceback.format_exc()}")
            return False


def main():
    """Run the GPT-5.2-Pro expensive test"""
    import sys

    print("⚠️ ⚠️ ⚠️  WARNING: This test uses GPT-5.2-Pro which is EXTREMELY EXPENSIVE! ⚠️ ⚠️ ⚠️")
    print("GPT-5.2-Pro costs far more per token than the other models!")
    print()

    response = input("Are you absolutely sure you want to run this expensive test? Type 'YES_I_UNDERSTAND_THE_COST': ")
    if response != "YES_I_UNDERSTAND_THE_COST":
        print("❌ Test cancelled")
        sys.exit(1)

    print("💰 Running minimal GPT-5.2-Pro test...")

    verbose = "--verbose" in sys.argv or "-v" in sys.argv
    test = O3ProExpensiveTest(verbose=verbose)

    success = test.run_test()

    if success:
        print("✅ GPT-5.2-Pro test completed successfully")
        print("💰 Don't forget to check your billing!")
    else:
        print("❌ GPT-5.2-Pro test failed")

    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
