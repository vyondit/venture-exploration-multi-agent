"""Unit tests for the configurable live OpenAI-compatible HTTP client (without live API calls)."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import sys
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from venture_explorer.context import load_case
from venture_explorer.llm import LLMConfigurationError, OpenAICompatibleClient

REPO_ROOT = Path(__file__).resolve().parents[1]
CASES_DIR = REPO_ROOT / "data" / "cases"


class _FakeHTTPResponse:
    def __init__(self, body: dict) -> None:
        self._raw = json.dumps(body).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


class TestLiveClientUnit(unittest.TestCase):
    def test_missing_api_key_raises_clear_configuration_error(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(LLMConfigurationError) as ctx:
                OpenAICompatibleClient()
            self.assertIn("VENTURE_LLM_API_KEY", str(ctx.exception))

    def test_request_payload_and_response_parsing_with_mocked_urlopen(self) -> None:
        captured: dict[str, object] = {}

        def fake_urlopen(req, timeout=45):
            captured["url"] = req.full_url
            captured["auth"] = req.get_header("Authorization")
            captured["payload"] = json.loads(req.data.decode("utf-8"))
            captured["timeout"] = timeout
            return _FakeHTTPResponse(
                {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps({"hypotheses": [{"id": "H1", "statement": "Test"}]})
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 45},
                }
            )

        context = load_case(
            CASES_DIR / "case_01_balanced_pilot",
            run_id="unit_live_test",
            execution_mode="live",
            provider="openai-compatible",
            model="test-model",
        )
        client = OpenAICompatibleClient(
            api_key="dummy-unit-test-key",
            base_url="https://example.invalid/v1",
            model="test-model",
            timeout_s=12.0,
        )

        with mock.patch("venture_explorer.llm.urllib_request.urlopen", side_effect=fake_urlopen):
            resp = client.generate_json(
                step_name="analyst",
                system_prompt="sys",
                user_prompt="usr",
                context=context,
            )

        self.assertEqual(resp.mode, "live")
        self.assertEqual(resp.model, "test-model")
        self.assertEqual(captured["url"], "https://example.invalid/v1/chat/completions")
        self.assertEqual(captured["auth"], "Bearer dummy-unit-test-key")
        self.assertEqual(captured["payload"]["temperature"], 0.2)
        self.assertEqual(resp.data["hypotheses"][0]["id"], "H1")
        self.assertEqual(resp.usage, {"prompt_tokens": 120, "completion_tokens": 45})

    def test_gpt_6_luna_omits_temperature_parameter_with_mocked_urlopen(self) -> None:
        context = load_case(
            CASES_DIR / "case_01_balanced_pilot",
            run_id="unit_live_luna_test",
            execution_mode="live",
            provider="openai-compatible",
            model="gpt-6-luna",
        )

        for model_name in ("gpt-6-luna", "GPT-6-Luna", "openai/gpt-6-luna", "gpt-6-luna-2026-12-01"):
            with self.subTest(model=model_name):
                captured: dict[str, object] = {}

                def fake_urlopen(req, timeout=45):
                    captured["payload"] = json.loads(req.data.decode("utf-8"))
                    return _FakeHTTPResponse(
                        {
                            "choices": [
                                {
                                    "message": {
                                        "content": json.dumps({"hypotheses": [{"id": "H1", "statement": "Luna Test"}]})
                                    }
                                }
                            ],
                            "usage": {"prompt_tokens": 90, "completion_tokens": 30},
                        }
                    )

                client = OpenAICompatibleClient(
                    api_key="dummy-unit-test-key",
                    base_url="https://api.openai.com/v1",
                    model=model_name,
                    timeout_s=15.0,
                )

                with mock.patch("venture_explorer.llm.urllib_request.urlopen", side_effect=fake_urlopen):
                    resp = client.generate_json(
                        step_name="analyst",
                        system_prompt="sys",
                        user_prompt="usr",
                        context=context,
                    )

                payload = captured["payload"]
                self.assertIsInstance(payload, dict)
                self.assertNotIn("temperature", payload)
                self.assertEqual(payload["model"], model_name)
                self.assertEqual(payload["response_format"], {"type": "json_object"})
                self.assertEqual(resp.data["hypotheses"][0]["id"], "H1")

    def test_other_models_and_providers_keep_default_temperature(self) -> None:
        context = load_case(
            CASES_DIR / "case_01_balanced_pilot",
            run_id="unit_live_other_models_test",
            execution_mode="live",
            provider="openai-compatible",
            model="gpt-4o-mini",
        )

        cases = [
            ("https://api.openai.com/v1", "gpt-4o-mini"),
            ("https://custom-provider.invalid/v1", "llama-3.3-70b"),
        ]
        for base_url, model_name in cases:
            with self.subTest(base_url=base_url, model=model_name):
                captured: dict[str, object] = {}

                def fake_urlopen(req, timeout=45):
                    captured["payload"] = json.loads(req.data.decode("utf-8"))
                    return _FakeHTTPResponse(
                        {
                            "choices": [
                                {
                                    "message": {
                                        "content": json.dumps({"hypotheses": []})
                                    }
                                }
                            ]
                        }
                    )

                client = OpenAICompatibleClient(
                    api_key="dummy-unit-test-key",
                    base_url=base_url,
                    model=model_name,
                )

                with mock.patch("venture_explorer.llm.urllib_request.urlopen", side_effect=fake_urlopen):
                    client.generate_json(
                        step_name="analyst",
                        system_prompt="sys",
                        user_prompt="usr",
                        context=context,
                    )

                payload = captured["payload"]
                self.assertIsInstance(payload, dict)
                self.assertEqual(payload["temperature"], 0.2)


if __name__ == "__main__":
    unittest.main()
