"""Tests for multi-provider LLMClient (Gemini hydrogen + Vertex AI + OpenRouter)."""

import sys
import types
from unittest.mock import MagicMock

import pytest

import config
from llm_client import LLMClient


def test_parse_json_response_variants():
    assert LLMClient.parse_json_response('{"ok": true}') == {"ok": True}
    fenced = 'Here is the result:\n```json\n{"sub_queries": ["a", "b"]}\n```'
    assert LLMClient.parse_json_response(fenced) == {"sub_queries": ["a", "b"]}

    with pytest.raises(ValueError):
        LLMClient.parse_json_response("not valid json at all")


def test_gemini_client_default_hydrogen_model(monkeypatch):
    fake_response = MagicMock()
    fake_response.text = '{"answer": "ok"}'

    fake_models = MagicMock()
    fake_models.generate_content.return_value = fake_response

    fake_client_instance = MagicMock()
    fake_client_instance.models = fake_models

    fake_genai_mod = types.ModuleType("google.genai")
    fake_genai_mod.Client = MagicMock(return_value=fake_client_instance)

    fake_types_mod = types.ModuleType("google.genai.types")
    fake_types_mod.Content = lambda **kw: kw
    fake_types_mod.Part = MagicMock()
    fake_types_mod.Part.from_text = lambda text: {"text": text}
    fake_types_mod.GenerateContentConfig = lambda **kw: kw
    fake_genai_mod.types = fake_types_mod

    fake_google_mod = types.ModuleType("google")
    fake_google_mod.genai = fake_genai_mod

    monkeypatch.setitem(sys.modules, "google", fake_google_mod)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai_mod)
    monkeypatch.setitem(sys.modules, "google.genai.types", fake_types_mod)
    monkeypatch.setattr(config, "GCP_ENABLED", False)
    monkeypatch.setattr(config, "GEMINI_MODEL", "gemini-4-hydrogen")

    client = LLMClient(provider="gemini", api_key="test-key")
    assert client.model == "gemini-4-hydrogen"
    assert client.backend_mode == "gemini_api"

    out = client.chat_json([{"role": "user", "content": "hi"}], system_prompt="return json")
    assert out == {"answer": "ok"}
    fake_models.generate_content.assert_called_once()
    assert fake_models.generate_content.call_args.kwargs["model"] == "gemini-4-hydrogen"


def test_openrouter_client_fallback(monkeypatch):
    fake_choice = MagicMock()
    fake_choice.message.content = "hello from openrouter"
    fake_resp = MagicMock()
    fake_resp.choices = [fake_choice]

    fake_openai_inst = MagicMock()
    fake_openai_inst.chat.completions.create.return_value = fake_resp

    fake_openai_mod = types.ModuleType("openai")
    fake_openai_mod.OpenAI = MagicMock(return_value=fake_openai_inst)
    monkeypatch.setitem(sys.modules, "openai", fake_openai_mod)

    client = LLMClient(provider="openrouter", api_key="or-key")
    assert client.backend_mode == "openrouter"
    assert client.chat([{"role": "user", "content": "hi"}]) == "hello from openrouter"
