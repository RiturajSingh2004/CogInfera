"""
CogInfera v2 — Unified LLM Client

Supports:
  1. Gemini API (default, `hydrogen` model via `google-genai`)
  2. Vertex AI (optional when `GCP_ENABLED=true` and `GCP_USE_VERTEX_AI=true`)
  3. OpenRouter (optional fallback via `openai` SDK)
"""

import json
import re
from typing import Any

import config


class LLMClient:
    """Unified multi-provider LLM wrapper for CogInfera."""

    def __init__(
        self,
        provider: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
    ):
        self.provider = (provider or config.LLM_PROVIDER).strip().lower()

        if self.provider == "gemini":
            self.model = model or config.GEMINI_MODEL
            self._init_gemini(api_key=api_key)
        elif self.provider == "openrouter":
            self.model = model or config.LLM_MODEL
            self._init_openrouter(api_key=api_key)
        else:
            raise ValueError(
                f"Unsupported LLM_PROVIDER='{self.provider}'. Use 'gemini' or 'openrouter'."
            )

    def _init_gemini(self, api_key: str | None = None):
        from google import genai

        if config.GCP_ENABLED and config.GCP_USE_VERTEX_AI:
            self.client = genai.Client(
                vertexai=True,
                project=config.GCP_PROJECT_ID,
                location=config.GCP_REGION,
            )
            self.backend_mode = "vertex_ai"
            return

        resolved_key = api_key or config.GEMINI_API_KEY
        if not resolved_key and config.GCP_ENABLED:
            try:
                from gcp.secret_manager import get_secret

                resolved_key = get_secret(config.GCP_SECRET_NAME)
            except Exception:
                resolved_key = None

        if not resolved_key:
            raise ValueError(
                "GEMINI_API_KEY is not set. Add GEMINI_API_KEY=<your-key> to .env "
                "(or enable GCP_USE_VERTEX_AI=true / GCP Secret Manager)."
            )

        self.client = genai.Client(api_key=resolved_key)
        self.backend_mode = "gemini_api"

    def _init_openrouter(self, api_key: str | None = None):
        from openai import OpenAI

        resolved_key = api_key or config.OPENROUTER_API_KEY
        self.client = OpenAI(
            base_url=config.OPENROUTER_BASE_URL,
            api_key=resolved_key,
        )
        self.backend_mode = "openrouter"

    # ── Core chat ───────────────────────────────────────────────────
    def chat(
        self,
        messages: list[dict],
        system_prompt: str | None = None,
        reasoning: bool = True,
        json_mode: bool = False,
    ) -> str:
        """Send messages and return the assistant's text reply."""
        if self.provider == "gemini":
            return self._chat_gemini(
                messages=messages,
                system_prompt=system_prompt,
                json_mode=json_mode,
            )
        return self._chat_openrouter(
            messages=messages,
            system_prompt=system_prompt,
            reasoning=reasoning,
        )

    def _chat_gemini(
        self,
        messages: list[dict],
        system_prompt: str | None = None,
        json_mode: bool = False,
    ) -> str:
        from google.genai import types

        contents: list[types.Content] = []
        sys_parts: list[str] = []
        if system_prompt:
            sys_parts.append(system_prompt)

        for msg in messages:
            role = msg.get("role", "user")
            text = str(msg.get("content", ""))
            if role == "system":
                sys_parts.append(text)
            else:
                gemini_role = "model" if role == "assistant" else "user"
                contents.append(
                    types.Content(
                        role=gemini_role,
                        parts=[types.Part.from_text(text=text)],
                    )
                )

        gen_config_kwargs: dict[str, Any] = {
            "temperature": config.GEMINI_TEMPERATURE,
        }
        if sys_parts:
            gen_config_kwargs["system_instruction"] = "\n\n".join(sys_parts)
        if json_mode:
            gen_config_kwargs["response_mime_type"] = "application/json"

        response = self.client.models.generate_content(
            model=self.model,
            contents=contents,
            config=types.GenerateContentConfig(**gen_config_kwargs),
        )
        return response.text or ""

    def _chat_openrouter(
        self,
        messages: list[dict],
        system_prompt: str | None = None,
        reasoning: bool = True,
    ) -> str:
        full_messages = []
        if system_prompt:
            full_messages.append({"role": "system", "content": system_prompt})
        full_messages.extend(messages)

        extra = {}
        if reasoning and config.LLM_REASONING_ENABLED:
            extra["reasoning"] = {"enabled": True}

        response = self.client.chat.completions.create(
            model=self.model,
            messages=full_messages,
            extra_body=extra if extra else None,
        )
        return response.choices[0].message.content or ""

    # ── JSON-structured output ──────────────────────────────────────
    def chat_json(
        self,
        messages: list[dict],
        system_prompt: str | None = None,
        reasoning: bool = True,
    ) -> dict | list:
        """Chat and parse the reply as JSON.

        Uses native JSON mode on Gemini when available and falls back to
        extracting JSON from markdown code fences if needed.
        """
        raw = self.chat(
            messages,
            system_prompt=system_prompt,
            reasoning=reasoning,
            json_mode=(self.provider == "gemini"),
        )
        return self.parse_json_response(raw)

    @staticmethod
    def parse_json_response(raw: str) -> dict | list:
        """Parse raw LLM output into JSON, tolerating markdown code fences."""
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            pass

        match = re.search(r"```(?:json)?\s*\n?(.*?)```", raw, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1).strip())
            except json.JSONDecodeError:
                pass

        raise ValueError(f"LLM did not return valid JSON.\nRaw response:\n{raw}")
