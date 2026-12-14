from __future__ import annotations

import json
import os
import time
from typing import Type, TypeVar

from google import genai
from google.genai import types
from groq import Groq
from pydantic import BaseModel

from engine.config import GEMINI_FREE_MODELS, GROQ_JSON_MODELS

T = TypeVar("T", bound=BaseModel)


def strip_json_fences(raw: str) -> str:
    txt = (raw or "").strip()
    if txt.startswith("```"):
        txt = txt.split("\n", 1)[-1]
        if txt.endswith("```"):
            txt = txt.rsplit("```", 1)[0]
    txt = txt.strip()
    start = txt.find("{")
    end = txt.rfind("}")
    if start != -1 and end != -1 and end > start:
        return txt[start : end + 1]
    return txt


def call_structured_llm(prompt: str, schema_cls: Type[T], temperature: float = 0.7) -> T:
    prefer_gemini = os.getenv("PREFER_GEMINI", "").strip().lower() in {"1", "true", "yes"}
    gemini_key = os.getenv("GEMINI_API_KEY")
    if gemini_key and prefer_gemini:
        client = genai.Client(api_key=gemini_key)
        for attempt in range(2):
            for model_id in GEMINI_FREE_MODELS:
                try:
                    resp = client.models.generate_content(
                        model=model_id,
                        contents=prompt,
                        config=types.GenerateContentConfig(
                            response_mime_type="application/json",
                            response_schema=schema_cls,
                            temperature=temperature,
                        ),
                    )
                    return schema_cls.model_validate_json(strip_json_fences(resp.text))
                except Exception as exc:
                    print(f"[LLM] Gemini {model_id} failed: {exc}")
            if attempt == 0:
                time.sleep(3)

    groq_key = os.environ["GROQ_API_KEY"]
    groq_client = Groq(api_key=groq_key)
    schema_json = json.dumps(schema_cls.model_json_schema())
    groq_prompt = (
        f"{prompt}\n\n"
        f"Output strictly a single valid JSON object matching this JSON Schema (no markdown, no extra text):\n"
        f"{schema_json}"
    )

    last_err: Exception | None = None
    for model_id in GROQ_JSON_MODELS:
        for use_json_mode in (True, False):
            try:
                kwargs = {
                    "model": model_id,
                    "messages": [{"role": "user", "content": groq_prompt}],
                    "temperature": temperature,
                    "reasoning_effort": "low",
                    "max_completion_tokens": 6000,
                }
                if use_json_mode:
                    kwargs["response_format"] = {"type": "json_object"}
                chat = groq_client.chat.completions.create(**kwargs)
                raw = chat.choices[0].message.content
                if not raw:
                    raise ValueError("Empty content returned by Groq")
                return schema_cls.model_validate_json(strip_json_fences(raw))
            except Exception as exc:
                last_err = exc
                print(f"[LLM] Groq {model_id} (json_mode={use_json_mode}) failed: {exc}")
    assert last_err is not None
    raise last_err
