"""
rag/generator.py - AI response generation.

Routes the assembled prompt + retrieved frame images to the
correct LLM backend (GWDG SAIA, Gemini, or Mistral) and returns
the generated answer.
"""

import json
import os
from typing import List

import streamlit as st
from PIL import Image

from rag.image_payload import VISION_MAX_SIDE, image_data_url
from utils.rate_limiter import APIRateLimiter


class ResponseGenerator:
    """Generate answers from retrieved context using a multimodal LLM."""

    def __init__(self, rate_limiter: APIRateLimiter):
        self.rate_limiter = rate_limiter

        # Provider state (set by the UI via setters)
        self.llm_provider: str = "gwdg"
        self.gwdg_client = None
        # ── Recommended GWDG stack (May 2026, verified API names) ──
        # Vision/Generation: InternVL 3.5 30B A3B (fast, non-reasoning,
        # reliable for multi-image — does NOT return empty like qwen3.6).
        # Text re-ranking:   Llama 3.3 70B Instruct (reliable, 128K context)
        self.gwdg_vision_model: str = "internvl3.5-30b-a3b"
        self.gwdg_chat_model: str = "llama-3.3-70b-instruct"
        # ── OpenAI direct (paid, optional — fast + reliable generation) ──
        # Set self.openai_client from the UI when OPENAI_API_KEY is present.
        # gpt-5.4 is OpenAI's recommended production workhorse (1M context,
        # multimodal). gpt-5.4-mini is a cheaper text option.
        self.openai_client = None
        self.openai_vision_model: str = "gpt-5.4"
        self.openai_chat_model: str = "gpt-5.4-mini"
        # Conservative sampling that works for both standard vision models
        # (InternVL, Gemma) and reasoning ones (Qwen 3.6, GLM).
        # Override per-model if you switch to one with different recommendations.
        self.vision_temperature: float = 0.3
        self.vision_top_p: float = 0.9

    # ── Public API ───────────────────────────────────────────
    def generate(
        self,
        query_str: str,
        custom_prompt: str,
        context_texts: List[str],
        image_paths: List[str],
        video_metadata: dict,
    ) -> str:
        """Build the final prompt, call the LLM, and return the answer."""
        try:
            context_str = "\n".join(context_texts)
            metadata_str = json.dumps(video_metadata)

            formatted_prompt = custom_prompt.format(
                context_str=context_str,
                query_str=query_str,
                metadata_str=metadata_str,
            )

            if self.llm_provider == "openai":
                return self._generate_with_openai(formatted_prompt, image_paths)
            elif self.llm_provider == "gwdg":
                return self._generate_with_gwdg(formatted_prompt, image_paths)
            elif self.llm_provider == "gemini":
                return self._generate_with_gemini(formatted_prompt, image_paths)
            else:
                return self._generate_with_mistral(formatted_prompt, image_paths)

        except Exception as e:
            st.error(f"Response error: {e}")
            return f"Error: {e}"

    # ── GWDG SAIA ────────────────────────────────────────────
    def _generate_with_gwdg(self, prompt: str, img_paths: List[str]) -> str:
        if not self.gwdg_client:
            return "GWDG client not initialised. Check your API key."

        try:
            content: list = [{"type": "text", "text": prompt}]
            has_images = False

            for img_path in img_paths[:5]:
                if os.path.exists(img_path):
                    url = image_data_url(img_path)
                    if not url:
                        continue
                    content.append({
                        "type": "image_url",
                        "image_url": {"url": url},
                    })
                    has_images = True

            model = self.gwdg_vision_model if has_images else self.gwdg_chat_model
            # Use GWDG-recommended sampling per model family
            if has_images:
                temperature = self.vision_temperature
                top_p = self.vision_top_p
            else:
                temperature = 0.3
                top_p = 0.9

            def make_request():
                resp = self.gwdg_client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": content}],
                    temperature=temperature,
                    top_p=top_p,
                    max_tokens=4096,
                )
                msg = resp.choices[0].message
                # Some reasoning-style models (Qwen 3.6, DeepSeek R1, GLM)
                # may return content as None and put output in reasoning_content
                # if max_tokens is exhausted before the visible answer.
                text = getattr(msg, "content", None)
                if not text:
                    reasoning = getattr(msg, "reasoning_content", None)
                    if reasoning:
                        text = reasoning
                    else:
                        text = (
                            "The model returned an empty response "
                            f"(finish_reason={resp.choices[0].finish_reason}). "
                            "Try increasing max_tokens or switching to a different model."
                        )
                return text

            return self.rate_limiter.call_with_retry(make_request)

        except Exception as e:
            st.error(f"GWDG SAIA error: {e}")
            return f"Error with GWDG SAIA: {e}"

    # ── OpenAI direct (paid, fast, reliable) ─────────────────
    def _generate_with_openai(self, prompt: str, img_paths: List[str]) -> str:
        """Generate using OpenAI's API directly.

        Why this exists: the free GWDG vision models (esp. qwen3.6) often
        return empty answers (finish_reason='length') on multi-image
        prompts, and are slow. OpenAI's GPT-5.x models are fast and don't
        exhibit the empty-response problem.

        Embeddings stay on whatever you've configured (e.g. JinaCLIP-v2) —
        this only changes the answer-generation step.
        """
        if not self.openai_client:
            return ("OpenAI client not initialised. Set OPENAI_API_KEY in your "
                    ".env and restart.")

        try:
            content: list = [{"type": "text", "text": prompt}]
            has_images = False
            for img_path in img_paths[:5]:
                if os.path.exists(img_path):
                    url = image_data_url(img_path)
                    if not url:
                        continue
                    content.append({
                        "type": "image_url",
                        "image_url": {"url": url},
                    })
                    has_images = True

            model = self.openai_vision_model if has_images else self.openai_chat_model

            def make_request():
                return self._openai_create(model, content, max_out=4096)

            return self.rate_limiter.call_with_retry(make_request)

        except Exception as e:
            st.error(f"OpenAI error: {e}")
            return f"Error with OpenAI: {e}"

    def _openai_create(self, model: str, content: list, max_out: int = 4096) -> str:
        """Call OpenAI chat completions, adapting to model parameter quirks.

        GPT-5.x / o-series models use `max_completion_tokens` and only accept
        the default temperature, while older models (gpt-4o) use `max_tokens`.
        We try the modern signature first and fall back if the API rejects it.
        """
        messages = [{"role": "user", "content": content}]

        # Attempt 1 — modern params (no custom temperature, max_completion_tokens)
        try:
            resp = self.openai_client.chat.completions.create(
                model=model,
                messages=messages,
                max_completion_tokens=max_out,
            )
        except Exception as e:
            err = str(e).lower()
            # Older models reject max_completion_tokens; retry with max_tokens.
            if ("max_completion_tokens" in err or "max_tokens" in err
                    or "unsupported" in err or "unexpected" in err):
                resp = self.openai_client.chat.completions.create(
                    model=model,
                    messages=messages,
                    max_tokens=max_out,
                )
            else:
                raise

        msg = resp.choices[0].message
        text = getattr(msg, "content", None)
        if not text:
            text = getattr(msg, "reasoning_content", None)
        if not text:
            return ("The model returned an empty response "
                    f"(finish_reason={resp.choices[0].finish_reason}).")
        return text

    # ── Google Gemini ────────────────────────────────────────
    def _generate_with_gemini(self, prompt: str, img_paths: List[str]) -> str:
        try:
            import google.generativeai as genai
            model = genai.GenerativeModel("gemini-2.0-flash")
            content = [prompt]
            for img_path in img_paths[:5]:
                if os.path.exists(img_path):
                    # Gemini takes a PIL image directly, so it is downscaled
                    # here rather than through the shared data URL encoder.
                    with Image.open(img_path) as im:
                        im = im.convert("RGB")
                        im.thumbnail((VISION_MAX_SIDE, VISION_MAX_SIDE),
                                     Image.LANCZOS)
                        content.append(im.copy())

            def make_request():
                return model.generate_content(content).text

            return self.rate_limiter.call_with_retry(make_request)

        except Exception as e:
            st.error(f"Gemini error: {e}")
            return f"Error with Gemini: {e}"

    # ── Mistral ──────────────────────────────────────────────
    def _generate_with_mistral(self, prompt: str, img_paths: List[str]) -> str:
        try:
            from llama_index.core.base.llms.types import (
                ChatMessage, ImageBlock, MessageRole, TextBlock,
            )
            from config import MistralAIMultiModal

            blocks = [TextBlock(text=prompt)]
            for img_path in img_paths[:5]:
                if os.path.exists(img_path):
                    url = image_data_url(img_path)
                    if url:
                        blocks.append(ImageBlock(url=url))

            message = ChatMessage(role=MessageRole.USER, blocks=blocks)

            def make_request():
                llm = MistralAIMultiModal(model="pixtral-12b-2409")
                return llm.chat([message]).message.content

            return self.rate_limiter.call_with_retry(make_request)

        except Exception as e:
            st.error(f"Mistral error: {e}")
            return f"Error with Mistral: {e}"
