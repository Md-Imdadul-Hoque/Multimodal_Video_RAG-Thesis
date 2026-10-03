"""
rag/embeddings.py - Embedding model configuration.

Sets up the LlamaIndex embedding model. Two modes supported:

  1. LOCAL multimodal (NEW, recommended for image retrieval accuracy)
     Uses JinaCLIP-v2 locally. Text and image embeddings live in the
     same 1024-dim semantic space, jointly trained — fixes the
     cross-modal modality gap that was hurting frame retrieval.
     Enabled by setting USE_LOCAL_EMBEDDINGS=true in .env.

  2. GWDG e5-mistral text + LlamaIndex default CLIP image (original)
     Text-only embedder paired with default CLIP image embedder.
     Two different vector spaces — modality gap reduces accuracy
     for visual-concept queries.
"""

import os
from typing import Any, List, Optional, Union

import streamlit as st
from llama_index.core import Settings

from config import (
    GWDG_AVAILABLE, OPENAI_EMBED_AVAILABLE, GEMINI_AVAILABLE, MISTRAL_AVAILABLE,
    OpenAIClient, OpenAIEmbedding, genai, GeminiEmbedding, MistralAIEmbedding,
)


# ═══════════════════════════════════════════════════════════════════
# Local multimodal embeddings — JinaCLIP-v2
# ═══════════════════════════════════════════════════════════════════
# Text and image vectors come from the same jointly-trained model,
# producing 1024-dim embeddings in a unified semantic space.
# This is the architectural fix for cross-modal retrieval — text
# queries and frame images can finally be compared meaningfully
# via cosine similarity.

def _build_gemini_multimodal_embedding(
    api_key: str,
    model_name: str = "gemini-embedding-2",
    output_dim: int = 3072,
    embed_batch_size: int = 8,
):
    """Build a LlamaIndex MultiModalEmbedding backed by Google's
    gemini-embedding-2 — a *natively multimodal* model that maps BOTH text
    and images into ONE unified vector space. This is the paid, higher-
    accuracy replacement for JinaCLIP-v2.

    Because it subclasses MultiModalEmbedding, the indexer automatically
    uses it for the frame images too (see indexer._get_image_embed_model),
    so audio/OCR text moments AND frame images live in the SAME index —
    the moment-based unified architecture, unchanged.

    Notes on the API:
      * One embedding per call. gemini-embedding-2 AGGREGATES multiple
        inputs into a single vector, so we never batch multiple moments
        into one request — we embed one text (or one image) at a time.
      * At the default 3072 dims the vectors are already L2-normalized.
        Below 3072 (MRL truncation) they are NOT normalized, so we
        normalize ourselves to keep cosine distances correct.
    """
    from llama_index.core.embeddings import MultiModalEmbedding
    from pydantic import PrivateAttr
    from google import genai as _genai
    from google.genai import types as _gtypes
    import math
    import io as _io

    print(f"[Gemini-Embed-2] Using {model_name} @ {output_dim}-dim (paid, multimodal).")
    _client = _genai.Client(api_key=api_key)

    class GeminiMultiModalEmbedding(MultiModalEmbedding):
        """Joint text+image embedder over gemini-embedding-2."""
        _client: Any = PrivateAttr()
        _model: str = PrivateAttr()
        _dim: int = PrivateAttr()
        _types: Any = PrivateAttr()
        _use_prefix: bool = PrivateAttr()

        def __init__(self, client_obj, model_str, dim, batch_size, use_prefix, **kwargs):
            super().__init__(
                model_name=model_str,
                embed_batch_size=batch_size,
                **kwargs,
            )
            self._client = client_obj
            self._model = model_str
            self._dim = dim
            self._types = _gtypes
            self._use_prefix = use_prefix

        # ── rate limiting ────────────────────────────────────
        # Indexing one video is two embedding calls per frame with nothing
        # between them, and llama-index issues them in a plain loop. A
        # 1,371-frame video is 2,742 calls in a burst, which passes
        # whatever per-minute quota the key has and comes back 429
        # RESOURCE_EXHAUSTED. The video is fine, the corpus is fine, and
        # the request simply has to be made again a moment later.
        #
        # The google client already retries internally and gives up while
        # the window is still closed, so the wait has to be longer than
        # anything it does: roughly 4, 8, 16, 32 and 64 seconds.
        def _embed_with_backoff(self, contents, cfg, attempts: int = 6):
            import time as _time
            for attempt in range(attempts):
                try:
                    return self._client.models.embed_content(
                        model=self._model, contents=contents, config=cfg,
                    )
                except Exception as exc:
                    text = str(exc)
                    exhausted = "429" in text or "RESOURCE_EXHAUSTED" in text
                    # A dropped connection or a 5xx is as passing as a rate
                    # limit. Retrying only on 429 meant one "Server
                    # disconnected without sending a response", among the
                    # thousands of calls a long video makes, threw away
                    # that video's whole index.
                    import httpx as _httpx
                    from google.genai import errors as _gerrors
                    transient = isinstance(
                        exc, (_httpx.TransportError, _gerrors.ServerError))
                    if not (exhausted or transient) or attempt == attempts - 1:
                        raise
                    _time.sleep(4 * (2 ** attempt))
            raise RuntimeError("unreachable")

        # ── shared low-level call ────────────────────────────
        def _embed(self, contents) -> List[float]:
            cfg = self._types.EmbedContentConfig(output_dimensionality=self._dim)
            resp = self._embed_with_backoff(contents, cfg)
            vals = list(resp.embeddings[0].values)
            # MRL truncation below 3072 returns un-normalized vectors.
            if self._dim != 3072:
                norm = math.sqrt(sum(v * v for v in vals)) or 1.0
                vals = [v / norm for v in vals]
            return vals

        # ── Text side ────────────────────────────────────────
        def _get_text_embedding(self, text: str) -> List[float]:
            # Document side of an asymmetric retrieval task (optional prefix).
            content = f"title: none | text: {text}" if self._use_prefix else text
            return self._embed(content)

        def _get_text_embeddings(self, texts: List[str]) -> List[List[float]]:
            # IMPORTANT: one call per text — the model aggregates if batched.
            return [self._get_text_embedding(t) for t in texts]

        def _get_query_embedding(self, query: str) -> List[float]:
            content = f"task: search result | query: {query}" if self._use_prefix else query
            return self._embed(content)

        # ── Image side ───────────────────────────────────────
        def _get_image_embedding(self, img_file_path: Union[str, Any]) -> List[float]:
            if isinstance(img_file_path, str):
                with open(img_file_path, "rb") as f:
                    data = f.read()
                mime = "image/png" if img_file_path.lower().endswith(".png") else "image/jpeg"
            else:
                # PIL image → JPEG bytes
                buf = _io.BytesIO()
                img_file_path.convert("RGB").save(buf, format="JPEG", quality=90)
                data = buf.getvalue()
                mime = "image/jpeg"
            part = self._types.Part.from_bytes(data=data, mime_type=mime)
            return self._embed([part])

        # ── Async variants required by the interface ─────────
        async def _aget_text_embedding(self, text: str) -> List[float]:
            return self._get_text_embedding(text)

        async def _aget_query_embedding(self, query: str) -> List[float]:
            return self._get_query_embedding(query)

        async def _aget_image_embedding(self, img_file_path) -> List[float]:
            return self._get_image_embedding(img_file_path)

    use_prefix = os.getenv("GEMINI_TASK_PREFIX", "false").lower() in ("true", "1", "yes")
    return GeminiMultiModalEmbedding(
        _client, model_name, output_dim, embed_batch_size, use_prefix
    )


def _build_jinaclip_embedding(
    model_name: str = "jinaai/jina-clip-v2",
    device: Optional[str] = None,
    embed_batch_size: int = 8,
):
    """Build a LlamaIndex-compatible JinaCLIP-v2 multimodal embedder.

    Lazy imports keep heavy ML dependencies out of the import path
    when running in GWDG-only mode.

    transformers, einops and timm are optional extras and are not in the
    venv. That is deliberate, not an oversight: this branch only runs when
    USE_LOCAL_EMBEDDINGS is true, the only caller wraps it in an
    ImportError handler that reports what to install and falls back, and
    the corpus is indexed at 3072 dimensions by Gemini Embedding 2 while
    JinaCLIP-v2 produces 1024, so switching to it means running reindex.py
    over every video first. Installing the packages without doing that
    would buy a fallback that cannot read the indexes it would fall back
    to.

    A type checker cannot see any of that and flags the import as
    unresolved, so it is marked here rather than silenced project wide.
    """
    from llama_index.core.embeddings import MultiModalEmbedding
    from pydantic import PrivateAttr
    import torch
    from transformers import AutoModel  # type: ignore[import-not-found]
    from PIL import Image as _PILImage

    # Auto-detect device. CUDA if NVIDIA GPU is available; otherwise CPU.
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"[JinaCLIP-v2] Loading model on {device} (first run downloads ~800MB)...")
    _model = AutoModel.from_pretrained(model_name, trust_remote_code=True)
    _model.eval()
    _model.to(device)
    print(f"[JinaCLIP-v2] Ready on {device}.")

    class JinaCLIPv2(MultiModalEmbedding):
        """Joint text+image embedder. Same 1024-dim semantic space."""
        # PrivateAttr is required because MultiModalEmbedding is a Pydantic
        # model and would otherwise reject non-declared attributes.
        _underlying_model: Any = PrivateAttr()
        _device: str = PrivateAttr()

        def __init__(self, model_obj, device_str, batch_size, **kwargs):
            super().__init__(
                model_name=model_name,
                embed_batch_size=batch_size,
                **kwargs,
            )
            self._underlying_model = model_obj
            self._device = device_str

        # ── Text side ────────────────────────────────────────
        def _get_text_embedding(self, text: str) -> List[float]:
            with torch.no_grad():
                vecs = self._underlying_model.encode_text([text])
            v = vecs[0]
            return v.tolist() if hasattr(v, "tolist") else list(v)

        def _get_text_embeddings(self, texts: List[str]) -> List[List[float]]:
            # Batch path — much faster than calling _get_text_embedding in a loop.
            with torch.no_grad():
                vecs = self._underlying_model.encode_text(texts)
            return [v.tolist() if hasattr(v, "tolist") else list(v) for v in vecs]

        def _get_query_embedding(self, query: str) -> List[float]:
            return self._get_text_embedding(query)

        # ── Image side ───────────────────────────────────────
        def _get_image_embedding(self, img_file_path: Union[str, Any]) -> List[float]:
            # img_file_path can be a file path string or already a PIL image.
            if isinstance(img_file_path, str):
                img = _PILImage.open(img_file_path).convert("RGB")
            else:
                img = img_file_path
            with torch.no_grad():
                vecs = self._underlying_model.encode_image([img])
            v = vecs[0]
            return v.tolist() if hasattr(v, "tolist") else list(v)

        # ── Async variants required by the MultiModalEmbedding interface ──
        async def _aget_text_embedding(self, text: str) -> List[float]:
            return self._get_text_embedding(text)

        async def _aget_query_embedding(self, query: str) -> List[float]:
            return self._get_query_embedding(query)

        async def _aget_image_embedding(self, img_file_path) -> List[float]:
            return self._get_image_embedding(img_file_path)

    return JinaCLIPv2(_model, device, embed_batch_size)


# ═══════════════════════════════════════════════════════════════════
# Legacy: GWDG text embedding wrapper
# ═══════════════════════════════════════════════════════════════════
class GWDGEmbedding:
    """Lightweight wrapper around the GWDG /v1/embeddings endpoint.
    Used only when `llama-index-embeddings-openai` is unavailable."""

    def __init__(self, api_key: str, base_url: str, model: str = "e5-mistral-7b-instruct"):
        from llama_index.core.embeddings import BaseEmbedding

        class _Inner(BaseEmbedding):
            def __init__(self, api_key, base_url, model):
                super().__init__(model_name=model)
                self._client = OpenAIClient(api_key=api_key, base_url=base_url)
                self._model = model

            def _get_query_embedding(self, query: str):
                resp = self._client.embeddings.create(
                    input=query, model=self._model, encoding_format="float"
                )
                return resp.data[0].embedding

            def _get_text_embedding(self, text: str):
                return self._get_query_embedding(text)

            async def _aget_query_embedding(self, query: str):
                return self._get_query_embedding(query)

            async def _aget_text_embedding(self, text: str):
                return self._get_text_embedding(text)

        self._inner = _Inner(api_key, base_url, model)

    def get(self):
        return self._inner


# ═══════════════════════════════════════════════════════════════════
# Main setup function
# ═══════════════════════════════════════════════════════════════════
def setup_embedding_model() -> tuple:
    """Detect API keys and the USE_LOCAL_EMBEDDINGS flag, then configure
    the global LlamaIndex embedding model.

    Returns:
        (provider_name, gwdg_client_or_None)

    The GWDG client is returned even when using local embeddings, because
    chat/vision LLM calls (rerank, answer generation) still go through GWDG.
    """
    gwdg_key = os.getenv("GWDG_API_KEY") or os.getenv("SAIA_API_KEY")
    gwdg_url = os.getenv("GWDG_BASE_URL", "https://chat-ai.academiccloud.de/v1")
    gemini_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    mistral_key = os.getenv("MISTRAL_API_KEY")

    # Allow forcing local mode via .env. Read once here.
    use_local = os.getenv("USE_LOCAL_EMBEDDINGS", "false").lower() in ("true", "1", "yes")

    # GWDG client is needed for LLM calls regardless of embedding mode
    gwdg_client = None
    if gwdg_key and GWDG_AVAILABLE:
        gwdg_client = OpenAIClient(api_key=gwdg_key, base_url=gwdg_url)

    embedding_provider = os.getenv("EMBEDDING_PROVIDER", "").lower()

    # ── PRIMARY (paid, recommended): Gemini Embedding 2 multimodal ────
    # Natively multimodal — text + frame images in ONE unified space.
    # The moment-based architecture is unchanged; this just swaps the
    # embedder for a stronger, paid one.
    if embedding_provider == "gemini":
        if gemini_key:
            try:
                model_id = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-2")
                out_dim = int(os.getenv("GEMINI_EMBED_DIM", "3072"))
                embedder = _build_gemini_multimodal_embedding(
                    api_key=gemini_key,
                    model_name=model_id,
                    output_dim=out_dim,
                )
                Settings.embed_model = embedder
                # Deliberately silent. This used to pin a green banner to the
                # sidebar naming the model and its dimension count, which a
                # study participant sees before anything else and which tells
                # them nothing they can act on. Which backend is in use is
                # reported in Settings, where someone looking for it will go.
                return "gemini-embed-2", gwdg_client
            except ImportError as e:
                st.sidebar.error(
                    f"❌ google-genai not installed: {e}\n\n"
                    "Install: pip install google-genai\n\nFalling back."
                )
            except Exception as e:
                st.sidebar.error(
                    f"❌ Could not init Gemini Embedding 2: {e}\n\nFalling back."
                )
        else:
            st.sidebar.error(
                "❌ EMBEDDING_PROVIDER=gemini but GOOGLE_API_KEY/GEMINI_API_KEY "
                "missing or google-genai unavailable. Falling back."
            )

    # ── Local JinaCLIP-v2 multimodal ─────────────────────────────────
    if use_local:
        try:
            embedder = _build_jinaclip_embedding()
            Settings.embed_model = embedder
            return "jinaclip-v2-local", gwdg_client
        except ImportError as e:
            st.sidebar.error(
                f"❌ Local embedding dependencies missing: {e}\n\n"
                "Install: pip install torch transformers einops timm pillow\n\n"
                "Falling back to GWDG e5-mistral."
            )
        except Exception as e:
            st.sidebar.error(
                f"❌ Could not load JinaCLIP-v2: {e}\n\n"
                "Falling back to GWDG e5-mistral."
            )

    # ── FALLBACK 1: GWDG e5-mistral (original setup) ─────────────────
    if gwdg_key and GWDG_AVAILABLE:
        if OPENAI_EMBED_AVAILABLE:
            Settings.embed_model = OpenAIEmbedding(
                model_name="e5-mistral-7b-instruct",
                api_key=gwdg_key,
                api_base=gwdg_url,
            )
        else:
            Settings.embed_model = GWDGEmbedding(gwdg_key, gwdg_url).get()
        return "gwdg", gwdg_client

    # ── FALLBACK 2: Gemini ───────────────────────────────────────────
    if gemini_key and GEMINI_AVAILABLE:
        genai.configure(api_key=gemini_key)
        Settings.embed_model = GeminiEmbedding(
            model_name="models/text-embedding-004", api_key=gemini_key,
        )
        return "gemini", None

    # ── FALLBACK 3: Mistral ──────────────────────────────────────────
    if mistral_key and MISTRAL_AVAILABLE:
        Settings.embed_model = MistralAIEmbedding("mistral-embed", api_key=mistral_key)
        st.sidebar.warning("⚠️ Using Mistral (limited rate limits)")
        return "mistral", None

    st.error("❌ No embedding option available. Set GWDG_API_KEY in .env or USE_LOCAL_EMBEDDINGS=true.")
    return None, None
