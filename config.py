"""
config.py - Central configuration and dependency detection.

All environment variables, API keys, and optional dependency
availability flags are managed here so every other module can
simply import what it needs:

    from config import GWDG_AVAILABLE, CHROMA_AVAILABLE, OCR_ENGINE
"""

import os
from dotenv import load_dotenv

# ── Load .env ────────────────────────────────────────────────
load_dotenv()

# ── GWDG SAIA (primary - free academic API) ──────────────────
GWDG_AVAILABLE = False
OpenAIClient = None
try:
    from openai import OpenAI as _OpenAIClient
    OpenAIClient = _OpenAIClient
    GWDG_AVAILABLE = True
except ImportError:
    pass

# ── OpenAI Embeddings via LlamaIndex ─────────────────────────
OPENAI_EMBED_AVAILABLE = False
OpenAIEmbedding = None
try:
    from llama_index.embeddings.openai import OpenAIEmbedding as _OAIEmbed
    OpenAIEmbedding = _OAIEmbed
    OPENAI_EMBED_AVAILABLE = True
except ImportError:
    pass

# ── Google Gemini ────────────────────────────────────────────
GEMINI_AVAILABLE = False
genai = None
GeminiEmbedding = None
try:
    import google.generativeai as _genai
    from llama_index.embeddings.gemini import GeminiEmbedding as _GE
    genai = _genai
    GeminiEmbedding = _GE
    GEMINI_AVAILABLE = True
except ImportError:
    pass

# ── Mistral ──────────────────────────────────────────────────
MISTRAL_AVAILABLE = False
MistralAIEmbedding = None
MistralAIMultiModal = None
try:
    from llama_index.embeddings.mistralai import MistralAIEmbedding as _ME
    from llama_index.multi_modal_llms.mistralai import MistralAIMultiModal as _MM
    MistralAIEmbedding = _ME
    MistralAIMultiModal = _MM
    MISTRAL_AVAILABLE = True
except ImportError:
    pass

# ── CLIP Image Embeddings ────────────────────────────────────
CLIP_AVAILABLE = False
try:
    from llama_index.embeddings.clip import ClipEmbedding
    CLIP_AVAILABLE = True
except ImportError:
    pass

# ── OCR Engines ──────────────────────────────────────────────
OCR_ENGINE = None

try:
    import easyocr  # noqa: F401
    OCR_ENGINE = "easyocr"
except ImportError:
    pass

if OCR_ENGINE is None:
    try:
        import pytesseract  # noqa: F401
        OCR_ENGINE = "tesseract"
    except ImportError:
        pass

if OCR_ENGINE is None:
    try:
        from paddleocr import PaddleOCR  # noqa: F401
        OCR_ENGINE = "paddleocr"
    except ImportError:
        pass

# ── Vector Stores ────────────────────────────────────────────
CHROMA_AVAILABLE = False
chromadb = None
ChromaVectorStore = None
try:
    import chromadb as _chromadb
    from llama_index.vector_stores.chroma import ChromaVectorStore as _CVS
    chromadb = _chromadb
    ChromaVectorStore = _CVS
    CHROMA_AVAILABLE = True
except ImportError:
    pass

FAISS_AVAILABLE = False
faiss = None
FaissVectorStore = None
try:
    import faiss as _faiss
    from llama_index.vector_stores.faiss import FaissVectorStore as _FVS
    faiss = _faiss
    FaissVectorStore = _FVS
    FAISS_AVAILABLE = True
except ImportError:
    pass
