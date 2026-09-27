"""
rag/indexer.py - Multimodal vector index creation, saving, and loading.

Builds a LlamaIndex MultiModalVectorStoreIndex from:
  - Text documents (OCR content per frame + audio transcription)
  - Image documents (extracted frame images)
Stores vectors in ChromaDB or FAISS.
Supports persisting and loading indices for demo mode.
"""

import os
import streamlit as st

from llama_index.core import StorageContext, Document, Settings, load_index_from_storage
from llama_index.core.indices import MultiModalVectorStoreIndex
from llama_index.core.schema import ImageDocument

from config import (
    CHROMA_AVAILABLE, FAISS_AVAILABLE,
    chromadb, ChromaVectorStore, faiss, FaissVectorStore,
)


def _get_image_embed_model():
    """If the configured embed model is multimodal (e.g. JinaCLIP-v2),
    return it so MultiModalVectorStoreIndex can use the SAME model for
    image embeddings — keeping text and images in one semantic space.

    Returns None when the embed model is text-only (e.g. e5-mistral),
    in which case LlamaIndex falls back to its default CLIP for images
    and the modality gap remains.
    """
    try:
        from llama_index.core.embeddings import MultiModalEmbedding
        if isinstance(Settings.embed_model, MultiModalEmbedding):
            return Settings.embed_model
    except Exception:
        pass
    return None


def detect_available_vector_stores() -> list:
    stores = []
    if CHROMA_AVAILABLE:
        stores.append("chroma")
    if FAISS_AVAILABLE:
        stores.append("faiss")
    return stores


def _find_nearest_frame(timestamp_sec: float, frame_metadata: list) -> dict:
    """Find the frame closest to a given timestamp."""
    if not frame_metadata:
        return None
    nearest = min(frame_metadata, key=lambda m: abs(m["timestamp_sec"] - timestamp_sec))
    return nearest


# ───────────────────────────────────────────────────────────────
# Phase 2: Moment-based retrieval
# Each frame is bundled with its OCR text AND any audio segments
# whose midpoint falls within a temporal window (default ±8s) into
# a SINGLE "moment" Document. Image documents share the same
# frame_number metadata so the retriever can consolidate.
# ───────────────────────────────────────────────────────────────
AUDIO_WINDOW_SEC = 8.0  # ±N seconds of spoken context per moment


def _collect_nearby_audio(
    spans: list,
    transcription_segments: list,
    window_sec: float = AUDIO_WINDOW_SEC,
) -> str:
    """Return the concatenated text of audio segments whose midpoint
    falls within ±window_sec of ANY on-screen span [start, end].

    Spans come from the deduplicating frame extractor: a frame that
    stayed on screen (or reappeared later) has spans covering every
    interval it was visible, so all speech over that content lands in
    this one moment instead of being lost with the duplicate frames.
    """
    if not transcription_segments or not spans:
        return ""
    parts = []
    for seg in transcription_segments:
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        try:
            seg_mid = (float(seg["start"]) + float(seg["end"])) / 2.0
        except (KeyError, TypeError, ValueError):
            continue
        for start, end in spans:
            if (start - window_sec) <= seg_mid <= (end + window_sec):
                parts.append(text)
                break
    return " ".join(parts)


def _build_documents(frame_metadata, transcription, transcription_segments=None):
    """Build moment-based LlamaIndex documents.

    Each frame produces ONE moment Document containing:
      - Frame number + timestamp
      - On-screen OCR text (if any)
      - Audio transcript spoken within ±AUDIO_WINDOW_SEC of the frame

    Plus one ImageDocument per frame, sharing the same frame_number
    metadata so the retriever can consolidate text and image hits.

    Why this matters: with the old design, image vector retrieval
    could surface a visually similar frame that had nothing to do
    with the spoken answer. With moments, a query that matches the
    spoken transcript pulls the *frame that was on screen at that
    moment* — not a random visually similar frame elsewhere.
    """
    documents = []
    segs = transcription_segments or []

    # ── Moment documents (one per frame, with windowed audio) ──
    for meta in frame_metadata:
        frame_num = meta["frame_number"]
        frame_time = meta["timestamp_sec"]
        ocr_text = meta.get("ocr_text", "") if meta.get("has_text") else ""
        # Old persisted metadata (pre-dedup) has no spans → fall back to
        # a point span at the frame's timestamp (original ±window logic).
        spans = meta.get("spans") or [[frame_time, frame_time]]
        nearby_audio = _collect_nearby_audio(spans, segs)

        # Compose the moment text. Both modalities share one Document so
        # the embedding sees the joint context — this is the core of
        # moment-based retrieval.
        parts = [
            f"Video moment - Frame {frame_num} at {meta['timestamp_str']} "
            f"({frame_time:.1f}s)"
        ]
        if spans[-1][1] > frame_time:
            parts[0] += f", on screen until {spans[-1][1]:.1f}s"
        if ocr_text:
            parts.append(f"On-screen text:\n{ocr_text}")
        if nearby_audio:
            parts.append(f"Spoken at this moment:\n{nearby_audio}")

        documents.append(
            Document(
                text="\n\n".join(parts),
                metadata={
                    "type": "moment",
                    "frame_number": frame_num,
                    "timestamp": frame_time,
                    "file_path": meta["file_path"],
                    "has_ocr_text": bool(ocr_text),
                    "has_audio_context": bool(nearby_audio),
                },
            )
        )

    # ── Fallback: full transcription if no segments available ──
    # Lets generic "what is this video about" queries still match
    # something useful when Whisper segments aren't present.
    if (not segs) and transcription and len(transcription) > 10:
        documents.append(
            Document(
                text=f"Full Audio Transcription:\n{transcription}",
                metadata={"type": "transcription_full"},
            )
        )

    # ── Image documents (one per frame, shares frame_number) ───
    # These act as supporting visual signal. The retriever now treats
    # them as evidence that boosts an existing text-moment match,
    # NOT as standalone winners that override text relevance.
    for meta in frame_metadata:
        if os.path.exists(meta["file_path"]):
            documents.append(
                ImageDocument(
                    image_path=meta["file_path"],
                    metadata={
                        "type": "moment_image",
                        "frame_number": meta["frame_number"],
                        "timestamp": meta["timestamp_sec"],
                        "file_path": meta["file_path"],
                    },
                )
            )

    return documents


def create_multimodal_index(
    frame_metadata: list,
    transcription: str,
    vector_store_type: str = "chroma",
    text_top_k: int = 5,
    image_top_k: int = 3,
    persist_dir: str = None,
    transcription_segments: list = None,
):
    """
    Build and return (index, retriever_engine).
    If persist_dir is provided, saves the index to disk for later loading.
    If transcription_segments provided, creates time-aligned audio documents.
    """
    try:
        documents = _build_documents(frame_metadata, transcription, transcription_segments)

        # Storage context
        if vector_store_type == "chroma" and CHROMA_AVAILABLE:
            if persist_dir:
                chroma_path = os.path.join(persist_dir, "chroma_db")
                os.makedirs(chroma_path, exist_ok=True)
                client = chromadb.PersistentClient(path=chroma_path)
            else:
                client = chromadb.Client()
            # Drop any existing collection before (re)building. Without this,
            # re-indexing appends a second copy of every node (they share the
            # frame_number but eat top_k slots), and — because ephemeral Chroma
            # clients share one in-process instance — a video uploaded later in
            # the same session would otherwise query the previous video's
            # vectors too.
            try:
                client.delete_collection(name="video_frames")
            except Exception:
                pass  # no existing collection — nothing to drop
            collection = client.get_or_create_collection(name="video_frames")
            vs = ChromaVectorStore(chroma_collection=collection)
            storage_ctx = StorageContext.from_defaults(vector_store=vs)
        elif vector_store_type == "faiss" and FAISS_AVAILABLE:
            faiss_idx = faiss.IndexFlatL2(768)
            vs = FaissVectorStore(faiss_index=faiss_idx)
            storage_ctx = StorageContext.from_defaults(vector_store=vs)
        else:
            storage_ctx = StorageContext.from_defaults()

        text_count = sum(1 for d in documents if not hasattr(d, "image_path"))
        img_count = sum(1 for d in documents if hasattr(d, "image_path"))
        st.info(f"📚 Indexing {text_count} text docs + {img_count} images...")

        # If embed model is multimodal (JinaCLIP-v2), use the SAME model for
        # image embeddings — text and images share one 1024-dim semantic space.
        # Otherwise, image_embed_model=None lets LlamaIndex use its default CLIP
        # (the original modality-gap setup).
        image_embed_model = _get_image_embed_model()
        if image_embed_model is not None:
            st.info(
                "🔗 Multimodal embed model detected — using same model for "
                "text AND images (unified semantic space)."
            )

        index = MultiModalVectorStoreIndex.from_documents(
            documents,
            storage_context=storage_ctx,
            image_embed_model=image_embed_model,
        )

        # Persist index to disk if requested
        if persist_dir:
            index_store_path = os.path.join(persist_dir, "index_store")
            os.makedirs(index_store_path, exist_ok=True)
            index.storage_context.persist(persist_dir=index_store_path)
            st.success(f"✅ Index saved to disk")

        retriever = index.as_retriever(
            similarity_top_k=text_top_k,
            image_similarity_top_k=image_top_k,
        )

        st.success("✅ Vector index created!")
        return index, retriever

    except Exception as e:
        st.error(f"❌ Error creating index: {e}")
        import traceback
        st.error(traceback.format_exc())
        return None, None


def _cache_resource(**kwargs):
    """st.cache_resource when Streamlit is real, a pass through otherwise.

    reindex.py and prepare_demo.py replace the streamlit module with a stub
    so this module's st.* calls become no-ops in a plain script, and a stub
    has no cache_resource. Reaching for it unguarded made the module fail to
    import there, which is the exact case the stub exists to support.
    """
    real = getattr(st, "cache_resource", None)
    if real is None:
        return lambda fn: fn
    return real(**kwargs)


# Opening a saved index took about three seconds whatever its size: nine
# frames took 3.3 s and 1,431 frames 3.0 s. A profile put almost all of it
# in building an OpenAI CLIP model. LlamaIndex's multimodal index defaults
# its image model to the string "clip:ViT-B/32" and resolves it inside the
# constructor, so every load built CLIP, a network of around 150 million
# weights initialised on the CPU plus a SHA-256 check of its 340 MB file,
# and this code then threw it away and attached the Gemini model. That was
# the wait and the fan noise when a video opened. Passing the right model
# into the loader means CLIP is never built.
#
# What is left is parsing image__vector_store.json, which grows with the
# number of frames: 0.01 s for nine frames, 0.8 s for 1,431.
#
# Caching still matters on top of that: every load after the first is
# free, which is what a participant who moves between videos and comes
# back actually experiences.
#
# Keyed on the directory alone. top_k belongs to the retriever, which is
# rebuilt per call below and costs nothing, so a settings change must not
# throw away a loaded index.
@_cache_resource(show_spinner=False, max_entries=6)
def _load_index_cached(persist_dir: str):
    """Deserialise one saved index. Returns the index, or None."""
    chroma_path = os.path.join(persist_dir, "chroma_db")
    index_store_path = os.path.join(persist_dir, "index_store")

    if not os.path.exists(index_store_path):
        return None

    if CHROMA_AVAILABLE and os.path.exists(chroma_path):
        client = chromadb.PersistentClient(path=chroma_path)
        collection = client.get_or_create_collection(name="video_frames")
        vs = ChromaVectorStore(chroma_collection=collection)
        storage_ctx = StorageContext.from_defaults(
            vector_store=vs, persist_dir=index_store_path,
        )
    else:
        storage_ctx = StorageContext.from_defaults(persist_dir=index_store_path)

    # A persisted MultiModalVectorStoreIndex does not remember its image
    # model. Handed in here, the constructor uses it instead of building
    # the CLIP default and discarding it. When the configured embedder is
    # text only there is no model to hand in, and the default is left to
    # apply, which is the old behaviour for that configuration.
    image_embed_model = _get_image_embed_model()
    extra = {"image_embed_model": image_embed_model} if image_embed_model else {}
    index = load_index_from_storage(storage_context=storage_ctx, **extra)

    # Belt and braces: if a loader ever ignores the argument, image queries
    # must still go to the same model the image vectors were made with.
    if image_embed_model is not None and hasattr(index, "_image_embed_model"):
        index._image_embed_model = image_embed_model

    return index


def load_persisted_index(
    persist_dir: str,
    text_top_k: int = 5,
    image_top_k: int = 3,
):
    """
    Load a previously saved index from disk.
    Returns (index, retriever) or (None, None) on failure.
    """
    try:
        index = _load_index_cached(persist_dir)
        if index is None:
            return None, None

        retriever = index.as_retriever(
            similarity_top_k=text_top_k,
            image_similarity_top_k=image_top_k,
        )

        return index, retriever

    except Exception as e:
        st.warning(f"⚠️ Could not load saved index: {e}")
        return None, None
