"""
reindex.py — Rebuild the MULTIMODAL vector index from existing demo_data,
without re-extracting frames / OCR / transcription.

You need this when switching embedders (JinaCLIP 1024-dim -> Gemini 3072-dim):
the old vectors are a different dimension and must be rebuilt, but your
frames, OCR text, and audio transcription are reusable as-is.

It deletes each video's old index first, then rebuilds it with whatever
embedder is configured in .env (here: Gemini Embedding 2, multimodal).

Run:  python -u reindex.py
"""

import glob
import os
import shutil
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Mock streamlit so the indexer's st.* calls are no-ops in a plain script.
_mock = types.ModuleType("streamlit")
for _attr in ["info", "success", "warning", "error", "text", "markdown",
              "write", "caption"]:
    setattr(_mock, _attr, lambda *a, **k: None)


class _Ctx:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


_mock.spinner = lambda *a, **k: _Ctx()
_mock.status = lambda *a, **k: _Ctx()
_mock.sidebar = _mock
_mock.session_state = {}
sys.modules["streamlit"] = _mock

from dotenv import load_dotenv
load_dotenv()

from rag.embeddings import setup_embedding_model
from rag.indexer import create_multimodal_index
from demo_manager import load_demo_data, get_demo_base_dir


def main():
    print("=" * 60, flush=True)
    print("Reindex — multimodal (text + image in one space)", flush=True)
    print(f"EMBEDDING_PROVIDER: {os.getenv('EMBEDDING_PROVIDER', '(unset)')}", flush=True)
    print(f"GEMINI_EMBED_MODEL: {os.getenv('GEMINI_EMBED_MODEL', 'gemini-embedding-2')}", flush=True)
    print(f"GEMINI_EMBED_DIM:   {os.getenv('GEMINI_EMBED_DIM', '3072')}", flush=True)
    print("=" * 60, flush=True)

    provider, _ = setup_embedding_model()
    print(f"Embedding provider in use: {provider}\n", flush=True)
    if provider != "gemini-embed-2":
        print("⚠ Not using Gemini embeddings. Check EMBEDDING_PROVIDER=gemini "
              "and GOOGLE_API_KEY in .env.\n", flush=True)

    base = get_demo_base_dir()
    meta_files = sorted(
        glob.glob(os.path.join(base, "**", "frame_metadata.json"), recursive=True)
    )
    if not meta_files:
        print(f"❌ No processed videos under {base}. Run prepare_demo.py first.", flush=True)
        return 1

    print(f"Found {len(meta_files)} processed video(s).\n", flush=True)

    ok = 0
    for i, mf in enumerate(meta_files):
        demo_path = os.path.dirname(mf)
        name = os.path.basename(demo_path)
        print(f"[{i + 1}/{len(meta_files)}] {name}", flush=True)

        for sub in ("chroma_db", "index_store"):
            p = os.path.join(demo_path, sub)
            if os.path.exists(p):
                shutil.rmtree(p, ignore_errors=True)

        fm, vm, trans = load_demo_data(demo_path)
        n_frames = len(fm)
        print(f"    {n_frames} frames + {n_frames} images -> embedding "
              f"(~{n_frames * 2} Gemini calls)...", flush=True)

        idx, _ = create_multimodal_index(
            fm, trans,
            vector_store_type="chroma",
            persist_dir=demo_path,
            transcription_segments=vm.get("transcription_segments", []),
        )
        if idx:
            print("    ✅ indexed", flush=True)
            ok += 1
        else:
            print("    ❌ failed", flush=True)

    print(f"\n✅ Done: {ok}/{len(meta_files)} videos indexed with Gemini Embedding 2.", flush=True)
    print("Next: streamlit run app.py", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
