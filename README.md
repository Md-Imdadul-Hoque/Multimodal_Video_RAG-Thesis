# JinaCLIP project → Gemini Embedding 2 (multimodal, paid)

Your moment-based architecture is unchanged. The ONLY thing that changes is
the embedder: JinaCLIP-v2 (local, 1024-dim) → Google **gemini-embedding-2**
(paid API, 3072-dim, natively multimodal). Reranking and generation stay on
OpenAI (already in your project).

## Why this is the right model (clearing up Gemma vs Gemini)

- **Gemma / EmbeddingGemma** — open, local, free, but TEXT-ONLY. Can't embed images.
- **gemini-embedding-001** — paid, but TEXT-ONLY. Can't embed images.
- **gemini-embedding-2** — paid, NATIVELY MULTIMODAL. Maps text + images into
  ONE unified vector space. This is the only Google option that preserves your
  JinaCLIP-style unified multimodal index. ← what this build uses.

## How the unified index is preserved

Your `indexer.py` already does the key thing: if the configured embedder is a
`MultiModalEmbedding`, it uses that SAME model for the frame images too
(`_get_image_embed_model`). The new `GeminiMultiModalEmbedding` class IS a
`MultiModalEmbedding`, so:

  - audio/OCR text moments → embedded by gemini-embedding-2 (text)
  - frame images           → embedded by gemini-embedding-2 (image)
  - both land in ONE 3072-dim space → one index → moment-based retrieval

No architecture change. Same `MultiModalVectorStoreIndex`, same retriever.

## What actually changed in the code

| File | Change |
|---|---|
| `rag/embeddings.py` | NEW `GeminiMultiModalEmbedding` class + `EMBEDDING_PROVIDER=gemini` branch |
| `reindex.py` | NEW — rebuilds the index from existing demo_data with the new embedder |
| `rag/generator.py`, `rag/retriever.py`, `app.py` | OpenAI gen + rerank (you likely already have these) |
| everything else | unchanged |

## Setup

### 1. Install the Google SDK
```powershell
cd D:\RAG_JinaCLIP
.\venv\Scripts\Activate.ps1
pip install google-genai
```

### 2. Get a Google AI Studio API key
Create a key at https://aistudio.google.com/apikey and enable billing for
production limits. Put it in `.env` (see below).

### 3. Edit .env
```
OPENAI_API_KEY=sk-...
GOOGLE_API_KEY=...your-google-key...
EMBEDDING_PROVIDER=gemini
GEMINI_EMBED_MODEL=gemini-embedding-2
GEMINI_EMBED_DIM=3072
TEXT_ONLY_EMBEDDINGS=false
USE_LOCAL_EMBEDDINGS=false
```

### 4. Rebuild the index (REQUIRED — dimension changed 1024 → 3072)
Your frames/OCR/transcription are reused; only the vectors are rebuilt.
```powershell
python -u reindex.py
```
This deletes each video's old (JinaCLIP) index and re-embeds every moment
and every frame image with gemini-embedding-2. It makes ~2 API calls per
frame (one text moment + one image), so ~3000 calls for ~1500 frames —
a few minutes.

### 5. Run
```powershell
streamlit run app.py
```
Sidebar should show: "✅ Gemini Embedding 2 (gemini-embedding-2, 3072-dim)".
Generation + reranking default to OpenAI.

## If you ALREADY applied the OpenAI gen+rerank update

Then you only need TWO files from this package:
  - `rag/embeddings.py`  (replace)
  - `reindex.py`         (add)
…plus the `.env` edits and `pip install google-genai`. The app/generator/
retriever in this zip are identical to the OpenAI update you already have.

## Cost

| Item | Estimate |
|---|---|
| Indexing embeddings (~1500 moments + ~1500 images, one-time) | well under ~$1 |
| Per query: 1 Gemini query-embed (tiny) + OpenAI rerank + gen | ~$0.04-0.06 |
| 35-question evaluation | ~$2 |

gemini-embedding-2 text is ~$0.15 / 1M tokens (verify current pricing on
Google's pricing page; image tokens are billed similarly). The dominant
cost remains OpenAI rerank+generation, not the embeddings.

## Dimension / storage note

3072-dim vectors are larger than JinaCLIP's 1024. For ~3000 vectors that's
~37 MB — negligible. If you want smaller/faster storage, set
`GEMINI_EMBED_DIM=1536` (the code auto-normalizes truncated vectors). 1536
keeps almost all the quality. Re-run `reindex.py` after changing the dim.

## Tuning retrieval (optional)

Google recommends asymmetric "task" prefixes for text retrieval. To try them,
set `GEMINI_TASK_PREFIX=true` in `.env` and re-run `reindex.py`. This may
sharpen text-moment retrieval, at a small risk to cross-modal (text→image)
alignment. Default is off (cleanest shared space). Compare both on your
35-question set and keep whichever scores better — that comparison is itself
good thesis material.

## What to evaluate for the thesis

Same 35 questions, three embedders, all else equal:
1. JinaCLIP-v2 (your current/previous index)
2. gemini-embedding-2, 3072-dim
3. (optional) gemini-embedding-2 with GEMINI_TASK_PREFIX=true

Report retrieval precision@k and answer quality. This directly tests whether
a stronger paid multimodal embedder improves retrieval + generation — exactly
the question you set out to answer.

## Troubleshooting

| Symptom | Fix |
|---|---|
| Sidebar shows JinaCLIP/GWDG, not Gemini | `EMBEDDING_PROVIDER=gemini` missing in .env |
| `No module named google.genai` | `pip install google-genai` (NOT google-generativeai) |
| Dimension mismatch at query time | old index still present → re-run `reindex.py` |
| 429 / quota errors during reindex | enable billing on your Google key, or rerun (reindex resumes per-video) |
| Want cheaper storage | `GEMINI_EMBED_DIM=1536`, re-run reindex |
