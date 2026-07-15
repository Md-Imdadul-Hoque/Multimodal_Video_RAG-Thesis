# Thesis Guide — Multimodal Video RAG System

*Generated 2026-07-06. Three parts: (1) how the code works, (2) related literature and where your system is unique, (3) how to evaluate the system, including a user study plan.*

---

# Part 1 — How the system works (code map)

## 1.1 The big picture

The system has **two pipelines**. The first runs once per video (indexing), the second runs on every question (querying).

```
INDEXING (once per video)
─────────────────────────
video file
   │
   ├─► Frame extraction + dedup ──► frame_XXXX.png + metadata (OCR text,
   │   (processors/video_processor.py)   timestamp, spans, pHash)
   │
   └─► Audio → Whisper transcription ──► timestamped text segments
       (processors/video_processor.py)
                    │
                    ▼
        "Moment" documents  =  frame + its OCR text + speech spoken
        (rag/indexer.py)        while the frame was on screen (±8 s)
                    │
                    ▼
        Embeddings (text + image in ONE vector space)
        (rag/embeddings.py)
                    │
                    ▼
        Vector database (ChromaDB, persisted per video)
        (rag/indexer.py)

QUERYING (every question)
─────────────────────────
question ─► vector search (text moments + frame images)
              │  (rag/retriever.py — layers 1–3: threshold, fusion, keywords)
              ▼
            LLM re-ranking (text, then vision)      [layers 4–5]
              ▼
            Diversity selection (no near-identical frames displayed)
              ▼
            Answer generation with frames attached (rag/generator.py)
              ▼
            UI: answer + frame grid + "Source of answer" + retrieval details
            (app.py)
```

## 1.2 What happens when you upload a video (step by step)

All of this is `VideoProcessor.process_uploaded_video()` in `processors/video_processor.py`:

1. **Read frames one by one** with OpenCV (`extract_frames_with_ocr`).
2. **Decide whether a frame is a "save candidate"** — any of these triggers:
   - **Scene change**: HSV colour-histogram correlation to the previous frame drops below `hist_threshold`, OR mean pixel difference exceeds `diff_threshold` ("hybrid" method).
   - **Heartbeat**: `max_interval` seconds passed since the last save (guarantees a static scene is still sampled).
   - **OCR change** (Phase 1): every `ocr_check_interval_sec`, OCR runs on the current frame; if the word overlap with the last saved frame's text falls below `ocr_text_change_threshold`, save. This catches things like a news banner changing while the picture stays similar.
3. **Deduplicate the candidate** (Phase 3 + 3b) before writing anything:
   - Compute a **64-bit perceptual hash (pHash)** — a fingerprint of the frame's low-frequency structure (`frame_extractor.py::compute_phash`). Compare against **all** previously saved frames.
   - **Tier 1**: Hamming distance ≤ `dedup_hash_threshold` (default 4 bits) → duplicate.
   - **Tier 2 "gray zone"** (only when OCR is on): distance ≤ threshold + 24 bits AND colour-histogram correlation ≥ 0.98 AND on-screen text agrees → duplicate. This is what merges "same cooking scene, hand moved" without merging "next slide, same colour palette" (the measured calibration table is in the module comment at the top of `video_processor.py`).
   - A duplicate is **not saved again**. Instead the matched frame's **`spans`** (list of `[start, end]` time intervals it was on screen) are extended. Spans are the reason dedup does not lose audio context (see step 5).
4. **Save survivors**: write PNG, run OCR, store metadata (`frame_number`, `timestamp_sec`, `spans`, `phash`, `ocr_text`, …).
5. **Transcribe audio** with Whisper → segments with `start`/`end` timestamps.
6. **Build "moment" documents** (`rag/indexer.py::_build_documents`): one text document per frame = frame header + OCR text + every transcript segment whose midpoint falls within ±8 s of **any** of the frame's spans. Plus one image document per frame sharing the same `frame_number`. → This is why a slide that stayed on screen for 60 s still gets *all* the speech from those 60 s even though only one frame was saved.
7. **Embed + store** (`rag/embeddings.py`, `rag/indexer.py::create_multimodal_index`): text and images are embedded into one shared vector space (Gemini Embedding 2 or local JinaCLIP-v2, depending on `.env`) and stored in ChromaDB. The old collection is deleted first so re-indexing never piles up duplicate vectors.

## 1.3 What happens when you ask a question (step by step)

`app.py::_run_query` → `rag/retriever.py::retrieve_context`:

1. **Vector search**: the question is embedded and compared (cosine similarity) against all moment texts (`similarity_top_k`) and all frame images (`image_similarity_top_k`).
2. **Threshold filter**: hits below `score_threshold` are dropped.
3. **Fusion** — the architectural core: **text-moment hits drive the ranking**; image hits only *boost* a frame that already matched by text (+30 % of the image score), or must clear a *higher* bar to enter on their own. This prevents "visually similar but semantically wrong frame" answers.
4. **Keyword boost/penalty**: exact query words in the moment text add score; an ALL-CAPS heading about a *different* topic (e.g. query "desktop computers", heading "TABLET COMPUTERS") subtracts score.
5. **Text LLM re-rank**: an LLM reads each candidate's OCR/speech text and scores relevance 0–10 strictly.
6. **Vision LLM re-rank**: a vision LLM *looks at* the candidate frame images and scores them; breaks ties between moments with similar text but different visuals.
7. **Diversity selection** (`_select_diverse_frames`): walk the ranked list, skip any frame that *looks like* an already selected one (same two-tier pHash + histogram + OCR test as extraction, slightly looser). Guarantees the displayed frames are genuinely different.
8. **Answer generation** (`rag/generator.py`): the prompt (`DEFAULT_PROMPT` in `app.py`) + the matched moment texts + the selected frame images go to the LLM (OpenAI / GWDG / Gemini / Mistral). The prompt forbids frame numbers and heavy markdown in the prose.
9. **Display** (`app.py::_render_answer_section`): chat bubble (with the small markdown-to-HTML formatter), frame grid with timestamps, collapsed **"Source of answer"** (frame number, position, on-screen spans) and **"Retrieval details"** expanders.

## 1.4 File-by-file map

| File | What it does | Read it when you want to understand… |
|---|---|---|
| `app.py` | Streamlit UI: tabs, sliders, query runner, answer rendering, prompt template | how everything is wired together; all tunable settings |
| `config.py` | Detects which optional libraries/API keys exist, exposes flags | why the app works with different backends installed |
| `processors/video_processor.py` | **The indexing pipeline**: save triggers, two-tier dedup, spans, Whisper, per-frame text docs | frame extraction and deduplication (your thesis core) |
| `processors/frame_extractor.py` | The math: histograms, pixel diff, pHash, Hamming distance, hex serialisation | the similarity measures themselves |
| `processors/ocr_processor.py` | Wraps EasyOCR / Tesseract / PaddleOCR behind one interface | how on-screen text is read |
| `rag/embeddings.py` | Chooses + configures the embedding model (Gemini multimodal / JinaCLIP-v2 local / GWDG text-only) | what an embedding is in this system, the "one vector space" idea |
| `rag/indexer.py` | Builds moment documents, creates/persists/loads the Chroma index | the moment-based document design |
| `rag/retriever.py` | **The query pipeline**: search, fusion, keyword scoring, two LLM re-ranks, diversity selection | retrieval quality and the duplicate-display fix |
| `rag/generator.py` | Sends prompt + images to the chosen LLM, handles per-provider quirks | answer generation |
| `utils/rate_limiter.py` | Retries/paces API calls | (support code — skim only) |
| `demo_manager.py` | Saves/loads pre-processed videos under `demo_data/` | how demo mode avoids re-processing |
| `prepare_demo.py` | Batch pre-processing of the videos in `demo_videos/` | preparing demo/evaluation material |
| `reindex.py` | Rebuilds only the vectors (e.g. after switching embedders) | changing embedding provider without re-extracting |
| `test_dedup.py` | Synthetic video test: dedup ON vs OFF | demonstrating/validating dedup (good for the thesis + demos) |

## 1.5 The knobs (parameters you should be able to explain)

| Parameter | Default | What it controls |
|---|---|---|
| `hist_threshold` | 0.65 | Scene-change trigger: histogram correlation below this = new scene |
| `diff_threshold` | 12.0 | Scene-change trigger: mean pixel difference above this = change |
| `min_interval` / `max_interval` | 0.3 s / 1.5 s | Fastest / slowest possible save rate |
| `ocr_check_interval_sec` | 1.0 s | How often the speculative OCR text-change check runs |
| `ocr_text_change_threshold` | 0.6 | Word overlap below this = the on-screen text changed |
| `dedup_hash_threshold` | 4 bits | Tier-1 duplicate distance; −1 disables dedup entirely |
| `GRAY_ZONE_BITS` / `GRAY_ZONE_HIST_CORREL` | 24 / 0.98 | Tier-2 (motion) dedup window and its histogram confirmation |
| `score_threshold` | 0.25 | Minimum retrieval similarity to consider a hit |
| `text_top_k` / `image_top_k` | 5 / 3 | How many text / image hits the vector search returns |
| `max_display_frames` | 3 | How many frames are shown with an answer |
| `DISPLAY_DEDUP_HAMMING` / `DISPLAY_GRAY_HAMMING` | 10 / 28 | Display-time duplicate test (tier 1 / tier 2) |
| `AUDIO_WINDOW_SEC` | 8 s | Speech window attached to each moment around its spans |

## 1.6 Concepts you MUST understand (and where they live)

Ordered by importance for your defence:

1. **Embeddings + cosine similarity** — text/images become vectors; similar meaning = similar vectors. Used everywhere in retrieval. *Learn: any "vector search 101" article; then read `rag/embeddings.py` docstrings.*
2. **The modality gap & multimodal embeddings** — why text and image vectors must come from ONE jointly trained model (JinaCLIP / Gemini Embedding) to be comparable. *This is the reason for `_get_image_embed_model()` in `indexer.py`.*
3. **Perceptual hashing (pHash)** — resize → grayscale → DCT → keep 8×8 low-frequency block → threshold at median → 64 bits. Similar-looking images differ in few bits (Hamming distance). *Read `frame_extractor.py::compute_phash` line by line; it is only ~10 lines.*
4. **Why pHash alone is not enough** — your own measured result: foreground motion flips 18–30 bits, the *same range* as a different slide with the same palette. Colour histograms separate motion from scene change; OCR text separates same-slide from next-slide. This three-signal argument is the heart of Phase 3b — be ready to draw the calibration table from `video_processor.py`'s module comment on a whiteboard.
5. **Spans / temporal coverage** — dedup without spans would silently lose the speech spoken while a deduplicated frame was on screen. Spans record *all* intervals the content was visible; the moment builder attaches audio from every span.
6. **Moment-based retrieval** — one document = frame + OCR + surrounding speech, so a match returns *the frame that was on screen when something was said*, not a lookalike. (Docstring at top of `rag/retriever.py` explains the failure this fixed.)
7. **Retrieval → re-rank → diversify cascade** — cheap similarity search first, expensive LLM judgment on the shortlist, then redundancy removal at the end. (Same shape as industrial search systems; diversity step is the MMR idea from the literature, Part 2.)
8. **RAG prompt assembly** — retrieved text + images are pasted into `DEFAULT_PROMPT`; the LLM never sees the video, only your context. Hallucination control = what you retrieve + what the prompt allows.
9. **Streamlit session state** — `st.session_state` keeps the index/retriever/answers alive across UI reruns; sliders re-create the retriever in `_run_query`.

Good-to-know (skim): Whisper segment format, ChromaDB persistence layout (`demo_data/<video>/chroma_db`), the OpenAI-vs-GWDG API parameter differences handled in `generator.py::_openai_create`.

## 1.7 Suggested reading path through the code

1. `test_dedup.py` (60 lines) → run it, watch dedup work.
2. `processors/frame_extractor.py` (the math, small file).
3. `processors/video_processor.py::extract_frames_with_ocr` (the decision loop; read the Phase 3b comment block).
4. `rag/indexer.py::_build_documents` (moments + spans).
5. `rag/retriever.py::retrieve_context` top-to-bottom (the 7 layers), then `_select_diverse_frames`.
6. `app.py::_run_query` + `_render_answer_section` (how UI drives it all).

---

# Part 2 — Literature: what to read, and where your system stands

## 2.1 Core papers (read these first)

1. **Video-RAG: Visually-aligned Retrieval-Augmented Long Video Comprehension** — Luo et al., 2024. [arXiv:2411.13093](https://arxiv.org/abs/2411.13093)
   *The closest published system to yours in philosophy*: it extracts **OCR, ASR (speech) and object text** from the video with open tools and feeds them as "visually aligned auxiliary texts" to the model, exactly your OCR + Whisper + moment design. Read for: framing your architecture in accepted vocabulary, and for their benchmark methodology (Video-MME, MLVU). Cite when motivating OCR+ASR as retrieval evidence.

2. **VideoRAG: Retrieval-Augmented Generation over Video Corpus** — Jeong et al., 2025. [arXiv:2501.05874](https://arxiv.org/abs/2501.05874)
   Retrieves *which video(s)* are relevant and uses both visual and textual features for generation. Read for: the corpus-level perspective (your system is single-video at query time — a stated scope decision) and their ablations of text vs. visual features.

3. **VideoRAG: Retrieval-Augmented Generation with Extreme Long-Context Videos** — Ren et al., 2025. [arXiv:2502.01549](https://arxiv.org/abs/2502.01549)
   Graph-based indexing of hundred-hour video collections; their **LongerVideos benchmark is largely lecture videos** — the same domain as your demos. Read for: how they structure multi-granularity knowledge, and as a source of evaluation ideas/data.

4. **iRAG: Advancing RAG for Videos with an Incremental Approach** — Arefeen et al., CIKM 2024. [arXiv:2404.12309](https://arxiv.org/abs/2404.12309)
   Indexes cheaply first, then extracts *more detail on demand* when a query needs it. Read for: the cost argument (upfront full extraction is expensive and lossy — your OCR-triggered selective extraction is a cousin of this idea) and as a possible future-work direction.

5. **Enhancing Question Answering in Lecture Videos with a Multimodal Retrieval-Augmented Generation Framework** — AIMSA 2024, Springer LNCS. [Chapter link](https://link.springer.com/chapter/10.1007/978-3-031-81542-3_15)
   Almost your exact problem statement (lecture videos, voice + slides → RAG QA with pointers back to relevant sequences). Read carefully: this is the paper to **differentiate against** — they do not address frame redundancy or span-preserving dedup.

6. **Content-Based Lecture Video Retrieval Using Speech and Video Text Information** — Yang & Meinel, IEEE Trans. Learning Technologies, 2014. [ResearchGate](https://www.researchgate.net/publication/263669654_Content_Based_Lecture_Video_Retrieval_Using_Speech_and_Video_Text_Information)
   The pre-LLM ancestor: OCR on key frames + ASR on audio for lecture search. Read for: historical grounding of OCR+ASR indexing (your Related Work chapter needs a "before RAG" paragraph).

7. **VISA: Retrieval Augmented Generation with Visual Source Attribution** — Ma et al., 2024. [arXiv:2412.14457](https://arxiv.org/abs/2412.14457)
   Generates answers *plus* visual evidence (bounding boxes in retrieved documents). Your **"Source of answer" section is the video-temporal analogue** (frame + on-screen time spans instead of boxes). Read for: motivation/terminology of *attribution* and how they evaluate it.

## 2.2 Component papers (read second)

8. **TriPSS: A Tri-Modal Keyframe Extraction Framework** — 2025. [arXiv:2506.05395](https://arxiv.org/abs/2506.05395)
   Keyframe extraction fusing perceptual (colour), structural (CNN embedding), and semantic (caption) signals. This is the "intelligent model" direction your supervisor suggested, published. Read for: how they fuse the three signals — your pHash + histogram + OCR is a lightweight three-signal fusion of the same spirit.

9. **A Lightweight Moment Retrieval System with Global Re-Ranking and Robust Adaptive Bidirectional Temporal Search** — 2025. [arXiv:2504.09298](https://arxiv.org/pdf/2504.09298)
   Explicitly uses **pHash near-duplicate removal on keyframes** in a retrieval system. Read for: independent validation that pHash dedup is a recognized technique in exactly your pipeline position.

10. **The use of MMR, diversity-based reranking for reordering documents and producing summaries** — Carbonell & Goldstein, SIGIR 1998.
    The classic "Maximal Marginal Relevance" paper: select results by relevance *minus* similarity to already-selected results. Your `_select_diverse_frames` is MMR with a hard perceptual-duplicate test instead of a weighted term. Cite as the theoretical root of the diversity step.

11. **RAGAS: Automated Evaluation of Retrieval Augmented Generation** — Es et al., EACL 2024. [arXiv:2309.15217](https://arxiv.org/abs/2309.15217)
    The standard reference-free RAG evaluation framework (faithfulness, answer relevance, context precision/recall). You will use its ideas in Part 3.

12. **MaViLS: A Benchmark Dataset for Video-to-Slide Alignment** — 2024. [arXiv:2409.16765](https://arxiv.org/pdf/2409.16765)
    Finds **OCR features contribute most** to aligning lecture video with slides, beating audio alone. Read for: published evidence supporting your design decision to make OCR a first-class retrieval signal.

**Background/tool citations for the thesis (no deep reading needed):** CLIP (Radford et al., ICML 2021 — image-text embeddings), Whisper (Radford et al., 2022, arXiv:2212.04356 — ASR), Zauner 2010 ("Implementation and Benchmarking of Perceptual Image Hash Functions" — pHash thresholds), Lecture Presentations Multimodal Dataset (Lee et al., ICCV 2023, [arXiv:2208.08080](https://arxiv.org/pdf/2208.08080) — possible evaluation data), α-nDCG (Clarke et al., SIGIR 2008 — diversity-aware ranking metric).

## 2.3 Honest novelty assessment — what you already have, what you can claim

**Be careful in the thesis:** every individual technique you use (pHash, histogram comparison, OCR, Whisper, vector RAG, MMR-style diversity) exists in the literature. That is *normal and fine* for a Master's thesis — your contribution is the **combination, the measured analysis, and the evaluation**. Claim at the *system* level, not the *algorithm* level.

**Distinctive things you have already built** (I did not find these, in this form, in the papers above):

1. **Span-preserving deduplication.** Published dedup work *discards* near-duplicates. Your system merges them while **extending the surviving frame's on-screen time spans**, so the moment document still collects all speech spoken while that content was visible. This is the piece that makes dedup *safe* for audio-grounded QA — a concrete, defensible design contribution. Phrase it as: "temporal-coverage-preserving near-duplicate merging."
2. **Three-signal gray-zone duplicate test with measured calibration.** Your measured finding — *motion flips 18–30/64 pHash bits, the same range as a same-palette slide change, so structure+colour alone cannot separate them and cheap OCR agreement is the discriminator* — is a small empirical insight worth a table and a paragraph. TriPSS fuses three signals too, but with a heavy CNN+caption stack; yours runs on CPU in real time.
3. **OCR-change save trigger.** Scene detection misses text-only changes (news banners, slide builds); your periodic OCR-overlap trigger catches them. Related in spirit to iRAG's on-demand extraction, but as an *extraction-time* trigger it appears original in this niche.
4. **End-to-end redundancy control** — dedup at extraction AND diversity enforcement at display, evaluated together. Video RAG papers rarely measure *redundancy of what the user sees*; this can be your evaluation angle (duplicate-rate@k, Part 3).
5. **Temporal source attribution UI.** VISA does spatial attribution in documents; your "Source of answer" gives frame + on-screen spans for video. Modest, but a real differentiator you can evaluate in the user study (trust).

**Possible extensions (pick at most one; discuss with Nina):**

- **CLIP-embedding clustering as an alternative dedup** (the supervisor's suggestion) → then your thesis gets a clean three-way ablation: pHash-only vs. pHash+histogram+OCR vs. CLIP clustering, on speed *and* quality. High thesis value, moderate effort, `CLIP_AVAILABLE` already exists in `config.py`.
- **Redundancy-aware evaluation** of retrieval (α-nDCG / duplicate-rate@k) as an explicit contribution — cheap, because you must build the test set anyway (Part 3).
- **Corpus-level querying** (ask across all indexed videos, à la VideoRAG-corpus) — bigger effort; only if time remains.

---

# Part 3 — Evaluation plan

Three levels, in increasing effort: **(A)** component metrics with no human needed, **(B)** end-to-end answer quality with an LLM judge + small human check, **(C)** a user study. The unifying principle is the **ablation**: measure the full system, then switch one feature off at a time and re-measure. That produces the thesis "money table."

## 3.0 Build a small test collection first (everything depends on this)

1. **Videos (5–8)**, diverse on purpose: 2 lecture/slide videos, 1–2 instructional (cooking/DIY — motion-heavy, tests the gray zone), 1 news-style (banner text), 1 talking-head interview. Keep them short (3–10 min) so processing and annotation stay cheap. You already have `demo_videos/`.
2. **Questions (10–15 per video)**, mixed types, roughly balanced:
   - *Visual* ("what device is shown next to the monitor?")
   - *Spoken-content* ("what reason does the speaker give for X?")
   - *On-screen-text* ("what are the listed uses of a desktop computer?")
   - *Timing/location* ("when does she discuss tablets?") — these are allowed to have timestamps in the answer.
   - Include 2–3 *unanswerable* questions per video (correct behaviour = say it's not in the video).
3. **Gold labels per question** (JSON file):
   ```json
   {"video": "lecture_slides/computers", "qid": 7,
    "question": "What are the uses of a desktop computer?",
    "gold_time_ranges": [[6.0, 115.0]],
    "gold_frames": [3],
    "reference_answer": "Work, home and school...",
    "type": "onscreen_text"}
   ```
   Annotating one 5-min video ≈ 30–45 min of your time. Do it once, use it for every experiment and the regression check after each code change.

## 3.A Component evaluation (automatic)

### A1. Frame extraction & dedup
Compare four configs on every video: **(a)** uniform 1 fps baseline, **(b)** scene detection only (`dedup_hash_threshold=-1`), **(c)** + tier-1 pHash (old Phase 3), **(d)** + gray zone (current). Report per config:
- **#frames saved** and **compression** vs. baseline (a).
- **Redundancy rate**: fraction of saved-frame *pairs* within Hamming ≤ 10 (compute from the persisted `phash` fields — a 20-line script).
- **Scene coverage**: you manually list the ground-truth distinct scenes/slides per video (e.g. 14 slides); coverage = share represented by ≥1 saved frame. *This catches over-merging* — dedup that deletes a real slide must be punished, not praised.
- **Indexing time** per video-minute.

### A2. Retrieval quality
For each test question, run retrieval (before answer generation) and score the returned frames:
- A frame is **correct** if its timestamp (or any of its spans) overlaps a `gold_time_range` (±5 s tolerance), or it equals a `gold_frame`.
- **Recall@k** (k = max_display_frames), **Precision@1**, **MRR**.
- **Duplicate-rate@k**: fraction of displayed frame pairs within the display-dedup similarity test — *this is the metric that shows your fix working*. Report with diversity selection ON vs OFF.
- Optional, nice for the thesis: **α-nDCG** (Clarke et al. 2008) which rewards ranked lists that cover *different* relevant moments.
- **Ablations to run**: full system; −gray-zone; −dedup entirely; −diversity selection; −text rerank; −vision rerank; image-boost off. One table, rows = configs, columns = metrics.

### A3. Answer quality (semi-automatic)
- **LLM-as-judge**, RAGAS-style (paper #11): for each (question, retrieved context, answer) score **faithfulness** (is every claim supported by the retrieved OCR/transcript context?) and **answer relevance** (does it address the question?) on 1–5, with a fixed rubric prompt.
  **Important for credibility**: use a judge model from a *different provider* than the generator (e.g. judge with Gemini if answers come from GPT-5.4), state this in the thesis, and report that LLM judges have known self-preference/position biases.
- **Human spot check**: you + one colleague independently rate 25–30 sampled answers (correct / partially correct / wrong, using the reference answers). Report percent agreement between you two and between humans and the LLM judge (Cohen's κ if you want the proper statistic). If agreement is decent, the LLM judge scores over the full set are trustworthy enough for a thesis.
- **Unanswerable questions**: report how often the system correctly declines vs. hallucinates.

### A4. Efficiency
You already display timing — log it: indexing time per video-minute, query latency split into retrieve / rerank / vision-rerank / generate, index size on disk. Cheap numbers, always asked about in defences.

## 3.B User study (process to follow)

**Goal — test what automatic metrics cannot:** perceived usefulness, redundancy, and trust.

**Hypotheses** (agree on these with Nina *before* running):
- **H1**: The full system's displayed frames are perceived as less redundant / more informative than the ablated system's (dedup + diversity OFF).
- **H2**: The "Source of answer" section increases user trust in answers.
- **H3**: Overall usability is acceptable (SUS score > 68 = published average).

**Design** — within-subjects A/B:
- **Participants**: 12–20 (fellow students are fine; note in the thesis this is a convenience sample). Each session 30–40 min.
- Each participant uses **System A (full)** and **System B (dedup + diversity disabled)** on **2 videos, 4–5 fixed questions each** plus 1–2 free questions. Label them only "System 1/2"; **counterbalance**: half the participants get A first, half B first (removes learning effects); also swap which video goes with which system.
- You can produce System B with the existing switches: dedup slider = −1 and a temporary flag to bypass `_select_diverse_frames` (one-line change).

**Measures**:
- After every answer, 7-point Likert items: *"The answer was correct and complete"*, *"The shown frames supported the answer"*, *"The shown frames were repetitive"* (reverse-scored), *"I trust this answer"*.
- After each system: the 10-item **SUS questionnaire** (Brooke 1996 — standard, free, 2 minutes).
- For H2: within System A, half the tasks with the Source-of-answer expander visible/opened, half with it hidden — then two direct questions at the end ("Did seeing where the answer came from change your confidence? How?").
- Log automatically: time per task, number of question reformulations.
- End with 3 open questions (what was confusing, what was most useful, what is missing).

**Procedure checklist**:
1. **Pilot with 1–2 people**, fix unclear wording, then freeze the protocol.
2. **Consent form + GDPR**: one page — purpose, voluntary, anonymized IDs (P01…), data stored where, right to withdraw. Ask Nina whether your university requires formal ethics approval for a minimal-risk usability study (usually a supervisor sign-off suffices, but *ask first*).
3. Run sessions (you present, participant drives; think-aloud is welcome; screen-record only with consent).
4. **Analysis**: paired, non-normal, small-n data → **Wilcoxon signed-rank test** on each Likert item (A vs B), report medians + IQR + p-value + effect size r; SUS scored the standard way (0–100); code the open answers into 3–5 recurring themes and quote 2–3 participants.
5. Write up: participants table, task list, boxplots per item, SUS bar, themes.

**Common mistakes to avoid** (reviewers look for these): leading questions ("don't you find the frames repetitive?"), revealing which system is "yours", changing the system mid-study, reporting means without the statistical test, claiming significance from n=12 without a paired test.

## 3.C What goes in the thesis evaluation chapter

1. Test collection description (videos, question types, annotation procedure).
2. Component results: extraction table (A1), retrieval table with ablations (A2) — highlight redundancy metrics before/after Phase 3b.
3. Answer quality: judge scores + human agreement (A3), unanswerable-question behaviour.
4. Efficiency table (A4).
5. User study: design, H1–H3 results, qualitative themes.
6. Threats to validity: small sample, convenience participants, LLM-judge bias, single annotator for gold labels (mitigate: second annotator on a subset).

**Suggested order of work**: test collection (≈1 week) → A1+A2 scripts and ablations (≈1 week) → A3 (few days) → pilot + user study (1–2 weeks) → analysis/writing (≈1 week). Automatic evaluation first — its numbers tell you whether anything must be fixed *before* humans see the system.
