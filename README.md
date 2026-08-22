# What's in That Frame?

**Multimodal Retrieval-Augmented Generation for Video Question Answering**

Ask a question about a video in natural language and get a written answer **plus the
specific frames that visually support it** — each one playable at the exact moment it
appears in the video.

<p align="center">
  <img src="docs/images/01-video-library.png" alt="Video library with category filters" width="100%">
</p>

<p align="center">
  <em>Master's thesis · University of Bremen · Md. Imdadul Hoque</em>
</p>

---

## The problem

A user watches a 40-minute lecture and asks *"what were the two conditions for
convergence?"* A text-only RAG system can quote the transcript, but the answer lived on
a **slide** — and the transcript never says what was written there. Conversely, a purely
visual search returns frames that *look* similar to the question but have nothing to do
with what was being said.

This project treats a video as a sequence of **moments**. A moment bundles three signals
that occur at the same time:

| Signal | Source |
|---|---|
| What is written on screen | OCR over extracted key frames (EasyOCR) |
| What is being said | Speech transcription with timestamps (Whisper) |
| What is being shown | The frame image itself (multimodal embedding) |

Because all three are embedded into **one shared vector space**, a question that matches
the *spoken* content returns the frame that was actually on screen at that moment —
not a visual lookalike from elsewhere in the video.

---

## What it does

- **Ask anything about a video** — questions about on-screen text, spoken content, or
  visual subject matter all work through the same interface.
- **Answers come with visual evidence** — the frames that support the answer are shown
  alongside it, not just cited.
- **Every frame is playable** — one click seeks the player to the segment that frame
  represents, so the answer is grounded in time as well as in pixels.
- **It says "I don't know"** — questions the video does not cover return no frames and
  an explicit statement, instead of the nearest-but-irrelevant matches.
- **Works across video genres** — slide lectures, whiteboard explainers, conference
  talks, cooking videos, documentaries and news reports are all indexed and tested.

---

## Walkthrough

### 1 · Choose a video

Videos are pre-indexed and grouped by genre. Each card shows how many key frames were
extracted and how many carry on-screen text.

![Video library filtered by category](docs/images/02-category-filter.png)

### 2 · Watch and ask

The player sits beside the question panel. Suggested questions give a starting point;
any free-text question works.

![Watch and ask interface](docs/images/03-watch-and-ask.png)

### 3 · Read the answer, see the evidence

The answer is written for the viewer — no frame numbers or timestamps cluttering the
prose. Below it, the retrieved frames appear with a **Play this moment** button each.
A collapsible *Source of answer* panel exposes the frame numbers and the exact
on-screen intervals for anyone who wants the provenance.

![Answer with supporting frames](docs/images/04-answer-with-evidence.png)

*In this example the system answers a question about AI water consumption and returns
the two frames where the supporting figure is stated on screen.*

### 4 · Inspect and tune the pipeline

Every stage — retrieval depth, score threshold, re-ranking, abstention, embedding
backend, vector store — is exposed and switchable, which is what makes controlled
ablation experiments possible.

![Retrieval and re-ranking settings](docs/images/05-retrieval-settings.png)

![Provider and pipeline settings](docs/images/06-pipeline-settings.png)

---

## How it works

```
INDEXING (once per video)
  video ──► key-frame extraction (OpenCV: histogram + pixel-difference + OCR-change triggers)
              │
              ├─► near-duplicate merging (perceptual hash + colour histogram + OCR text)
              │      └─► surviving frames keep on-screen time SPANS
              ├─► OCR per frame            (EasyOCR)
              └─► speech transcription     (Whisper, timestamped)
                        │
                        ▼
        MOMENT DOCUMENTS = frame + its OCR text + speech spoken while it was on screen
                        │
                        ▼
        multimodal embedding (text + images in one space) ──► ChromaDB (per video)

QUERYING (per question)
  question ──► vector search over moments and frame images
            ──► score threshold + text/image fusion + keyword boost & penalty
            ──► LLM re-ranking on text        (relevance 0-10)
            ──► LLM re-ranking on the images  (relevance 0-10)
            ──► abstention gate               (hide frames if every judge says irrelevant)
            ──► visual diversity selection    (no two near-identical frames shown)
            ──► answer generation with the selected frames attached
```

---

## Technical highlights

These are the design decisions that required the most iteration and measurement.

### Temporal-coverage-preserving deduplication

Key-frame extraction on real video produces many near-identical frames — a static slide
sampled repeatedly, or a hand moving across an otherwise unchanged scene. Naively
discarding duplicates loses the speech spoken while that content was visible.

Instead, a duplicate is **merged** into the frame it matches, and the surviving frame's
`spans` — every interval it was on screen — are extended. The moment builder then
attaches all speech from every span, so a slide shown for 60 seconds is stored **once**
but still carries its full minute of narration.

### Three-signal duplicate detection

A perceptual hash alone cannot decide whether two frames are the same content. Measured
on controlled scenes:

| Frame pair | pHash distance (of 64 bits) | Colour-histogram correlation | On-screen text |
|---|---|---|---|
| Same scene, foreground motion | 18–30 | ≈ 0.999 | unchanged |
| Different slide, same palette | 20–32 | ≈ 0.998 | **changed** |
| Genuinely different scene | ~34 | ≈ 0.0 | — |

Motion and a slide change flip a *similar* number of hash bits, so no single hash
threshold separates them — and note that colour cannot separate them either, since both
sit near 0.998. **The on-screen text is the only discriminator**, so the rule says so
explicitly rather than weighting the three signals equally:

- **Text present and agreeing** → merge, with colour required only *not to contradict*
  it. An earlier version demanded a 0.98 colour correlation here and rejected a merge at
  0.9042 that the text had already confirmed — a hand and a slab of raw beef entering the
  shot moved the colour distribution far more than a threshold calibrated on synthetic
  slides allowed for.
- **No text on either frame** → colour is the only evidence and must clear the strict bar
  alone.
- **Anything else** → keep both frames.

Text comparison matches tokens by **character similarity**, not equality, because OCR is
not stable across consecutive frames: the same watermark read as `preppy kitche` and then
`preppy kitcher` scores 0.33 under set-based word overlap — low enough to look like a
genuine content change, which was both creating duplicate candidates and blocking their
merge. It scores 1.00 under character matching, while `step one` vs `step two` correctly
stays at 0.33.

The text check is skipped when OCR is unavailable, degrading safely to hash-only
behaviour.

Measured across the corpus: the OCR-change trigger fires **2584 → 2172** times (16% fewer
candidates), and replaying the merge decision over all 4,163 stored frames keeps
**3,446 → 3,187** (a further 7.5% merged away).

### Redundancy-aware retrieval

Relevance re-rankers score frames independently, so several near-identical frames all
score well and fill the result slots. A greedy selection pass applies two tests at display
time, because **redundancy has two independent causes**:

- **Visual redundancy** — the same perceptual duplicate test used during extraction, for a
  static slide sampled twice.
- **Temporal redundancy** — a minimum time separation between the moments shown. Three
  frames returned for one question sat at 361.4 s, 362.0 s and 362.3 s and were *genuinely
  different pictures* (colour correlations of 0.04 and 0.09, where a true near-duplicate
  measures ~0.90) — a re-entry sequence going capsule, plasma flash, capsule inside one
  second. No duplicate threshold can merge those without also merging real scene changes,
  yet showing all three teaches the viewer nothing. That question now returns one frame.

The distinction matters for evaluation: visual redundancy is an extraction fault and is
fixed at extraction, temporal redundancy is a presentation fault and is fixed at display.
Reporting them as one number would hide both.

### Reproducible judgements

Relevance judging is sampled, so the same question could return two frames on one run and
three on the next — which would mean two study participants asking the same thing saw
different evidence. Three defences, in increasing order of strength:

| | |
|---|---|
| Fixed seed | Best-effort on the provider's side |
| Relative keep band | Frames within 2 points of the **best** score are kept, replacing two absolute tiers (≥7, else ≥5). That older rule put a cliff exactly where judges are least consistent: one frame drifting 7 → 6 emptied the strict tier and handed over to the fallback, turning one frame into three |
| Per-session memo | Keyed on judge, model, question and the exact candidate list, so retuning retrieval changes the key and cannot serve a stale result. The only mechanism that *guarantees* stability — and it cuts a repeat question from 17.8 s to 3.1 s |

### Retrieval abstention

Vector similarity is relative: it always returns the nearest moments, even for a
question the video never addresses. Both re-rankers report their best relevance score,
and frames are withheld only when **every judge that ran** scores its best candidate
≤ 3/10 ("a different subject"). Requiring unanimity keeps purely visual and purely
audio questions working, and no judgement means no abstention — so the behaviour
degrades safely when re-ranking is disabled.

---

## Quick start

### Requirements

- Python 3.10+
- An API key for the configured provider (see *Configuration*)
- FFmpeg on `PATH` (for audio extraction)
- Optional but strongly recommended for indexing: an NVIDIA GPU (see below)

### GPU acceleration

Indexing is dominated by OCR, and OCR on a CPU is slow — measured at roughly
**85 minutes for one ten-minute video**, which puts the full 15-video corpus near a day
of machine time. Every heavy stage (EasyOCR, Whisper, the local JinaCLIP-v2 embedder)
runs on a GPU when one is visible to PyTorch, and falls back to the CPU silently when it
is not.

*Silent* is the trap: the run still finishes, just many times slower, with nothing saying
why. Check which device each stage picked:

```bash
python check_gpu.py --benchmark
```

If it reports a CPU-only build of torch, replace it with the CUDA build **matching your
installed version**, so nothing changes but the compute backend:

```bash
pip install --upgrade "torch==2.12.0+cu126" "torchvision==0.27.0+cu126" --index-url https://download.pytorch.org/whl/cu126
```

Pick the `cuXXX` channel your driver supports (`nvidia-smi` reports the driver version);
CUDA 12.6 covers Turing and newer. Answer generation, re-ranking and the Gemini embedding
backend all run on remote APIs and are unaffected either way — the GPU only changes how
fast videos are *indexed*.

### Install

```bash
git clone https://github.com/Md-Imdadul-Hoque/Multimodal_Video_RAG-Thesis-.git
cd Multimodal_Video_RAG-Thesis-
python -m venv venv
venv\Scripts\activate          # Windows;  source venv/bin/activate on macOS/Linux
pip install -r requirements.txt
```

### Configure

Copy the template and fill in your own keys:

```bash
cp .env.example .env
```

```ini
OPENAI_API_KEY=sk-...
GOOGLE_API_KEY=...
EMBEDDING_PROVIDER=gemini      # gemini-embedding-2, multimodal
GEMINI_EMBED_MODEL=gemini-embedding-2
GEMINI_EMBED_DIM=3072
USE_LOCAL_EMBEDDINGS=false     # true → local JinaCLIP-v2 instead of an API
```

### Index videos and run

```bash
# Put .mp4 files in demo_videos/<category>/ then:
python prepare_demo.py         # extracts frames, runs OCR + Whisper, builds the index
streamlit run app.py
```

`prepare_demo.py` skips videos that are already processed, so adding a new video only
processes that video. If you change the **embedding model**, run `python reindex.py`
instead — it rebuilds the vectors while reusing existing frames, OCR and transcripts.

---

## Project structure

```
app.py                         Streamlit interface — all UI and orchestration
config.py                      Optional-dependency detection and feature flags

processors/
  video_processor.py           Frame extraction, duplicate merging, spans, transcription
  frame_extractor.py           Perceptual hashing, histograms, similarity measures
  ocr_processor.py             OCR behind one interface (EasyOCR / Tesseract / PaddleOCR)

rag/
  indexer.py                   Moment-document construction, index build / persist / load
  embeddings.py                Embedding backends (Gemini multimodal, JinaCLIP-v2, others)
  retriever.py                 Search, fusion, re-ranking, abstention, diversity selection
  generator.py                 Answer generation across LLM providers

utils/
  study_db.py                  SQLite store for the study (participants, ratings, playbacks)
  study_logger.py              Writes each event to the database and a JSONL mirror
  rate_limiter.py              Retry and pacing for API calls

demo_manager.py                Pre-processed video catalogue
prepare_demo.py                Batch indexing pipeline
reindex.py                     Rebuild vectors after an embedding-model change
analyze_study.py               Summarise the study into tables and a spreadsheet
study_data.py                  Inspect the study data, and clear test runs out of it
compare_extraction.py          Put two extraction runs side by side (before/after)
check_gpu.py                   Report which device each pipeline stage will use
test_dedup.py                  Deduplication demonstration on synthetic video
```

---

## Test corpus

The system is indexed over **15 videos across 6 genres** — 4,163 extracted key frames,
3,360 of them carrying on-screen text.

| Genre | Videos | What it stresses |
|---|---|---|
| Lecture slides | 3 | Dense on-screen text; slide-vs-slide discrimination |
| Whiteboard | 3 | Gradually appearing handwritten content |
| Documentary | 3 | Narration over changing scenes, little on-screen text |
| Conference talk | 2 | Speaker shots interleaved with slides |
| Cooking | 2 | Continuous hand motion over a static scene |
| News report | 2 | Rotating lower-third headlines |

The genres were chosen deliberately: each one breaks a different part of the pipeline.
Cooking videos stress motion-based duplicate detection, news reports stress the
OCR-change trigger, and documentaries stress retrieval when almost no on-screen text
exists.

---

## Configuration options

| Setting | Purpose |
|---|---|
| `EMBEDDING_PROVIDER` | `gemini` (multimodal API) or local JinaCLIP-v2 via `USE_LOCAL_EMBEDDINGS` |
| Text / image top-k | Retrieval depth per modality |
| Minimum score | Similarity floor for a candidate to be considered |
| Text / vision re-rank | Two independent LLM relevance judges |
| Out-of-scope abstention | Withhold frames when no moment is relevant |
| Duplicate merge threshold | Strictness of near-duplicate merging during extraction |
| Vector store | ChromaDB or FAISS |

Answer generation, re-ranking and embedding can each run on a different provider, which
is what allows the embedding model to be swapped and evaluated independently of the
generator.

---

## Evaluation instrumentation

The interface records its own evaluation data, so a study session needs no separate
rating sheet. A session runs **login → background questionnaire → the system**, and
cannot reach the system without passing through the first two.

Each answer is rated on **three** five-point scales rather than one, because an answer
can be correct and still unhelpful, and a participant can find an answer helpful while
not trusting it:

| Scale | Asked as |
|---|---|
| Correctness | How correct is this answer, as far as you can tell? |
| Trust | How much do you trust this answer? |
| Helpfulness | How helpful is it for what you asked? |

Everything lands in **SQLite** at `study_logs/study.db`:

| Table | One row per |
|---|---|
| `participants` | person, written at login |
| `background_answers` | background question answered |
| `interactions` | answer produced — **question, answer text**, video, category, abstention, latency, settings, and the three ratings |
| `retrieved_frames` | frame shown as evidence — rank, timestamp, on-screen span, its OCR text, whether it was played |
| `playbacks` | *Play this moment* click |

Both the question **and the generated answer** are stored. Without the answer text the
ratings cannot be interpreted afterwards, and nothing in the write-up can quote what the
system actually said. The frames shown are rows rather than a JSON blob, because the
evidence a frame carried is what the thesis argues about, so it needs to be countable,
joinable and filterable.

Five `v_` **views** ship with the database — `v_answers`, `v_frames`, `v_participants`,
`v_background` (one row per participant, wide) and `v_by_category`. They are pre-joined
and human-readable, so opening the file in [DB Browser for SQLite](https://sqlitebrowser.org/)
gives usable tables immediately with no SQL. They are recreated on every connection, and
the schema self-migrates, so an older database gains the new columns without losing data.

Every event is also appended to `study_logs/study_events.jsonl`. The mirror is deliberate:
a database can be corrupted by a bad shutdown or made unreadable by a mid-study schema
change, whereas an append-only log can be replayed into a fresh database afterwards.

```bash
python -m streamlit run app.py
```

Open `http://localhost:8501/?pid=P01` to pre-fill the participant code on the login page.
Afterwards, summarise the study:

```bash
python analyze_study.py --exclude-dev
```

This reports the three ratings overall and per category, the correctness-minus-trust gap,
abstention behaviour, playback usage, response times and the background questionnaire, and
writes a CSV plus a spreadsheet. If the database is missing it rebuilds it from the mirror
first. Both files hold participant codes, so `study_logs/` is git-ignored.

To see what is stored, or to clear practice runs before the real study begins:

```bash
python study_data.py              # what is stored right now
python study_data.py --show       # every answer, with its ratings
python study_data.py --delete P01 # remove one participant
python study_data.py --reset --yes
```

Deleting touches the database **and** the mirror, since the analysis rebuilds one from the
other, and writes a timestamped backup into `study_logs/backups/` first.

---

## Status

Active Master's thesis project. The retrieval pipeline and interface are functional and
in use; quantitative evaluation (retrieval precision, redundancy rate, abstention
accuracy) and a user study are in progress.

## Acknowledgements

Built with [LlamaIndex](https://www.llamaindex.ai/), [Streamlit](https://streamlit.io/),
[ChromaDB](https://www.trychroma.com/), [OpenCV](https://opencv.org/),
[EasyOCR](https://github.com/JaidedAI/EasyOCR) and
[Whisper](https://github.com/openai/whisper). Developed at the University of Bremen.
