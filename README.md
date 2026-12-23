# What's in That Frame?

**Multimodal Retrieval-Augmented Generation for Video Question Answering across Diverse Content Types**

Ask a question about a video in your own words and get a written answer **plus the
frames that support it**, each one playable from the moment it stands for. When the
video does not cover the question, the system says so and shows no frame.

<p align="center">
  <img src="docs/images/01-library.png" alt="The video library with seven categories of video" width="100%">
</p>

<p align="center">
  <em>Master's thesis · University of Bremen · Md Imdadul Hoque</em><br>
  <em>The application itself is called “What's in That Video”.</em>
</p>

---

## The problem

A user watches a 40-minute lecture and asks *"what were the two conditions for
convergence?"* A text-only RAG system can quote the transcript, but the answer lived on
a **slide**, and the transcript never says what was written there. Conversely, a purely
visual search returns frames that *look* similar to the question but have nothing to do
with what was being said.

This project treats a video as a sequence of **moments**. A moment is a key frame
together with the other signals from the same time:

| Signal | Source |
|---|---|
| What is written on screen | Text recognition on every kept frame (EasyOCR) |
| What is being said | Speech transcription with timestamps (Whisper), attached for every interval in which the frame's content was on screen |
| What is being shown | The frame itself, checked by a vision model and shown as evidence |

Because the search runs over moments rather than bare frames, a question about
something that was *said* returns the frame that was *on screen* while it was said,
not a visual lookalike from elsewhere in the video.

---

## What it does

- **Ask anything about a video.** Questions about on-screen text, spoken content or
  what is shown all work through the same interface.
- **Answers come with visual evidence.** Up to three frames appear under the answer,
  not just cited.
- **Every frame is playable.** *Play from 1:06* starts at the beginning of the sentence
  that was being spoken at that time, so the answer is grounded in time as well as in
  pixels.
- **It says when the video has no answer.** If a language model judging the retrieved
  text finds nothing relevant, no frame is shown and a notice says that the video does
  not cover the question.
- **No repeated frames.** A slide or scene that comes back is stored once and keeps every
  interval in which it was visible, and two frames that look alike or lie less than ten
  seconds apart are never shown together.
- **Seven kinds of video.** Lessons and lectures, how-to guides, sports, product reviews,
  talks and interviews, documentary and news, and vlogs, 105 videos in all.

---

## Walkthrough

### 1 · Choose a video

The library above groups the videos by kind, with a filter for each category and a
search over the titles. Opening a video leads to the watch-and-ask page.

### 2 · Watch and ask

The player sits beside the question panel. Three suggested questions give a starting
point, and any free-text question works. Enter asks, Shift and Enter start a new line.

![Watch and ask: the player beside the suggested questions and the question box](docs/images/02-watch-and-ask.png)

### 3 · Read the answer, see the evidence

The answer is written for the viewer, without frame numbers or timestamps in the text.
Below it, *Where this came from* shows the supporting frames, each with the time its
content first appeared and a **Play** button that plays the video inside the card. A
collapsible *Source of answer* panel gives the frame numbers and on-screen intervals for
anyone who wants the provenance.

![An answer with two supporting frames, each with a Play button](docs/images/03-answer-with-evidence.png)

*Asked of “10 Skills That Make You A Good Player”: two moments, played from 1:06 and 0:47.*

### 4 · Rate the answer

In the user study every answer was rated before the next question: its correctness,
the trust it deserves and how helpful it is on five-point scales, and for the frames
whether they were correctly retrieved and whether any of them were duplicates.

![The rating card: three five-point scales for the answer, two questions about the frames](docs/images/04-rating.png)

### 5 · When the video has no answer

If nothing in the video is relevant, no frame is shown rather than the nearest unrelated
one, and a notice says so. The written answer still states what the video does and does
not cover.

![A refusal: the answer explains that the video gives no calorie count, and no frame is shown](docs/images/05-refusal.png)

---

## How it works

<p align="center">
  <img src="docs/images/architecture.png" alt="The two phases of the system: processing each video once, and answering every question" width="88%">
</p>

*Left, the processing phase, once for each video. Right, the question phase, for every
question. The steps shaded in blue are those the thesis evaluates for its second research question.*

**Processing, once per video**

1. **Key-frame extraction.** A frame becomes a candidate whenever colour, motion or the
   text on screen changes, and at least every 2 seconds.
2. **Deduplication with spans.** Hash, colour and on-screen text decide whether a
   candidate repeats a kept frame. A repeat is not stored; it extends the *spans* of the
   frame it repeats.
3. **Text recognition** on every kept frame (EasyOCR) and **speech transcription** into
   timed segments (Whisper).
4. **Moment documents.** Each frame with its on-screen text and the speech within 8
   seconds of its spans.
5. **Embedding** with `gemini-embedding-2` (3,072 dimensions) into one Chroma index per
   video.

**Answering, every question (about 7 to 9 seconds)**

1. **Search** for the five nearest moments, refined by a keyword score.
2. **Two relevance judges** (`gpt-5.4`), one reading the moments' text and one looking at
   the frames, score each candidate from 0 to 10. Frames within 2 points of the best
   score, and at least 5, are kept.
3. **Refusal.** If the text judge's best score is 4 or lower, no frame is shown.
4. **Diversity selection** of up to three frames that do not look alike and lie at least
   10 seconds apart.
5. **Answer generation** by `gpt-5.4` from the retrieved text, the selected frames and the
   transcript (`gpt-5.4-mini` when no frame is shown).
6. **The answer is shown** with its Play buttons, and every answer, frame, rating and click
   is recorded for the study.

Three guides explain the system further:
[the pipeline in plain words](docs/SYSTEM_PIPELINE.md),
[the pipeline as a technical reference](docs/SYSTEM_PIPELINE_TECHNICAL.md), and
[how perceptual hashing works](docs/PERCEPTUAL_HASHING.md), with pictures.

---

## Technical highlights

These are the design decisions that required the most iteration and measurement.

### Temporal-coverage-preserving deduplication

Key-frame extraction on real video produces many near-identical frames: a static slide
sampled repeatedly, or a hand moving across an otherwise unchanged scene. Naively
discarding duplicates loses the speech spoken while that content was visible.

Instead, a duplicate is **merged** into the frame it matches, and the surviving frame's
`spans`, every interval it was on screen, are extended. The moment builder then attaches
all speech from every span, so a slide shown for 60 seconds is stored **once** but still
carries its full minute of narration.

<p align="center">
  <img src="docs/images/dedup-spans.png" alt="The duplicate test for a candidate frame, and a slide that is shown, replaced and shown again" width="88%">
</p>

Across the 105 videos, merging folded **4,510 reappearances** of content into frames that
were already kept, and every one of the 14,237 transcript segments stays attached to at
least one frame. Plain deduplication, which keeps only the time a frame first appeared,
would have left 838 segments (5.9 %) without a frame, and **31 % of the speech in lessons
and lectures**, where a slide stays on screen for minutes.

### Three-signal duplicate detection

A perceptual hash alone cannot decide whether two frames are the same content. Measured
on controlled scenes:

| Frame pair | pHash distance (of 64 bits) | Colour-histogram correlation | On-screen text |
|---|---|---|---|
| Same scene, foreground motion | 18–30 | ≈ 0.999 | unchanged |
| Different slide, same palette | 20–32 | ≈ 0.998 | **changed** |
| Genuinely different scene | ~34 | ≈ 0.0 | — |

Motion and a slide change flip a *similar* number of hash bits, so no single hash
threshold separates them, and colour cannot separate them either, since both sit near
0.998. **The on-screen text is the only discriminator**, so the rule says so explicitly
rather than weighting the three signals equally:

- **Text present and agreeing**: merge, with colour required only *not to contradict*
  it. An earlier version demanded a 0.98 colour correlation here and rejected a merge at
  0.9042 that the text had already confirmed: a hand and a slab of raw beef entering the
  shot moved the colour distribution far more than a threshold calibrated on synthetic
  slides allowed for.
- **No text on either frame**: colour is the only evidence and must clear the strict bar
  alone.
- **Anything else**: keep both frames.

Text comparison matches tokens by **character similarity**, not equality, because OCR is
not stable across consecutive frames: the same watermark read as `preppy kitche` and then
`preppy kitcher` scores 0.33 under set-based word overlap, low enough to look like a
genuine content change, which was both creating duplicate candidates and blocking their
merge. It scores 1.00 under character matching, while `step one` vs `step two` correctly
stays at 0.33.

The text check is skipped when OCR is unavailable, degrading safely to hash-only
behaviour.

Measured on the first corpus of 15 videos: the OCR-change trigger fires **2584 → 2172**
times (16% fewer candidates), and replaying the merge decision over all 4,163 stored
frames keeps **3,446 → 3,187** (a further 7.5% merged away).

### Redundancy-aware retrieval

Relevance judges score frames independently, so several near-identical frames can all
score well and fill the result slots. A greedy selection pass applies two tests at display
time, because **redundancy has two independent causes**:

- **Visual redundancy**: the same perceptual duplicate test used during extraction, for a
  static slide sampled twice.
- **Temporal redundancy**: frames from moments less than **10 seconds** apart. Three
  frames returned for one question sat at 361.4 s, 362.0 s and 362.3 s and were *genuinely
  different pictures* (colour correlations of 0.04 and 0.09, where a true near-duplicate
  measures ~0.90): a re-entry sequence going capsule, plasma flash, capsule inside one
  second. No duplicate threshold can merge those without also merging real scene changes,
  yet showing all three teaches the viewer nothing. That question now returns one frame.

In the offline evaluation, 408 answers to answerable questions received frames. Without
the selection, **118** of them would have shown two frames that look alike and **260** two
frames less than ten seconds apart. With it, none did.

The distinction matters for evaluation: visual redundancy is an extraction fault and is
fixed at extraction, temporal redundancy is a presentation fault and is fixed at display.
Reporting them as one number would hide both.

### Reproducible judgements

Relevance judging is sampled, so the same question could return two frames on one run and
three on the next, which would mean two study participants asking the same thing saw
different evidence. Three defences, in increasing order of strength:

| | |
|---|---|
| Fixed seed | Best-effort on the provider's side |
| Relative keep band | Frames within 2 points of the **best** score, and at least 5, are kept, replacing two absolute tiers (≥7, else ≥5). That older rule put a cliff exactly where judges are least consistent: one frame drifting 7 → 6 emptied the strict tier and handed over to the fallback, turning one frame into three |
| Per-session memo | Keyed on judge, model, question and the exact candidate list, so retuning retrieval changes the key and cannot serve a stale result. The only mechanism that *guarantees* stability, and it cuts a repeat question from 17.8 s to 3.1 s |

### Retrieval abstention

Vector similarity is relative: it always returns the nearest moments, even for a question
the video never addresses. The text judge therefore decides whether anything is shown.
If its best score for the five retrieved moments is **4 or lower**, the system shows no
frame and says that the video does not cover the question. Only the text judge decides,
because in tests before the study the vision judge could not tell answerable from
unanswerable questions, and the limit is 4 rather than 5 so that real questions are not
refused by mistake.

Over all 525 questions of the corpus, the system declined **84 of the 105** questions that
were written to be unanswerable and wrongly declined **12 of the 420** answerable ones.

A refusal hides the frames, not the answer: the answer is still written from the retrieved
text and the transcript. In the user study, participants rated even wrong refusals as
correct, so refusals have to be judged against the video and not by ratings.

---

## Quick start

### Requirements

- Python 3.10+
- An API key for the configured provider (see *Configuration*)
- FFmpeg on `PATH` (for audio extraction)
- Optional but strongly recommended for indexing: an NVIDIA GPU (see below)

### GPU acceleration

Indexing is dominated by OCR, and OCR on a CPU is slow: measured at roughly
**85 minutes for one ten-minute video**, which would mean about six days of computation
for the 16.7 hours of the corpus. Every heavy stage (EasyOCR, Whisper, the local
JinaCLIP-v2 embedder) runs on a GPU when one is visible to PyTorch, and falls back to the
CPU silently when it is not.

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
CUDA 12.6 covers Turing and newer. Answer generation, the judges and the Gemini embedding
backend all run on remote APIs and are unaffected either way: the GPU only changes how
fast videos are *indexed*.

### Install

```bash
git clone https://github.com/Md-Imdadul-Hoque/Multimodal_Video_RAG-Thesis.git
cd Multimodal_Video_RAG-Thesis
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
processes that video. `build_missing_indexes.py` builds only the indexes that are missing.
If you change the **embedding model**, run `python reindex.py` instead: it rebuilds the
vectors while reusing existing frames, OCR and transcripts.

---

## Project structure

```
app.py                         Streamlit interface: the study flow, the library, answers and ratings
config.py                      Optional-dependency detection and feature flags
dashboard.py                   The study data as a live page, updating itself
preflight.py                   Checks to run before a study session

processors/
  video_processor.py           Frame extraction, duplicate merging, spans, transcription
  frame_extractor.py           Perceptual hashing, histograms, similarity measures
  ocr_processor.py             OCR behind one interface (EasyOCR / Tesseract / PaddleOCR)

rag/
  indexer.py                   Moment-document construction, index build / persist / load
  embeddings.py                Embedding backends (Gemini multimodal, JinaCLIP-v2, others)
  retriever.py                 Search, relevance judges, refusal, diversity selection
  generator.py                 Answer generation
  prompts.py                   The answer prompt, in one place
  image_payload.py             Turns a stored frame into an image for the models

utils/
  study_db.py                  SQLite store for the study, with its tables and views
  study_logger.py              Writes each event to the database and a JSONL mirror
  background_questions.py      The background questions asked before a session
  rate_limiter.py              Retry and pacing for API calls

demo_manager.py                Pre-processed video catalogue
prepare_demo.py                Batch indexing pipeline
build_missing_indexes.py       Build the vector index only for videos that lack one
reindex.py                     Rebuild vectors after an embedding-model change
set_suggestions.py             Write the suggested questions of each video
analyze_study.py               Summarise the study into tables and a spreadsheet
study_data.py                  Inspect the study data, and clear test runs out of it
compare_models.py              Compare answer models on the same questions, with numbers
compare_extraction.py          Put two extraction runs side by side (before/after)
check_gpu.py                   Report which device each pipeline stage will use
test_dedup.py                  Deduplication demonstration on synthetic video
docs/                          The pipeline guides, the hashing guide and the study data guide
```

---

## Test corpus

The system is indexed over **105 videos in seven categories**, 15 per category,
16.7 hours in total, with **43,144 kept frames**.

| Category | Minutes | Kept frames | Frames with text | Speech |
|---|---:|---:|---:|---:|
| Lessons and lectures | 153 | 1,825 | 96.5 % | 97.1 % |
| Documentary and News | 145 | 6,227 | 92.2 % | 95.3 % |
| Product review | 152 | 5,876 | 73.9 % | 98.0 % |
| Vlog and influencer | 166 | 8,621 | 79.8 % | 92.7 % |
| How-to guides | 113 | 4,514 | 64.9 % | 84.8 % |
| Sports | 146 | 12,711 | 87.4 % | 79.6 % |
| Talks and interviews | 128 | 3,370 | 66.7 % | 96.8 % |
| **All** | **1,002** | **43,144** | **81.1 %** | **92.3 %** |

*Frames with text* is the share of kept frames on which text was recognised, and
*Speech* the share of the running time covered by transcribed speech.

The categories were chosen because each one stresses a different part of the pipeline.
Lessons keep slides on screen for minutes, so they keep the fewest frames per minute
(11.9) but carry the most text per frame (167 characters). Sports change the picture
constantly and keep the most frames per minute (87.2), with little text on each. Every
category has five questions per video with known answers, four that the video answers
and one that it does not.

---

## Configuration options

| Setting | Purpose |
|---|---|
| `EMBEDDING_PROVIDER` | `gemini` (multimodal API) or local JinaCLIP-v2 via `USE_LOCAL_EMBEDDINGS` |
| Text / image top-k | Retrieval depth per modality |
| Minimum score | Similarity floor for a candidate to be considered |
| Text / vision re-rank | The two LLM relevance judges |
| Out-of-scope abstention | Withhold frames when the text judge finds nothing relevant |
| Duplicate merge threshold | Strictness of near-duplicate merging during extraction |
| Vector store | ChromaDB or FAISS |

Answer generation, the judges and embedding can each run on a different provider, which
is what allows the embedding model to be swapped and evaluated independently of the
generator.

---

## Evaluation instrumentation

The interface records its own evaluation data, so a study session needs no paper forms.
A session runs **sign in with a participant code → privacy policy and consent → six
background questions → the system, in three categories → a short feedback window after
each category → the closing questionnaire**. The system cannot be reached without the
first three steps.

Every answer is rated before the next question (step 4 of the walkthrough). The closing
questionnaire has three parts: the Raw NASA-TLX with four of its six subscales on
21-point lines, the UEQ-S together with the UEQ+ scale *Trustworthiness of Content*, and
the intention to use the system again with a box for final comments.

![The first two parts of the closing questionnaire](docs/images/06-closing-questionnaire.png)

Everything lands in **SQLite** at `study_logs/study.db`:

| Table | One row per |
|---|---|
| `participants` | person, written at sign in |
| `background_answers` | background question answered |
| `interactions` | answer produced: **question, answer text**, video, category, refusal, latency, settings and the five ratings |
| `retrieved_frames` | frame shown as evidence: rank, timestamp, on-screen span, its OCR text, whether it was played |
| `playbacks` | *Play* click |
| `category_feedback` | feedback window answered after a category |
| `post_study_answers` | answer in the closing questionnaire |

Both the question **and the generated answer** are stored. Without the answer text the
ratings cannot be interpreted afterwards, and nothing in the write-up can quote what the
system actually said. The frames shown are rows rather than a JSON blob, because the
evidence a frame carried is what the thesis argues about, so it needs to be countable,
joinable and filterable.

Eight `v_` **views** ship with the database, among them `v_answers`, `v_frames`,
`v_participants`, `v_background`, `v_post_study`, `v_category_feedback` and
`v_by_category`. They are pre-joined and human-readable, so opening the file in
[DB Browser for SQLite](https://sqlitebrowser.org/) gives usable tables immediately with
no SQL. They are recreated on every connection, and the schema self-migrates, so an older
database gains the new columns without losing data.

Every event is also appended to `study_logs/study_events.jsonl`. The mirror is deliberate:
a database can be corrupted by a bad shutdown or made unreadable by a mid-study schema
change, whereas an append-only log can be replayed into a fresh database afterwards.

```bash
python preflight.py                                  # checks before a session
python -m streamlit run app.py
python -m streamlit run dashboard.py --server.port 8600   # watch the data arrive
```

Open `http://localhost:8501/?pid=P01` to pre-fill the participant code on the sign-in page.
Afterwards, summarise the study:

```bash
python analyze_study.py --exclude-dev
```

To see what is stored, or to clear practice runs before the real study begins:

```bash
python study_data.py              # what is stored right now
python study_data.py --show       # every answer, with its ratings
python study_data.py --delete P01 # remove one participant
python study_data.py --reset --yes
```

Deleting touches the database **and** the mirror, since the analysis rebuilds one from the
other, and writes a timestamped backup into `study_logs/backups/` first. Both files hold
participant codes, so `study_logs/` is git-ignored. [docs/STUDY_DATA.md](docs/STUDY_DATA.md)
explains every table, view and command.

---

## Known limitations

A review of the code after the study found five faults in the version the participants
used. They are documented with their evidence in
[the technical reference, section 8](docs/SYSTEM_PIPELINE_TECHNICAL.md):

- **The frames were found through their text alone.** The frame vectors were stored, but
  the search did not reach them. The frames still reached the vision judge and the answer
  model.
- **The answer model also receives the whole transcript**, so an answer can use any
  spoken sentence of the video, not only the retrieved moments.
- **The text judge reads only the first 400 characters of each moment.** On-screen text
  comes before speech, so the judge saw only part of the speech in 26.9 % of the moments
  with speech, and none of it in 2.5 %.
- **A failure during the search looks like a refusal**: no frame is shown, and the log
  records it as one.
- **A small loop in extraction** stored the same slide again every few seconds in some
  videos. Diversity selection removed these copies before anyone saw them.

---

## Status

The thesis will be submitted in December 2026. The user study, with 15 participants who
asked 320 questions in October 2026, and an offline evaluation over all 525 corpus
questions are complete. Participants rated the correctness of the answers at **4.44 out
of 5**, judged the frames fully correct for **75 %** of the answers with evidence, and
played the cited moment for **70 %** of the answers with frames.

The code the participants used carries the tag
[`study-version`](https://github.com/Md-Imdadul-Hoque/Multimodal_Video_RAG-Thesis/tree/study-version).
`main` adds the redesigned interface shown above, a fix in how session time is counted,
and the documentation; the pipeline itself is unchanged.

## Acknowledgements

Built with [LlamaIndex](https://www.llamaindex.ai/), [Streamlit](https://streamlit.io/),
[ChromaDB](https://www.trychroma.com/), [OpenCV](https://opencv.org/),
[EasyOCR](https://github.com/JaidedAI/EasyOCR) and
[Whisper](https://github.com/openai/whisper), with answers and judgements by OpenAI's
`gpt-5.4` and embeddings by Google's `gemini-embedding-2`. Developed at the Digital Media
Lab of the University of Bremen.
