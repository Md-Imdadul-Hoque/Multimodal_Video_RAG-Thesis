# What's in That Frame: the system pipeline from video file to answer (technical reference)

> This is the detailed version, with every file, function and line number. For an easy introduction, read [SYSTEM_PIPELINE.html](SYSTEM_PIPELINE.html) first.

A complete technical walk through the multimodal video RAG system in `D:\RAG_openai_gemini`: how a video becomes searchable moments, how a question finds the exact frame, its on-screen text and its speech, and how the answer and the evidence reach the screen.

| | |
|---|---|
| Code state | commit `7999083` on `main`, plus the uncommitted edits in `app.py` and `utils/study_logger.py` (31 October 2026). Every line number refers to this state. |
| Libraries | `llama_index.core` 0.14.22, `chromadb` 1.5.9, EasyOCR, openai-whisper `base`, `google-genai` |
| Models in use | `gemini-embedding-2` (3072 dimensions) for all vectors. `gpt-5.4` for both relevance judges and for answers with frames, `gpt-5.4-mini` for answers without frames |
| Running example | the lecture *Cybersecurity Fundamentals, Understanding Cybersecurity Basics* in `demo_data/lecture_slides/cybersecurity_fundamentals___understanding_cybersecurity_basics___cybersecurity_course/`: 85 frames, 80 with on-screen text, 156 speech segments, about 15 minutes |
| Measured | Everything marked *measured* was run on 31 October 2026. The two example questions in section 6 went through the real pipeline (about 15 API calls in all). All other checks were local and made no API call. |

**How to read it.** Each part starts with a figure and explains it underneath. `file.py:120-140` means file and line range. **⚠ ISSUE** marks behaviour that differs from what the code or the thesis intends, with the evidence. **⚠ UNCLEAR** marks something the code alone cannot settle.

> **Four findings came out of writing this document.** They matter for the thesis text and are explained in [section 8](#8-weak-points-duplicate-frames-bugs-and-dead-code).
> 1. **The image vectors are never used at question time.** All 46,884 frame-image vectors are on disk, and none of them is loaded when a video is opened. Loading them would not be enough either: with Chroma as the text store, LlamaIndex records no node ids, so its image search finds nothing even in a freshly built index. The search therefore runs on moment text alone (OCR plus speech), in the user study as well. See [3f](#3f-indexing-and-storage) and [⚠ ISSUE 1](#issue-1).
> 2. **Every answer prompt carries the whole transcript**, not just the retrieved moments: 37,777 characters for the example video. See [5d](#5d-context-construction) and [⚠ ISSUE 2](#issue-2).
> 3. **A failure inside retrieval is logged as a refusal.** One refusal in the study took 2.68 s, too fast for both judges to have run. See [⚠ ISSUE 3](#issue-3).
> 4. **A loop in duplicate detection saves the same slide again every 3 seconds.** 529 frames in the corpus practically repeat both the picture and the text of an earlier frame. See [3b](#3b-duplicate-detection-and-on-screen-spans).

## Contents

1. [The big picture](#1-the-big-picture)
2. [Folder and module map](#2-folder-and-module-map)
3. [Ingestion pipeline](#3-ingestion-pipeline): [3a frames](#3a-frame-extraction), [3b duplicates](#3b-duplicate-detection-and-on-screen-spans), [3c OCR](#3c-ocr), [3d audio](#3d-audio-and-speech-recognition), [3e embeddings](#3e-embeddings), [3f indexing and storage](#3f-indexing-and-storage)
4. [Data model and time alignment](#4-data-model-and-time-alignment)
5. [Query pipeline](#5-query-pipeline): [5a question](#5a-query-processing), [5b retrieval](#5b-retrieval-and-score-fusion), [5c frame selection](#5c-frame-selection), [5d context](#5d-context-construction), [5e LLM call](#5e-the-llm-call), [5f rendering](#5f-rendering-playback-and-logging)
6. [Worked example, end to end](#6-worked-example-end-to-end)
7. [Configuration reference](#7-configuration-reference)
8. [Weak points, duplicate frames, bugs and dead code](#8-weak-points-duplicate-frames-bugs-and-dead-code)
9. [Glossary](#9-glossary)

### Figure 0. Legend used in every flowchart

```mermaid
flowchart LR
    P["Processing step<br/>function or method"]:::proc
    D[("Data store<br/>file, folder, database")]:::store
    X{{"External model or API"}}:::ext
    Q{"Decision"}:::dec
    U(["Person or user interface"]):::ui
    O[/"Data passed along"/]:::data
    I["⚠ Issue or unused path"]:::issue
    P --> D
    X -.->|"dashed arrow: call over the network"| Q
    classDef proc fill:#E8F0FE,stroke:#1A73E8,color:#0B2E59
    classDef store fill:#FEF7E0,stroke:#B06000,color:#4A2C00
    classDef ext fill:#FCE8E6,stroke:#C5221F,color:#5C0B07
    classDef dec fill:#E6F4EA,stroke:#137333,color:#0B3D1C
    classDef ui fill:#F3E8FD,stroke:#8430CE,color:#3B0F66
    classDef data fill:#F1F3F4,stroke:#5F6368,color:#202124
    classDef issue fill:#FFF4E5,stroke:#E8710A,color:#5C2B00,stroke-dasharray:4 3
```

Blue rectangles are code, amber cylinders are stored data, red hexagons are models or remote APIs, green diamonds are decisions, purple stadiums are people and the interface, grey parallelograms are data in flight, and dashed orange boxes mark a problem. Sequence diagrams and timelines use Mermaid's own shapes.

---

## 1. The big picture

### Figure 1. Architecture: offline ingestion, the per-video folder, online question answering

```mermaid
flowchart LR
    subgraph OFF["A. Offline, once per video: prepare_demo.py"]
        direction TB
        V[("demo_videos/[category]/*.mp4")]:::store
        PV["prepare_demo.process_video"]:::proc
        VP["VideoProcessor.process_uploaded_video<br/>key frames, duplicates, OCR, speech"]:::proc
        OCR{{"EasyOCR, English<br/>local, GPU if available"}}:::ext
        WH{{"Whisper base, local"}}:::ext
        SV["demo_manager.save_demo_data"]:::proc
        IX["indexer.create_multimodal_index"]:::proc
        GE1{{"Gemini API<br/>gemini-embedding-2"}}:::ext
        V --> PV --> VP
        OCR --> VP
        WH --> VP
        VP --> SV --> IX
        GE1 -.-> IX
    end
    subgraph DISK["B. One folder per video"]
        direction TB
        FR[("frames/frame_NNNN.png")]:::store
        FM[("frame_metadata.json<br/>timestamps, spans, pHash, OCR")]:::store
        TS[("transcription_segments.json<br/>transcription.txt")]:::store
        VF[("video.mp4")]:::store
        CH[("chroma_db/<br/>moment text vectors")]:::store
        IS[("index_store/<br/>docstore, image vectors")]:::store
        FR ~~~ FM ~~~ TS ~~~ VF ~~~ CH ~~~ IS
    end
    subgraph ON["C. Online, per question: app.py in Streamlit"]
        direction TB
        U(["Participant in the browser"]):::ui
        LV["_load_demo_video"]:::proc
        RQ["_run_query"]:::proc
        RC["retriever.retrieve_context<br/>search, judges, refusal, diversity"]:::proc
        GE2{{"Gemini API<br/>query embedding"}}:::ext
        OA{{"OpenAI API<br/>gpt-5.4 judges and answer"}}:::ext
        GEN["ResponseGenerator.generate"]:::proc
        RA["_render_answer_section"]:::proc
        SL[("study_logs/<br/>study.db, study_events.jsonl")]:::store
        U --> LV --> RQ --> RC --> GEN --> RA
        GE2 -.-> RC
        OA -.-> RC
        OA -.-> GEN
        RQ --> SL
    end
    OFF ==>|"writes, once"| DISK
    DISK ==>|"read when a<br/>video is opened"| ON
    classDef proc fill:#E8F0FE,stroke:#1A73E8,color:#0B2E59
    classDef store fill:#FEF7E0,stroke:#B06000,color:#4A2C00
    classDef ext fill:#FCE8E6,stroke:#C5221F,color:#5C0B07
    classDef dec fill:#E6F4EA,stroke:#137333,color:#0B3D1C
    classDef ui fill:#F3E8FD,stroke:#8430CE,color:#3B0F66
    classDef data fill:#F1F3F4,stroke:#5F6368,color:#202124
    classDef issue fill:#FFF4E5,stroke:#E8710A,color:#5C2B00,stroke-dasharray:4 3
```

The system has two lives that never run at the same time.

**Offline (A), once per video.** `prepare_demo.py` walks `demo_videos/`, where every subfolder is a category. For each new video it extracts key frames, removes duplicates while remembering when their content was on screen, reads the on-screen text with EasyOCR and transcribes the speech with Whisper. It then saves everything into one folder per video (B) and builds the vector index, which costs two Gemini embedding calls per frame. This is slow (OCR alone took about 85 minutes per ten-minute video on a CPU, `processors/ocr_processor.py:30-33`) and happened before the study.

**The per-video folder (B)** is the contract between the two lives. Nothing at question time looks at the video file except the player.

**Online (C), per question.** When a participant opens a video, `_load_demo_video` reads the folder and opens the saved index. When they ask, `_run_query` calls `retrieve_context`, which embeds the question (Gemini), searches the moment vectors (Chroma), lets two `gpt-5.4` judges re-rank the candidates, may refuse, and picks at most three diverse frames. `ResponseGenerator.generate` writes the answer with `gpt-5.4`, the interface shows it with the frames and their play buttons, and `study_logger` records it.

**The key idea.** The system never searches the picture alone. Each key frame becomes a *moment*: its OCR text plus every sentence spoken within 8 seconds of the time its content was on screen ([3f](#3f-indexing-and-storage)). A question about something *said* therefore finds the frame that was *visible* while it was said. The frames shown with an answer are chosen at indexing time. At question time the system only ranks, filters and displays frames that already exist.

---

## 2. Folder and module map

### Figure 2. The repository as a tree: what each file holds

```mermaid
flowchart LR
    R[("D:/RAG_openai_gemini")]:::store
    R --> A1["app.py<br/>Streamlit app, about 7,400 lines:<br/>study flow, _run_query, rendering"]:::proc
    R --> A2["prepare_demo.py<br/>batch ingestion of demo_videos/"]:::proc
    R --> A3["demo_manager.py<br/>scan, save and load a video folder"]:::proc
    R --> A4["config.py<br/>.env, optional libraries, OCR engine"]:::proc
    R --> A5["set_suggestions.py<br/>curated questions per video"]:::proc
    R --> P[("processors/")]:::store
    P --> P1["video_processor.py<br/>VideoProcessor"]:::proc
    P --> P2["frame_extractor.py<br/>ImprovedFrameExtractor"]:::proc
    P --> P3["ocr_processor.py<br/>OCRProcessor"]:::proc
    R --> G[("rag/")]:::store
    G --> G1["embeddings.py<br/>setup_embedding_model"]:::proc
    G --> G2["indexer.py<br/>moments, build, save, load"]:::proc
    G --> G3["retriever.py<br/>retrieve_context"]:::proc
    G --> G4["prompts.py<br/>DEFAULT_PROMPT"]:::proc
    G --> G5["generator.py<br/>ResponseGenerator"]:::proc
    G --> G6["image_payload.py<br/>image_data_url"]:::proc
    R --> U[("utils/")]:::store
    U --> U1["rate_limiter.py<br/>APIRateLimiter"]:::proc
    U --> U2["study_logger.py, study_db.py<br/>JSONL mirror and SQLite v7"]:::proc
    R --> D1[("demo_videos/[category]/<br/>input videos")]:::store
    R --> D2[("demo_data/[category]/[video]/<br/>the processed corpus")]:::store
    R --> D3[("study_logs/<br/>participant data, git-ignored")]:::store
    R --> D4[(".env<br/>API keys, never commit")]:::store
    classDef proc fill:#E8F0FE,stroke:#1A73E8,color:#0B2E59
    classDef store fill:#FEF7E0,stroke:#B06000,color:#4A2C00
```

Further scripts in the root (`reindex.py`, `build_missing_indexes.py`, `study_data.py`, `analyze_study.py`, `dashboard.py`, `preflight.py` and others) maintain the corpus or analyse the study and are not part of the question pipeline. Who calls whom is in the *Called by* column below and in Figure 1.

The code splits by phase. `processors/` only runs offline (or in the facilitator's upload tab), `rag/` holds everything about vectors, judging and answering, and `app.py` is the only entry point a participant ever touches.

| Folder / file | Purpose | Called by | Called when | Reads from | Writes to |
|---|---|---|---|---|---|
| `prepare_demo.py` | Batch ingestion: finds new videos, runs the processor, saves, indexes (`process_video`, `prepare_demo.py:337-426`) | you, on the command line | before the study, after adding videos | `demo_videos/[category]/*.mp4`, `.env` | `demo_data/_temp/[video]/` (scratch), then `demo_data/[category]/[video]/` |
| `processors/video_processor.py` | `VideoProcessor`: frame loop, duplicate merging, OCR calls, Whisper, per-frame text files | `prepare_demo.process_video`, the upload tab in `app.py` | once per video | the video file | frames, `text_data/`, `all_frames_text_content.txt`, `frames_data.json`, `*_audio.wav` in the scratch folder |
| `processors/frame_extractor.py` | `ImprovedFrameExtractor`: histograms, pixel difference, pHash, Hamming distance, fuzzy text similarity | `VideoProcessor`, `retriever._FrameVisuals` | every decoded frame (offline), every display candidate (online) | frames in memory or on disk | nothing |
| `processors/ocr_processor.py` | `OCRProcessor`: EasyOCR reader, dark-frame retry | `VideoProcessor.ocr_processor` (created on first use, `video_processor.py:106-110`) | about once per second of video, plus once per saved frame | frame arrays and PNG files | a temporary `*_ocr_preprocessed.png` for dark frames, deleted after use |
| `demo_manager.py` | `scan_demo_videos` (library), `save_demo_data`, `load_demo_data` | `prepare_demo.py`, `app.py` | saving after processing, every library render, every video open | `demo_data/` | the per-video folder |
| `rag/embeddings.py` | `setup_embedding_model` picks the embedder from `.env`, `_build_gemini_multimodal_embedding` wraps `gemini-embedding-2` | `app._init_state`, `prepare_demo.py` at import | app start, ingestion start | `.env` | the global `llama_index.core.Settings.embed_model` |
| `rag/indexer.py` | `_build_documents` (moments), `create_multimodal_index`, `load_persisted_index` | `prepare_demo.process_video`, `app._load_demo_video` | indexing (offline), opening a video (online) | frame records, speech segments, saved index | `chroma_db/`, `index_store/` |
| `rag/retriever.py` | `retrieve_context`: vector search, keyword score, two judges, refusal, diversity | `app._run_query` | every question | Chroma, `frame_metadata`, frame PNGs | per-session judge memo in `st.session_state["_rerank_cache"]` |
| `rag/prompts.py` | `DEFAULT_PROMPT`, the answer template (`prompts.py:13-32`) | `app._run_query` | every question | | |
| `rag/generator.py` | `ResponseGenerator`: routes to OpenAI, GWDG, Gemini or Mistral | `app._run_query` | every question | frame PNGs | |
| `rag/image_payload.py` | `image_data_url`: 1024 px JPEG data URLs, cached | vision judge, generator | every judged or attached frame | frame PNGs | in-memory LRU cache |
| `utils/rate_limiter.py` | `APIRateLimiter`: 15 requests per minute, retry on rate errors | `ResponseGenerator` only | every answer | | |
| `utils/study_logger.py`, `utils/study_db.py` | write every study event twice (JSONL and SQLite schema v7) | `app.py` | every answer, rating, play click, questionnaire | | `study_logs/study_events.jsonl`, `study_logs/study.db` |
| `config.py` | loads `.env`, detects which optional libraries exist, picks the OCR engine (EasyOCR first) | every module that imports it | import time | `.env` | |
| `demo_data/` | the processed corpus, one folder per video | `demo_manager`, `indexer`, `app.py` | always | | |
| `study_logs/` | participant data, git-ignored, stays on university machines | `study_logger`, analysis scripts | study sessions | | |

---

## 3. Ingestion pipeline

### Figure 3. From a video file to a searchable folder (`prepare_demo.py`)

```mermaid
flowchart TB
    S(["python prepare_demo.py"]):::ui
    L["acquire_lock<br/>demo_data/_temp/prepare_demo.lock"]:::proc
    SC["scan_videos<br/>demo_videos/[category]/*.mp4 .avi .mov .mkv .webm<br/>folder name from _ascii_folder_name"]:::proc
    D1{"is_already_processed?<br/>demo_metadata.json exists AND<br/>index_store/ is not empty"}:::dec
    SK["skip this video"]:::proc
    PV["process_video"]:::proc
    TMP[("scratch folder<br/>demo_data/_temp/[video]/")]:::store
    PU["VideoProcessor.process_uploaded_video<br/>writes temp_video.mp4 into the scratch folder"]:::proc
    EF["extract_frames_with_ocr<br/>key frames, duplicates, OCR (3a to 3c)"]:::proc
    GT["generate_frame_text_documents<br/>text_data/, all_frames_text_content.txt, frames_data.json<br/>never read again"]:::issue
    AU["extract_audio_transcription<br/>moviepy + Whisper (3d)"]:::proc
    SV["save_demo_data<br/>copy frames and video, write the JSON files"]:::proc
    D2{"every frame file still there?"}:::dec
    RM["RuntimeError, partial folder deleted,<br/>video counted as failed"]:::issue
    OUT[("demo_data/[category]/[video]/")]:::store
    IX["create_multimodal_index<br/>chroma, persist_dir = video folder (3e, 3f)"]:::proc
    CL["delete demo_data/_temp/"]:::proc
    SUGG["after all videos: set_suggestions.main<br/>restores the curated questions"]:::proc
    REL["release_lock (also on Ctrl+C)"]:::proc
    S --> L --> SC --> D1
    D1 -->|"yes"| SK
    D1 -->|"no"| PV --> PU
    PU --> TMP
    PU --> EF --> GT --> AU --> SV --> D2
    D2 -->|"no"| RM
    D2 -->|"yes"| OUT --> IX --> CL --> SUGG --> REL
    classDef proc fill:#E8F0FE,stroke:#1A73E8,color:#0B2E59
    classDef store fill:#FEF7E0,stroke:#B06000,color:#4A2C00
    classDef dec fill:#E6F4EA,stroke:#137333,color:#0B3D1C
    classDef ui fill:#F3E8FD,stroke:#8430CE,color:#3B0F66
    classDef issue fill:#FFF4E5,stroke:#E8710A,color:#5C2B00,stroke-dasharray:4 3
```

**What.** `prepare_demo.main` (`prepare_demo.py:471-538`) is a command-line batch job. It takes a lock so two runs cannot delete each other's frames (`acquire_lock`, `prepare_demo.py:432-461`, released in a `finally` at `541-548`), lists every video under `demo_videos/[category]/`, and processes only those that are not yet *both* saved and indexed (`is_already_processed`, `317-334`). A video whose indexing failed is therefore picked up again on the next run.

**How the app code runs on the command line.** The processing code is shared with the app and calls `st.info`, `st.progress` and so on. `prepare_demo.py:51-104` replaces the `streamlit` module with a stub that prints instead, before any project module is imported. The same stub makes `rag/indexer.py` fall back to a plain function where it would use `st.cache_resource` (`indexer.py:278-289`).

**Order of work for one video** (`process_video`, `prepare_demo.py:337-426`):

1. A `VideoProcessor` gets the scratch folder `demo_data/_temp/[video]/` (`set_output_folder`). The class `FW` reads the whole video into memory and imitates an uploaded file.
2. `process_uploaded_video` (`video_processor.py:137-207`) clears loose files in the scratch folder, writes the video back out as `temp_video.mp4`, and runs, in this order: frame extraction with OCR (progress 0.1 to 0.5), the per-frame text files (0.6), audio transcription (0.7). Its defaults are the values used for the whole corpus: `hist_threshold=0.7`, `diff_threshold=15.0`, `min_interval=0.3` s, `max_interval=2.0` s, `extract_method="hybrid"`, `ocr_check_interval_sec=1.0`, `ocr_text_change_threshold=0.6`, `dedup_hash_threshold=4` (`video_processor.py:141-148`). The defaults written on `extract_frames_with_ocr` itself (0.5 s and 5.0 s) are always overridden.
3. `save_demo_data` (`demo_manager.py:304-380`) copies every frame into `frames/` and rewrites each record's `file_path` to the new absolute path, copies the source video to `video.mp4`, and writes `frame_metadata.json`, `transcription.txt`, `transcription_segments.json` and `demo_metadata.json`. If a single frame file has vanished it raises, and `process_video` deletes the half-written folder (`prepare_demo.py:390-400`).
4. `create_multimodal_index` embeds and stores everything ([3e](#3e-embeddings), [3f](#3f-indexing-and-storage)).
5. The scratch folder is deleted. After the last video, `set_suggestions.main` writes the curated per-video questions back into `demo_metadata.json`, because step 3 replaced them with the category defaults (`prepare_demo.py:517-528`).

The facilitator's upload tab in `app.py` (`_render_upload_tab`, `app.py:6834`) runs the same `process_uploaded_video` on an uploaded file, so ingestion behaves identically in both places.

### 3a. Frame extraction

#### Figure 4. Does this decoded frame become a candidate key frame?

```mermaid
flowchart TB
    R["cap.read(): next decoded frame n<br/>time t = n / fps"]:::proc
    F{"first frame?"}:::dec
    SF[/"candidate, reason first_frame"/]:::data
    M["hist_sim: correlation of 64-bin HSV histograms,<br/>this frame vs. the last saved or merged frame<br/>pixel_diff: mean absolute grey difference,<br/>this frame vs. the previous decoded frame"]:::proc
    G1{"at least 0.3 s<br/>since the last save?"}:::dec
    H{"hist_sim < 0.7<br/>or pixel_diff > 15?"}:::dec
    SH[/"candidate, reason hist:x and/or diff:y"/]:::data
    HB{"at least 2.0 s<br/>since the last save?"}:::dec
    SM[/"candidate, reason max_interval (heartbeat)"/]:::data
    O1{"OCR on, 1.0 s since the last OCR check,<br/>and some earlier frame had text?"}:::dec
    OC["OCRProcessor.extract_text_from_array<br/>EasyOCR in memory, confidence > 0.3"]:::proc
    O2{"text found and text_similarity<br/>to the last saved text < 0.6?"}:::dec
    SO[/"candidate, reason ocr_change (x)<br/>the OCR result is kept for reuse"/]:::data
    N["not a candidate, next frame"]:::proc
    DD["duplicate check, Figure 5"]:::proc
    R --> F
    F -->|"yes"| SF --> DD
    F -->|"no"| M --> G1
    G1 -->|"no"| N
    G1 -->|"yes"| H
    H -->|"yes"| SH --> DD
    H -->|"no"| HB
    HB -->|"yes"| SM --> DD
    HB -->|"no"| O1
    O1 -->|"no"| N
    O1 -->|"yes"| OC --> O2
    O2 -->|"yes"| SO --> DD
    O2 -->|"no"| N
    classDef proc fill:#E8F0FE,stroke:#1A73E8,color:#0B2E59
    classDef dec fill:#E6F4EA,stroke:#137333,color:#0B3D1C
    classDef data fill:#F1F3F4,stroke:#5F6368,color:#202124
```

**What.** `VideoProcessor.extract_frames_with_ocr` (`video_processor.py:231-541`) decodes *every* frame with OpenCV (`cv2.VideoCapture`, no frame skipping) and decides for each one whether it is a *candidate*. A candidate is not saved yet. It first has to pass the duplicate check of Figure 5. There are four triggers, checked in this order (`video_processor.py:336-385`):

| Trigger | Condition | Why it exists |
|---|---|---|
| `first_frame` | frame 0 | something to compare against |
| scene change, `hist:` / `diff:` | at least `min_interval` = 0.3 s since the last save, and HSV histogram correlation < 0.7 **or** mean grey pixel difference > 15 | cuts and slide changes |
| `max_interval` | 2.0 s since the last save and nothing else fired | a heartbeat, so slow changes (a pan, writing on a board) are sampled at least every 2 s |
| `ocr_change` | no other trigger, 1.0 s since the last OCR check, and the on-screen words differ from the last saved text (similarity < 0.6) | a news ticker or a slide build changes a small region, which the global measures miss |

**Two different baselines.** The histogram is compared with the *last saved or merged* frame (`prev_hist` is only updated at `video_processor.py:471`, `520` and `523-524`), so slow drift accumulates until it crosses 0.7. The pixel difference is compared with the *immediately previous decoded* frame (`prev_frame`, line `522`), so it catches sudden jumps. The helpers are `ImprovedFrameExtractor.calculate_histogram` (64 bins per HSV channel, `frame_extractor.py:21-30`), `histogram_difference` (OpenCV `HISTCMP_CORREL`, 1.0 = identical, `32-35`) and `calculate_frame_difference` (`37-42`).

**The OCR trigger** (`video_processor.py:365-383`) runs EasyOCR on the frame in memory (`extract_text_from_array`, [3c](#3c-ocr)) at most once per second of video and only between 0.3 s and 2.0 s after a save, because at 2.0 s the heartbeat fires first. It compares the words with `last_saved_ocr_text` using the fuzzy word overlap of [3c](#3c-ocr). The OCR result is stored in `self._cached_speculative_ocr`, so a frame that ends up saved is not read twice.

**When.** Once per video, offline. **Cost.** A histogram and a grey difference for every decoded frame, plus at most one OCR pass per second. OCR dominates.

**Example.** The 85 frames of the cybersecurity lecture were saved for these reasons: 47 `ocr_change`, 21 scene change (histogram and/or pixel difference), 16 `max_interval`, 1 `first_frame` (*measured* from `frame_metadata.json`). On a slide lecture the text trigger does most of the work, because a bullet appearing on a slide barely moves the global measures.

### 3b. Duplicate detection and on-screen spans

#### Figure 5. Is the candidate new content, or content that was already saved?

```mermaid
flowchart TB
    C[/"candidate frame at time t"/]:::data
    PH["compute_phash: 32x32 grey, DCT,<br/>8x8 lowest frequencies vs. their median = 64 bits<br/>compact_histogram: 8x8x8 HSV bins"]:::proc
    NH["nearest_hash: Hamming distance to EVERY saved frame,<br/>keep the smallest (on a tie, the oldest frame wins)"]:::proc
    T1{"distance ≤ 4?<br/>tier 1"}:::dec
    T2{"distance ≤ 28<br/>and OCR on?"}:::dec
    CF{"colour correlation with<br/>that frame ≥ 0.80?"}:::dec
    TX["OCR of the candidate:<br/>reuse the cached result, or run EasyOCR now"]:::proc
    BT{"which of the two<br/>frames carry text?"}:::dec
    C98{"colour ≥ 0.98?"}:::dec
    TS{"text_similarity ≥ 0.6?"}:::dec
    DUP[/"duplicate of the nearest frame"/]:::data
    NEW[/"new content"/]:::data
    BE{"banner exception:<br/>reason is ocr_change and its text differs<br/>from the matched frame (< 0.6)?"}:::dec
    MG["MERGE: extend the matched frame's spans<br/>gap ≤ 4 s: stretch the last span to t<br/>gap > 4 s: open a new span [t, t]<br/>no file, no OCR"]:::proc
    SV["SAVE: frame_NNNN.png, OCR (reuse or run),<br/>new record with spans [[t, t]] and the pHash"]:::proc
    C --> PH --> NH --> T1
    T1 -->|"yes"| DUP
    T1 -->|"no"| T2
    T2 -->|"no"| NEW
    T2 -->|"yes: gray zone"| CF
    CF -->|"no"| NEW
    CF -->|"yes"| TX --> BT
    BT -->|"neither"| C98
    BT -->|"both"| TS
    BT -->|"only one"| NEW
    C98 -->|"yes"| DUP
    C98 -->|"no"| NEW
    TS -->|"yes"| DUP
    TS -->|"no"| NEW
    DUP --> BE
    BE -->|"yes"| SV
    BE -->|"no"| MG
    NEW --> SV
    classDef proc fill:#E8F0FE,stroke:#1A73E8,color:#0B2E59
    classDef dec fill:#E6F4EA,stroke:#137333,color:#0B3D1C
    classDef data fill:#F1F3F4,stroke:#5F6368,color:#202124
```

**What.** Every candidate is compared with *all* frames saved so far, not only the previous one, so content that comes back later (slide A, slide B, slide A again) is recognised (`video_processor.py:387-471`).

1. **Fingerprint.** `compute_phash` (`frame_extractor.py:45-60`) shrinks the frame to 32x32 grey pixels, applies a DCT, keeps the 8x8 lowest frequencies and sets each bit to whether that coefficient is above their median. Identical content gives a Hamming distance near 0 despite compression noise. `compact_histogram` (`96-111`) stores an 8x8x8 HSV colour histogram.
2. **Tier 1.** `nearest_hash` (`67-82`) returns the closest saved frame. At a distance of 4 bits or less (`dedup_hash_threshold=4`) the candidate is a duplicate.
3. **Gray zone.** Up to 4 + 24 = 28 bits (`GRAY_ZONE_BITS`, `video_processor.py:44`) the hash is ambiguous. A hand moving over a static scene flips 18 to 30 bits, the same range as a different slide in the same colours. The code comment records the measurement behind this (`video_processor.py:27-43`):

   | | Hamming | colour correlation | OCR text |
   |---|---|---|---|
   | same scene with motion | 18 to 30 | about 0.999 | same |
   | different slide | 20 to 32 | about 0.998 | different |
   | different scene | about 34 | about 0.0 | |

   Colour cannot tell motion from a slide change, so **the text decides** (`399-435`). Colour only has to not contradict it (correlation ≥ 0.80, `GRAY_ZONE_HIST_FLOOR`, line `65`). If both frames carry text, the candidate is a duplicate when the words agree (similarity ≥ 0.6). If neither carries text, colour is the only evidence and must reach 0.98 (`GRAY_ZONE_HIST_CORREL`, line `45`). If only one carries text, the frames differ. Without OCR the gray zone is switched off and only tier 1 applies.
4. **Banner exception** (`437-448`). A headline change flips only a few hash bits, so tier 1 may call it a duplicate. If the candidate came from the `ocr_change` trigger and its text differs from the matched frame's text, the merge is cancelled and the frame is saved.
5. **Merge** (`450-471`). A duplicate writes no file. The matched frame's `spans` grow instead: if the last span ended at most `2 × max_interval` = 4.0 s ago (`span_merge_gap_sec`, line `313`) it is stretched to `t`, otherwise a new span `[t, t]` opens. The merge counts as a *virtual save*: the save clock restarts, the histogram baseline moves to this frame, and `last_saved_ocr_text` becomes the matched frame's text.
6. **Save** (`472-520`). Otherwise the frame is written as `frame_{saved_count:04d}.png` (an `OSError` is raised if OpenCV cannot write, which on Windows happens for non-ASCII paths), the OCR result is reused or produced ([3c](#3c-ocr)), and a record is appended to `frame_metadata` ([section 4](#4-data-model-and-time-alignment)).

**Why spans matter.** A merged duplicate is not thrown away. Its time on screen becomes part of the surviving frame, so the speech spoken over it can still be attached to that frame ([3f](#3f-indexing-and-storage)). Chapter 6 of the thesis counts 4,510 such reappearances over the 105 study videos.


#### Figure 6. Real spans of one slide build (cybersecurity lecture, 8:05 to 10:00)

```mermaid
gantt
    title Seconds into the video, spans from frame_metadata.json
    dateFormat X
    axisFormat %M:%S
    todayMarker off
    section Frame 41
    485.1 to 489.0          : 485, 489
    523.2 to 525.6          : 523, 526
    544.2 to 564.3          : 544, 564
    592.8 single sighting   : 592, 593
    597.2 single sighting   : 597, 598
    section Frame 42
    489.8 to 521.3          : 489, 521
    section Frame 43
    523.6 single sighting   : 523, 524
    section Frame 44
    526.5 to 542.3          : 526, 542
    section Frames 45 to 51
    45 at 544.9             : 544, 545
    46 at 547.8             : 547, 548
    47 at 550.7             : 550, 551
    48 at 553.6             : 553, 554
    49 at 556.5             : 556, 557
    50 at 559.4             : 559, 560
    51 at 562.3             : 562, 563
```

Frames 40 to 51 all show the slide *CIA Triad Broken Down* while its bullet points appear. Frame 42 stayed on screen for 31 s and was stretched into one span. Frame 41 holds five spans, because every later candidate that hashed close to it was merged into it.

**Frames 45 to 51 are seven copies of one picture** (*measured*). They have the same pHash `9ff8609c039f0fe0` as frames 41 and 43, and their texts match each other at 0.97 to 1.00. Yet each was saved, one every 2.9 s. The cause is a loop between two rules:

1. A heartbeat candidate (`max_interval`) finds frame 41 at distance 0. Frames 41, 43 and 45 tie at distance 0, and `nearest_hash` returns the *first* minimum (`numpy.argmin`), so the oldest frame, 41, always wins. Tier 1 merges the candidate into frame 41 (the banner exception only applies to `ocr_change` candidates).
2. That merge sets `last_saved_ocr_text` to **frame 41's** text (`video_processor.py:468-469`), which lacks the bullets added since.
3. About a second later the OCR trigger compares the screen with frame 41's text, finds a similarity of 0.34, and raises an `ocr_change` candidate.
4. The duplicate check again matches frame 41. The banner exception compares with frame 41's text, finds it different, cancels the merge and **saves a new frame**, although the identical frame 45 (or 46, 47 ...) was saved seconds earlier.
5. The next heartbeat merges into frame 41 again, and the loop repeats while the slide stays.

Frame 44 is the same story with a 2-bit difference: its candidate tied between frames 41 and 43 at 2 bits, matched 41 (text similarity 0.38), and was saved although its text matches frame 43 at 0.82.

**How common is this?** Over all 116 videos with stored hashes, 47,057 frames, *measured* on 31 October 2026 from every `frame_metadata.json`: 6,476 frames (13.8 %) lie within 4 bits of an earlier frame and were saved only through the banner exception. Most of them really carry new text (subtitles, tickers, slide builds). But **972 of them match the text of one of those close earlier frames (≥ 0.6), and 529 carry practically the same text (≥ 0.95)**. These are duplicates in both picture and text that a rule comparing *all* close frames, rather than only the oldest one, would have merged. In the worked example ([section 6](#6-worked-example-end-to-end)) three of the five search hits, frames 43, 44 and 47, are this one slide. The display step removes them before a participant sees them ([5c](#5c-frame-selection)), but they occupy search and judge slots that other moments could have had.

**A frame whose content came back.** Frame 12, the agenda slide, has the spans `[39.8, 40.1]`, `[60.6, 60.6]` and `[273.0, 273.0]`. It was on screen at 0:39 and returned at 1:00 and at 4:32, each time after more than 4 s of other content, so each return opened a new span. This is the intended behaviour: one frame, three sightings, the speech of all three attached.

### 3c. OCR

#### Figure 7. The two ways a frame's on-screen text is read

```mermaid
flowchart TB
    subgraph INIT["Created once, on first use"]
        direction TB
        CFG["config.py picks OCR_ENGINE:<br/>easyocr, else tesseract, else paddleocr"]:::proc
        GPU{"torch.cuda.is_available()?"}:::dec
        RD{{"easyocr.Reader(['en'], gpu=...)"}}:::ext
        CFG --> GPU --> RD
    end
    subgraph SPEC["A. In memory: extract_text_from_array"]
        direction TB
        A1[/"frame as a numpy array"/]:::data
        A2["reader.readtext(array)"]:::proc
        A3["keep boxes with confidence > 0.3"]:::proc
        A1 --> A2 --> A3
    end
    subgraph FULL["B. Saved frame on disk: extract_text"]
        direction TB
        B1[/"frame_NNNN.png"/]:::data
        B2["reader.readtext(path)<br/>keep confidence > 0.3"]:::proc
        B3{"no text found AND<br/>mean grey < 100 (dark frame)?"}:::dec
        B4["_preprocess_frame: grey, invert,<br/>CLAHE clip 2.0 tiles 8x8, Gaussian blur 3x3,<br/>temporary *_ocr_preprocessed.png"]:::proc
        B5["readtext again, keep confidence > 0.2,<br/>use it if it found more words, delete the temp file"]:::proc
        B1 --> B2 --> B3
        B3 -->|"yes"| B4 --> B5
    end
    OUT[/"text, confidence, word_count, has_text<br/>text = kept boxes joined by spaces"/]:::data
    RD -.-> A2 & B2
    A3 --> OUT
    B3 -->|"no"| OUT
    B5 --> OUT
    classDef proc fill:#E8F0FE,stroke:#1A73E8,color:#0B2E59
    classDef dec fill:#E6F4EA,stroke:#137333,color:#0B3D1C
    classDef ext fill:#FCE8E6,stroke:#C5221F,color:#5C0B07
    classDef data fill:#F1F3F4,stroke:#5F6368,color:#202124
```

**What.** `OCRProcessor` (`processors/ocr_processor.py`) wraps EasyOCR. `config.py` picks the engine at import time (EasyOCR if installed, `config.py:72-92`). The reader is English only and runs on the GPU when torch can see one (`_gpu_available`, `ocr_processor.py:26-53`). `VideoProcessor` creates it lazily on first use, so the app does not pay about two seconds of model loading for every participant session (`video_processor.py:99-116`).

**Two entry points.**

- **A, in memory** (`extract_text_from_array`, `ocr_processor.py:71-92`). Used by the text trigger and by the gray zone during extraction. No file is written and there is no dark-frame retry.
- **B, from the saved file** (`extract_text` and `_extract_with_easyocr`, `ocr_processor.py:55-69` and `141-163`). Used when a frame is saved and no result from A is waiting. A frame with no text and a mean brightness below 100 (code editors, terminals) is converted to grey, inverted, contrast-enhanced and read again with a lower confidence bar of 0.2 (`_preprocess_frame`, `105-139`).

Both return the same dictionary (`_parse_easyocr_results`, `165-183`): the text of every box above the confidence bar joined with spaces in EasyOCR's reading order, the mean confidence, the word count and `has_text`. A frame saved by the text trigger keeps the result of path A (`video_processor.py:487-495`). In the example video that is 47 of 85 frames, so their text never had the dark-frame retry (⚠ minor, [section 8](#8-weak-points-duplicate-frames-bugs-and-dead-code)).

**Comparing texts.** Every "do these two frames show the same words?" question during extraction goes through `ImprovedFrameExtractor.text_similarity` (`frame_extractor.py:168-220`). Words are lower-cased, stripped of edge punctuation, and kept only if longer than 2 characters (`ocr_tokens`, `145-158`). Each side becomes a *set*. Exact matches are paired first, then each remaining word is paired with its most similar remaining partner if `difflib.SequenceMatcher` rates them at least 0.82 (`TOKEN_MATCH_RATIO`, line `143`). The score is `matched / (|A| + |B| - matched)`, a fuzzy Jaccard index. This absorbs OCR noise: the code comments record that "preppy kitche" against "preppy kitcher" scores 1.00, while "step one" against "step two" scores 0.33.

**Example.** Frame 44's text, as stored: *CIA Triad Broken Down Confidentiality Integrity Cracking Encrypted Data Web Penetration Man In The Middle .Unauthorised Scans Attacks Installing Spyware 'Remote Controlling Doxxing Access Control Countermeasures Encryption Biometric Verification edurekal Cybersecurity Certification Training www.edureka co/cybersecurity-certification-training* (35 words, mean confidence 0.90). The channel logo "edureka!" is read as "edurekal" on every frame, which is harmless because it is identical everywhere.

### 3d. Audio and speech recognition

#### Figure 8. From the soundtrack to timed speech segments

```mermaid
flowchart TB
    V[/"temp_video.mp4"/]:::data
    MP["moviepy VideoFileClip"]:::proc
    NA{"audio track?"}:::dec
    NOA["returns the text 'No audio track found in video.'<br/>no segments"]:::issue
    WAV["write temp_video_audio.wav"]:::proc
    WI{"can whisper be imported?"}:::dec
    DEV{"CUDA available?"}:::dec
    WM{{"whisper.load_model('base', device)"}}:::ext
    TR["model.transcribe(wav,<br/>fp16 only on CUDA, language='en')"]:::proc
    SEG[/"segments: start, end, text<br/>empty texts dropped"/]:::data
    FT[/"full text: result['text']"/]:::data
    GSR{{"fallback: SpeechRecognition with Google<br/>no timestamps, so no segments"}}:::ext
    ERR["any other exception: returns<br/>'Audio extraction failed: ...' as the transcript"]:::issue
    OUT[("transcription.txt<br/>transcription_segments.json")]:::store
    V --> MP --> NA
    NA -->|"no"| NOA
    NA -->|"yes"| WAV --> WI
    WI -->|"yes"| DEV --> WM --> TR --> SEG & FT
    WI -->|"no"| GSR
    SEG & FT --> OUT
    MP -.-> ERR
    classDef proc fill:#E8F0FE,stroke:#1A73E8,color:#0B2E59
    classDef store fill:#FEF7E0,stroke:#B06000,color:#4A2C00
    classDef ext fill:#FCE8E6,stroke:#C5221F,color:#5C0B07
    classDef dec fill:#E6F4EA,stroke:#137333,color:#0B3D1C
    classDef data fill:#F1F3F4,stroke:#5F6368,color:#202124
    classDef issue fill:#FFF4E5,stroke:#E8710A,color:#5C2B00,stroke-dasharray:4 3
```

**What.** `VideoProcessor.extract_audio_transcription` (`video_processor.py:544-618`) extracts the soundtrack with moviepy into a WAV file next to the video and transcribes it with Whisper `base`. The device is chosen out loud (CUDA if torch sees it, else CPU) and fp16 is used only on CUDA (`570-588`).

**Why the language is pinned.** Whisper guesses the language from the first thirty seconds. On a talk that opened with music it chose Welsh and produced 3,500 characters of nonsense, while the same audio with `language="en"` came back clean. The corpus is English by inclusion criterion, so detection is switched off (comment at `579-585`).

**Output.** `result["text"]` is the full transcript. `result["segments"]` gives Whisper's own segments, each with `start`, `end` and `text`, kept only when the text is not empty (`590-600`). `save_demo_data` writes them to `transcription.txt` and `transcription_segments.json` (`demo_manager.py:349-357`). Segments are the unit of time alignment between speech and frames ([3f](#3f-indexing-and-storage), [section 4](#4-data-model-and-time-alignment)).

**Example.** 156 segments, the first from 0.00 to 17.08 s (*"Today's interconnected world makes everyone more susceptible to cyber attacks. Whether you"*), the last ending at 890.96 s. The full transcript is 14,773 characters.

**Edge cases.** Without an audio track, or on an exception, the function returns a message string *as the transcript* and no segments. Without segments, `_build_documents` would index that string as a "Full Audio Transcription" document (`indexer.py:158-167`). In the corpus this never happened: every one of the 118 processed folders has a `transcription_segments.json` (*measured*).

### 3e. Embeddings

#### Figure 9. How the embedder is chosen and called

```mermaid
flowchart TB
    ENV[(".env: EMBEDDING_PROVIDER=gemini,<br/>GEMINI_EMBED_MODEL, GEMINI_EMBED_DIM")]:::store
    SEM["setup_embedding_model()"]:::proc
    DEC{"provider gemini<br/>and a Google key?"}:::dec
    FB["fallbacks in order: JinaCLIP-v2 local (USE_LOCAL_EMBEDDINGS),<br/>GWDG e5-mistral-7b-instruct,<br/>Gemini text-embedding-004, mistral-embed"]:::proc
    GM["GeminiMultiModalEmbedding<br/>gemini-embedding-2, 3072 dimensions"]:::proc
    SET[("llama_index Settings.embed_model<br/>global, used by the indexer and the retriever")]:::store
    T["_get_text_embedding(moment text)"]:::proc
    Q["_get_query_embedding(question)"]:::proc
    I["_get_image_embedding(frame PNG bytes)"]:::proc
    E["_embed: client.models.embed_content(model, contents,<br/>EmbedContentConfig(output_dimensionality=3072))"]:::proc
    G{{"Gemini API"}}:::ext
    BO{"429, RESOURCE_EXHAUSTED,<br/>transport error or 5xx?"}:::dec
    W["wait 4, 8, 16, 32, 64 s<br/>up to 6 attempts"]:::proc
    VEC[/"unit vector of 3072 floats"/]:::data
    ENV --> SEM --> DEC
    DEC -->|"yes"| GM --> SET
    DEC -->|"no"| FB --> SET
    SET --> T & Q & I
    T & Q & I --> E
    E -.-> G
    G -->|"success"| VEC
    G -->|"error"| BO
    BO -->|"yes"| W --> E
    classDef proc fill:#E8F0FE,stroke:#1A73E8,color:#0B2E59
    classDef store fill:#FEF7E0,stroke:#B06000,color:#4A2C00
    classDef ext fill:#FCE8E6,stroke:#C5221F,color:#5C0B07
    classDef dec fill:#E6F4EA,stroke:#137333,color:#0B3D1C
    classDef data fill:#F1F3F4,stroke:#5F6368,color:#202124
```

**What.** `setup_embedding_model` (`rag/embeddings.py:320-426`) reads `.env` and installs one embedder as LlamaIndex's global `Settings.embed_model`. With `EMBEDDING_PROVIDER=gemini` it builds `GeminiMultiModalEmbedding` around `gemini-embedding-2` at 3072 dimensions (`_build_gemini_multimodal_embedding`, `39-181`). The fallbacks after it (JinaCLIP-v2, GWDG e5-mistral, Gemini text-embedding-004, mistral-embed) are the configurations used earlier in the project. The function also creates the GWDG client, which the app keeps as a fallback judge and generator.

**One space for text and images.** The class subclasses LlamaIndex's `MultiModalEmbedding`, so `indexer._get_image_embed_model` (`indexer.py:24-39`) hands the *same* model to the index for the frame images. Text, questions and pictures land in one 3072-dimensional space and can be compared directly.

**One call per input.** The model aggregates several inputs into one vector, so batching would merge moments. LlamaIndex hands texts over in batches of 8 (`embed_batch_size`), and `_get_text_embeddings` still sends them one per request (`embeddings.py:145-147`). Images are sent as the full-resolution PNG bytes (`154-166`), not the 1024 px JPEG used for the judges.

**Symmetric.** Questions and moments are embedded with the same plain call. The task prefixes `task: search result | query:` and `title: none | text:` exist but are off unless `GEMINI_TASK_PREFIX` is true (`142`, `150`, `178`). At 3072 dimensions the API returns unit vectors, and below that the code normalises them itself (`133-136`).

**Resilience.** `_embed_with_backoff` (`104-126`) retries rate limits, dropped connections and server errors with waits of 4, 8, 16, 32 and 64 s. A 1,371-frame video needs 2,742 calls in a burst, which used to exhaust the per-minute quota.

**Cost.** Indexing makes two calls per frame (170 for the example video). Each question makes two query-embedding calls (*measured* by counting calls with the network call replaced): one for the text search and one for the image search, which then searches an empty store ([3f](#3f-indexing-and-storage)).

### 3f. Indexing and storage

#### Figure 10. Building the index for one video

```mermaid
flowchart TB
    FM[/"frame records with spans"/]:::data
    SG[/"speech segments"/]:::data
    BD["_build_documents"]:::proc
    MD[/"85 moment Documents<br/>text + metadata, type moment"/]:::data
    ID[/"85 ImageDocuments<br/>image_path + metadata, type moment_image"/]:::data
    CC["chromadb.PersistentClient(folder/chroma_db)<br/>delete_collection('video_frames'), create it again"]:::proc
    SC["StorageContext.from_defaults(vector_store=ChromaVectorStore)"]:::proc
    MM["MultiModalVectorStoreIndex.from_documents(<br/>docs, storage_context, image_embed_model=Gemini)"]:::proc
    G{{"Gemini API<br/>2 calls per frame"}}:::ext
    CH[("chroma_db/chroma.sqlite3<br/>collection video_frames:<br/>moment vectors, texts, metadata")]:::store
    IV[("in memory: SimpleVectorStore 'image'<br/>image vectors")]:::store
    PS["storage_context.persist(index_store/)"]:::proc
    DS[("index_store/docstore.json,<br/>index_store.json, graph_store.json")]:::store
    IJ[("index_store/image__vector_store.json<br/>85 x 3072 floats")]:::store
    FM & SG --> BD --> MD & ID
    CC --> SC --> MM
    MD & ID --> MM
    MM -.-> G
    MM --> CH & IV
    MM --> PS
    IV --> PS
    PS --> DS & IJ
    classDef proc fill:#E8F0FE,stroke:#1A73E8,color:#0B2E59
    classDef store fill:#FEF7E0,stroke:#B06000,color:#4A2C00
    classDef ext fill:#FCE8E6,stroke:#C5221F,color:#5C0B07
    classDef data fill:#F1F3F4,stroke:#5F6368,color:#202124
```

**Moments** (`_build_documents`, `rag/indexer.py:100-187`). Each frame record becomes one LlamaIndex `Document` whose text has up to three blocks:

1. a header, `Video moment - Frame {n} at {h:mm:ss} ({t:.1f}s)`, extended by `, on screen until {end:.1f}s` when the last span ends after the first sighting (`133-138`),
2. `On-screen text:` and the OCR text, if the frame has any,
3. `Spoken at this moment:` and the text of every Whisper segment whose **midpoint** lies within **8 s** of **any** of the frame's spans, that is inside `[span_start - 8, span_end + 8]` (`AUDIO_WINDOW_SEC`, line `66`, `_collect_nearby_audio`, `69-97`).

The metadata carries `type="moment"`, `frame_number`, `timestamp`, `file_path`, `has_ocr_text` and `has_audio_context`. The real moment text of frame 44:

```text
Video moment - Frame 44 at 0:08:46 (526.5s), on screen until 542.3s

On-screen text:
CIA Triad Broken Down Confidentiality Integrity Cracking Encrypted Data Web Penetration Man In The Middle .Unauthorised Scans Attacks Installing Spyware 'Remote Controlling Doxxing Access Control Countermeasures Encryption Biometric Verification edurekal Cybersecurity Certification Training www.edureka co/cybersecurity-certification-training

Spoken at this moment:
or one place to another. Now integrity attacks on integrity include penetrating a web server in order to embed malware into web pages to corrupt the system or maliciously accessing the financial server in order to falsify financial records or hacker turning your machine into a zombie computer so that he can control your computer without you knowing about it. And the best way to upload the integrity is to use cryptography and then ensure intrusion detection. Well if you're wondering what
```

The question about an integrity attack is answered in the *speech*, and the speech is attached to the frame that was on screen while it was spoken. That is the whole point of moments. In the example video 84 of 85 moments carry speech and 80 carry on-screen text, and the moment texts are 40 to 1,838 characters long (median 762). A segment can belong to several neighbouring frames, which is why near-duplicate frames end up with near-identical moment texts.

**Images.** Each frame whose file exists also becomes an `ImageDocument` with `type="moment_image"` and the same `frame_number` (`169-185`). If no Whisper segments exist, one extra document holds the full transcript (`158-167`), which never happens in this corpus.

**Storage** (`create_multimodal_index`, `190-275`). The moment vectors go to a persistent Chroma collection `video_frames` in `chroma_db/`. The collection is deleted and recreated first, because re-indexing used to append a second copy of every node (`215-224`). Chroma's default distance is the squared Euclidean distance, and LlamaIndex turns it into a similarity with `exp(-distance)` (`llama_index/vector_stores/chroma/base.py:472`). For unit vectors the squared distance is `2 - 2·cos`, so the similarity is **`exp(2·cos - 2)`**: a cosine of 0.76 gives 0.62, and the minimum similarity of 0.25 used later corresponds to a cosine of about 0.31. The image vectors go to a separate in-memory `SimpleVectorStore` (namespace `image`), which ranks by plain cosine, and `persist()` writes it to `index_store/image__vector_store.json` next to the docstore.

#### Figure 11. The per-video folder: who writes each file, who reads it

```mermaid
flowchart LR
    W1["save_demo_data"]:::proc
    W2["create_multimodal_index"]:::proc
    subgraph FOLDER["demo_data/lecture_slides/cybersecurity_fundamentals.../"]
        direction TB
        F1[("video.mp4")]:::store
        F2[("frames/frame_0000.png to frame_0084.png")]:::store
        F3[("frame_metadata.json, 85 records")]:::store
        F4[("transcription.txt, 14,773 characters")]:::store
        F5[("transcription_segments.json, 156 segments")]:::store
        F6[("demo_metadata.json: title, category, 5 questions")]:::store
        F7[("text_data/frame_NNNN_content.txt, never read")]:::issue
        F8[("chroma_db/chroma.sqlite3")]:::store
        F9[("index_store/docstore.json, index_store.json, graph_store.json")]:::store
        F10[("index_store/image__vector_store.json, never read")]:::issue
    end
    R1["load_demo_data"]:::proc
    R2["_load_index_cached"]:::proc
    R3["judges, generator, st.image"]:::proc
    R4["st.video playback"]:::proc
    R5["_speech_segments for the play lead-in"]:::proc
    R6["scan_demo_videos for the library"]:::proc
    W1 --> F1 & F2 & F3 & F4 & F5 & F6 & F7
    W2 --> F8 & F9 & F10
    F3 & F4 & F5 & F6 --> R1
    F8 & F9 --> R2
    F2 --> R3
    F1 --> R4
    F5 --> R5
    F6 --> R6
    classDef proc fill:#E8F0FE,stroke:#1A73E8,color:#0B2E59
    classDef store fill:#FEF7E0,stroke:#B06000,color:#4A2C00
    classDef issue fill:#FFF4E5,stroke:#E8710A,color:#5C2B00,stroke-dasharray:4 3
```

Everything a question needs is in this one folder. Two files are written but never read again: `text_data/` (copied in by `save_demo_data`, `demo_manager.py:373-378`) and `image__vector_store.json`, explained next.

#### Figure 12. Opening a saved index, and where the image vectors get lost

```mermaid
flowchart TB
    LV["_load_demo_video (app.py:6749)"]:::proc
    LP["load_persisted_index(folder, 5, 3)"]:::proc
    LC["_load_index_cached(folder)<br/>st.cache_resource, 6 entries"]:::proc
    CA{"Chroma installed and<br/>chroma_db/ exists?"}:::dec
    SC1["StorageContext.from_defaults(<br/>vector_store=Chroma, persist_dir=index_store/)"]:::proc
    LIB["LlamaIndex: because a vector_store is given,<br/>vector_stores = default: Chroma, and nothing else.<br/>image__vector_store.json is never opened<br/>(storage_context.py:131-138)"]:::issue
    LD["load_index_from_storage(..., image_embed_model=Gemini)"]:::proc
    EMP["MultiModalVectorStoreIndex finds no 'image' store<br/>and adds an EMPTY SimpleVectorStore<br/>(multi_modal/base.py:102-105)"]:::issue
    RT["index.as_retriever(similarity_top_k=5,<br/>image_similarity_top_k=3)"]:::proc
    R[/"index and retriever:<br/>text search works, image search returns nothing"/]:::data
    LV --> LP --> LC --> CA
    CA -->|"yes, for every video"| SC1 --> LIB --> LD --> EMP --> RT --> R
    classDef proc fill:#E8F0FE,stroke:#1A73E8,color:#0B2E59
    classDef dec fill:#E6F4EA,stroke:#137333,color:#0B3D1C
    classDef data fill:#F1F3F4,stroke:#5F6368,color:#202124
    classDef issue fill:#FFF4E5,stroke:#E8710A,color:#5C2B00,stroke-dasharray:4 3
```

**What happens when a video is opened.** `_load_index_cached` (`indexer.py:312-345`) opens the Chroma client and calls `StorageContext.from_defaults(vector_store=vs, persist_dir=index_store_path)`. It also hands the Gemini model to the loader, which saves about three seconds of building a CLIP model that would be thrown away (comment at `292-307`). The index is cached for the six most recently opened videos.

<a id="issue-1"></a>**⚠ ISSUE 1: the image vectors are never loaded.** In LlamaIndex 0.14.22, `StorageContext.from_defaults` loads the namespaced vector stores from `persist_dir` *only when no `vector_store` is passed*. Here a Chroma store is passed, so the saved image store is skipped, and `MultiModalVectorStoreIndex` quietly creates an empty one. *Measured* on 31 October 2026:

| | |
|---|---|
| indexed video folders | 117 |
| image vectors in `image__vector_store.json`, all folders | 46,884 |
| image vectors in the loaded index, all folders | **0** |
| files opened while loading an index | `docstore.json`, `index_store.json`, `graph_store.json` (plus a probe for a property graph store), never `image__vector_store.json` |
| text hits and image hits for the two example questions | 5 and 0 each |

**Consequences.** Every question in the user study was answered with text-only retrieval over moments. The image half of the search returned nothing, so the fusion rules of [5b](#5b-retrieval-and-score-fusion) never added an image boost or an image-only frame, and the second query embedding per question is wasted. Frames still reach the screen, because each moment is tied to its frame, and the vision judge and the answer model still *look at* the frames. The thesis currently describes image matches as part of the running search (Chapter 2 at the end of the vector-search section, Chapter 4 *Multimodal Search* and the paragraph *One multimodal space rather than separate indexes*, the Chapter 5 parameter table row on image matches, and the Chapter 5 paragraph *Slow opening of an index*). The code comment at `indexer.py:302-303` about parsing the image file is outdated for the same reason.

**A second cause: no node ids with Chroma.** *Tested* on 31 October 2026. Loading the image store is not enough. `MultiModalVectorStoreIndex._add_nodes_to_index` records nodes in `index_struct.nodes_dict` and in the docstore only when the text store does not keep text itself (`stores_text`) or `store_nodes_override` is set. Chroma keeps text, so both stay empty, for text and image nodes alike (0 and 0 for the cricket video). `as_retriever` then passes `node_ids=list(index_struct.nodes_dict.values())`, an empty list, and `SimpleVectorStore.query` searches no vectors at all. Measured:

| | |
|---|---|
| saved image store loaded and passed as `image_store` (cricket video) | 863 vectors loaded, **0** image hits |
| fresh in-memory build with an ephemeral Chroma client, as for a video processed in the same session | 20 vectors, **0** image hits, 5 text hits |
| the same question through `retrieve_context`, study index and loaded index | identical candidates, judge scores and outcome |

So image search has never returned a hit with Chroma as the text store, whether the index was loaded or built in the same session. The code comments still describe an earlier case in which an image match brought the wrong frame (the "BBC headline vs. iceberg" case); the git history starts on 15 July 2026 with the fusion already in place, so the setup of that case cannot be traced.

**What a working image search would do.** The vectors and everything needed to use them are saved: `image__vector_store.json` keeps `frame_number`, `file_path` and `timestamp` beside every vector in its `metadata_dict`. A script in the scratchpad searched the saved vectors directly (cosine), turned the three nearest frames into `ImageNode`s from that metadata, added them to the study's five text hits and ran `retrieve_context` with the study settings and judges, for the two wrongly refused Sports questions:

| question | where the answer is | rank of the first answer frame in the image search | outcome with image search |
|---|---|---|---|
| "What total did New Zealand set in their 50 overs?" (study: refused) | scoreboard "NEW ZEALAND 241-8 (50)", 2:55 to 3:20 | **2 of 863** | frames 329 and 325 enter as image-only, the text judge reads their OCR and scores 10, frame 329 (3:15) is shown |
| "Who scored the winning goal?" (study: refused) | caption "GOETZE", 9:30 to 9:37 | 133 of 1,170 | no change from image search; the three image hits are unrelated frames |

Image scores are bunched. All 863 cricket frames lie between 0.37 and 0.48 and 81 % of the football frames reach 0.35, so the image-only bar of 0.35 admits nearly every frame and only `image_similarity_top_k = 3` limits them ([ISSUE 7](#8-weak-points-duplicate-frames-bugs-and-dead-code)). An image-only frame still has to convince the text judge through its OCR text, because the refusal rule listens only to the text judge, so a fact that is shown without any written text cannot be rescued this way. Two questions are an illustration, not a measurement.

The reruns also show how close these questions sit to the refusal limit. Rerun with the study's own five candidates, the cricket question scored 4 again and was refused, while the football question, refused in the study, scored 5 and was not (it then showed frame 1083 at 9:25, five seconds before the caption).

A fix would search `image__vector_store.json` directly and map hits through `metadata_dict`, or rebuild the indexes with `store_nodes_override=True`. Either changes the system the participants used. If the offline run is meant to describe the study system, run it unchanged, and treat a working image search as a separate condition.

---

## 4. Data model and time alignment

### Figure 13. What is stored, and how the pieces refer to each other

```mermaid
erDiagram
    VIDEO_FOLDER ||--|{ FRAME_RECORD : "frame_metadata.json"
    VIDEO_FOLDER ||--|{ SPEECH_SEGMENT : "transcription_segments.json"
    FRAME_RECORD ||--|{ SPAN : "on screen during"
    FRAME_RECORD ||--|| MOMENT_DOC : "becomes"
    FRAME_RECORD ||--o| IMAGE_DOC : "becomes"
    SPEECH_SEGMENT }o--o{ MOMENT_DOC : "midpoint within 8 s of a span"
    INTERACTION ||--o{ RETRIEVED_FRAME : "shows up to 3"
    INTERACTION ||--o{ PLAYBACK : "play clicks"
    RETRIEVED_FRAME }o--|| FRAME_RECORD : "copy at answer time"
    VIDEO_FOLDER {
        string video_title
        string category
        int frame_count
        int frames_with_text
        list sample_questions
        string duration "always unknown"
    }
    FRAME_RECORD {
        int frame_number PK
        int video_frame
        float timestamp_sec
        string timestamp_str
        string file_path "absolute path"
        string save_reason
        list spans
        string phash "16 hex digits"
        string ocr_text
        float ocr_confidence
        bool has_text
        int word_count
    }
    SPAN {
        float start
        float end
    }
    SPEECH_SEGMENT {
        float start
        float end
        string text
    }
    MOMENT_DOC {
        string node_id PK
        string text "header, OCR, speech"
        string type "moment"
        int frame_number FK
        float timestamp
        string file_path
        bool has_ocr_text
        bool has_audio_context
        vector embedding "3072, in Chroma"
    }
    IMAGE_DOC {
        string node_id PK
        string image_path
        string type "moment_image"
        int frame_number FK
        float timestamp
        vector embedding "3072, never loaded"
    }
    INTERACTION {
        string query_id PK
        string session_id
        string participant_id
        string question
        string answer
        string video
        int n_frames
        int abstained
        float latency_s
        string model
        string settings_json
        int rating_correctness
        int rating_trust
        int rating_helpfulness
        string rating_frames
        string rating_duplicates
        int play_count
        string error
    }
    RETRIEVED_FRAME {
        int id PK
        string query_id FK
        int rank
        int frame_number
        float timestamp_sec
        float span_start
        float span_end
        string ocr_text "first 500 characters"
        int played
    }
    PLAYBACK {
        int id PK
        string query_id FK
        int frame_number
        float start_s
        string source "frame_grid or source_panel"
        string clicked_at
    }
```

**The one key that joins everything is `frame_number`.** It is the index of a saved frame in `frame_metadata.json`, it names the PNG (`frame_0044.png`), it sits in the metadata of the frame's moment document and image document, the judges refer to candidates by it, and the study database stores it for every frame shown. `file_path` is the second key: the retriever returns paths, and the app finds the frame record again by comparing paths (`app.py:6671`, `5740-5742`).

**A frame record** (`video_processor.py:497-512`), real values for frame 44:

| Field | Meaning | Frame 44 |
|---|---|---|
| `frame_number` | position among saved frames | 44 |
| `video_frame` | decoded frame index in the video | 15,780 (29.97 fps) |
| `timestamp_sec` | when it was saved, equal to the start of its first span | 526.526 |
| `timestamp_str` | `str(timedelta(seconds=int(t)))`, truncated | `0:08:46` |
| `file_path` | absolute path of the PNG | `D:\RAG_openai_gemini\demo_data\...\frames\frame_0044.png` |
| `save_reason` | trigger of Figure 4 | `ocr_change (0.38)` |
| `spans` | every interval the content was on screen | `[[526.526, 542.275]]` |
| `phash` | 64-bit perceptual hash as hex | `9ff86098439f0fe0` |
| `ocr_text`, `ocr_confidence`, `has_text`, `word_count` | OCR result | 35 words, confidence 0.90 |

The study tables (`utils/study_db.py:93-154`, schema version 7) copy the shown frames into `retrieved_frames` at answer time, with `span_start = spans[0][0]`, `span_end = spans[-1][1]` and the first 500 characters of OCR (`app.py:6669-6682`). Re-indexing a video later cannot change what the log says a participant saw.

### Figure 14. The main classes

```mermaid
classDiagram
    class VideoProcessor {
        +list frame_metadata
        +dict video_metadata
        +bool use_ocr
        +ocr_processor() OCRProcessor
        +process_uploaded_video() bool
        +extract_frames_with_ocr() tuple
        +extract_audio_transcription() str
        +generate_frame_text_documents() tuple
    }
    class ImprovedFrameExtractor {
        +calculate_histogram(frame, bins=64)$
        +calculate_frame_difference(a, b)$
        +compute_phash(frame)$
        +nearest_hash(hash, saved)$
        +compact_histogram(frame, bins=8)$
        +text_similarity(a, b)$
    }
    class OCRProcessor {
        +str engine
        +extract_text(path) dict
        +extract_text_from_array(frame) dict
    }
    class GeminiMultiModalEmbedding {
        -str _model
        -int _dim
        +_get_text_embedding(text) list
        +_get_query_embedding(query) list
        +_get_image_embedding(path) list
    }
    class MultiModalVectorStoreIndex {
        +vector_store ChromaVectorStore
        +image_vector_store SimpleVectorStore
        +as_retriever(similarity_top_k, image_similarity_top_k)
    }
    class ResponseGenerator {
        +str llm_provider
        +str openai_vision_model
        +str openai_chat_model
        +generate(query, prompt, texts, images, metadata) str
    }
    class APIRateLimiter {
        +int requests_per_minute
        +float min_delay
        +call_with_retry(func) any
    }
    VideoProcessor ..> ImprovedFrameExtractor : static helpers
    VideoProcessor o-- OCRProcessor : created on first use
    MultiModalVectorStoreIndex ..> GeminiMultiModalEmbedding : text and image embeddings
    ResponseGenerator o-- APIRateLimiter
```

`retrieve_context` is a module-level function, not a class, and keeps its only state, the judge memo, in `st.session_state` ([5c](#5c-frame-selection)).

### Figure 15. Every notion of time attached to frame 44

```mermaid
gantt
    title Frame 44, seconds into the video
    dateFormat X
    axisFormat %M:%S
    todayMarker off
    section On screen
    span 526.5 to 542.3                  : 526, 542
    section Speech window
    span start minus 8 to end plus 8     : 518, 550
    section Segments attached
    520.7 to 527.1                       : 520, 527
    527.1 to 533.0                       : 527, 533
    533.0 to 539.1                       : 533, 539
    539.1 to 544.3                       : 539, 544
    544.3 to 550.1                       : 544, 550
    section Interface
    stamp and button show 8m46s         : 526, 527
    playback starts at 520.72            : 520, 526
```

The system keeps several clocks for the same frame, and each has a job:

| Time | Value for frame 44 | Defined in | Used for |
|---|---|---|---|
| `timestamp_sec`, the first sighting | 526.53 s | `video_processor.py:500` | the moment header, the log |
| `timestamp_str` | `0:08:46` | `video_processor.py:501` | the stamp on the frame card |
| `spans` | `[[526.53, 542.28]]` | Figure 5 | the speech window, the header's "on screen until", the source panel |
| speech window | 518.53 to 550.28 s | `AUDIO_WINDOW_SEC = 8.0` | which segments join the moment (5 segments here) |
| moment start, `spans[0][0]` | 526.53 s | `retriever._moment_start`, `app._moment_start` | the "Play from" label, the 10 s separation rule |
| playback start | 520.72 s, the player starts at 520 | `app._lead_in_start` (`app.py:532-548`) | where the inline video starts |

**Speech to frame.** A Whisper segment belongs to a moment when its midpoint lies within 8 s of any span of the frame. The five segments attached to frame 44 have midpoints 523.9, 530.0, 536.0, 541.7 and 547.2 s. The first of them, 520.7 to 527.1 s, starts *before* the slide appeared, which is how the moment captures the sentence that introduces it. The same segment also belongs to frame 43 (first seen at 523.6 s).

**Playback.** `_lead_in_start(526.53)` starts from `526.53 - 1.5 = 525.03`, finds the segment that is being spoken at 526.53 s (520.72 to 527.12 s), moves back to its start, 520.72 s, and checks the limit of 8 s (518.53 s). The result, 520.72 s, is passed to `st.video(start_time=int(...))`, which truncates it to 520 s (8:40). The button still reads *Play from 0:08:46*, the moment the content appeared.

**Multi-span frames.** For frame 12 the spans are `[39.8, 40.1]`, `[60.6, 60.6]`, `[273.0, 273.0]`. Nine segments around all three sightings join its moment, but its header says *on screen until 273.0s* because it uses the end of the last span (`indexer.py:137-138`). The judges and the answer model read that as if the agenda had been visible for almost four minutes (⚠ minor, [section 8](#8-weak-points-duplicate-frames-bugs-and-dead-code)).

---

## 5. Query pipeline

### Figure 16. One question, from the click to the screen

```mermaid
sequenceDiagram
    autonumber
    actor P as Participant
    participant A as _run_query
    participant R as retrieve_context
    participant L as LlamaIndex
    participant G as Gemini
    participant C as Chroma
    participant S as Image store
    participant O as OpenAI
    participant N as Generator
    participant DB as Study log
    P->>A: question
    A->>A: rebuild retriever<br/>(top-k 5 and 3)
    A->>R: retrieve_context<br/>0.25, 3 frames, 10 s
    R->>L: retrieve(question)
    L->>G: embed question
    G-->>L: 3072-d vector
    L->>C: 5 nearest<br/>moment texts
    C-->>L: distances d,<br/>score exp(-d)
    L->>G: embed again<br/>(image side)
    L->>S: 3 nearest images
    S-->>L: nothing (empty)
    L-->>R: 5 moment nodes
    R->>R: threshold, keywords,<br/>fusion, sort
    R->>O: text judge (up to 9)
    O-->>R: scores 0 to 10
    R->>O: vision judge<br/>(up to 6 JPEGs)
    O-->>R: scores per image
    R->>R: keep bands, refusal,<br/>diversity
    R-->>A: 0 to 3 image paths,<br/>up to 5 moment texts
    A->>N: generate(question,<br/>prompt, texts, images)
    N->>O: gpt-5.4 with images,<br/>else gpt-5.4-mini
    O-->>N: answer text
    N-->>A: answer
    A->>DB: log_answer
    A-->>P: answer, frames,<br/>play buttons, ratings
```

**What.** `_run_query` (`app.py:6512-6715`) is the conductor. It shows a progress panel ("Searching the video…", then "Writing the answer…") and a skeleton while it waits (`6531-6596`), calls `retrieve_context` and `ResponseGenerator.generate`, stores the result in `st.session_state`, logs it, and lets Streamlit redraw the page. When OpenAI is configured, which it was throughout the study, both judges run on OpenAI as well (`6554-6560`). The GWDG models are only used without an OpenAI key.

**Timing**, *measured* on the two example questions: about 0.8 s for the two embeddings and the search, 2.0 to 4.0 s for the text judge, 1.5 to 2.4 s for the vision judge, and 2.3 to 2.8 s for the answer. In the study the median time to an answer was 8.7 s with frames and 7.0 s without (`interactions.latency_s`, 232 and 88 answers).

### 5a. Query processing

#### Figure 17. What happens to the question before the search

```mermaid
flowchart TB
    U(["question box<br/>Ask button or Ctrl+Enter"]):::ui
    RQ["_run_query(query)"]:::proc
    CHK{"retriever loaded?"}:::dec
    ERR(["'No index loaded. Pick a video first.'"]):::ui
    RB["index.as_retriever(5, 3)<br/>rebuilt for every question"]:::proc
    QT[/"question text, unchanged"/]:::data
    KW["_extract_keywords<br/>lower-case, strip punctuation,<br/>drop short words and STOP_WORDS"]:::proc
    KL[/"keywords, e.g. example, give, attack, integrity"/]:::data
    EMB["_get_query_embedding<br/>no task prefix"]:::proc
    QV[/"3072-d unit vector"/]:::data
    G{{"Gemini API"}}:::ext
    U --> RQ --> CHK
    CHK -->|"no"| ERR
    CHK -->|"yes"| RB --> QT
    QT --> KW --> KL
    QT --> EMB --> QV
    EMB -.-> G
    classDef proc fill:#E8F0FE,stroke:#1A73E8,color:#0B2E59
    classDef ext fill:#FCE8E6,stroke:#C5221F,color:#5C0B07
    classDef dec fill:#E6F4EA,stroke:#137333,color:#0B3D1C
    classDef ui fill:#F3E8FD,stroke:#8430CE,color:#3B0F66
    classDef data fill:#F1F3F4,stroke:#5F6368,color:#202124
```

The question is used **exactly as typed**. There is no rewriting, no expansion, no spelling correction and no conversation history, so every question is answered on its own. Two things are derived from it:

- **The query vector.** The same Gemini model that embedded the moments embeds the question, without a task prefix ([3e](#3e-embeddings)), inside LlamaIndex's `retrieve`.
- **The keywords** (`_extract_keywords`, `retriever.py:130-136`): words are lower-cased, edge punctuation is stripped, and a word is dropped if it has 2 characters or fewer *before* stripping, or is in `STOP_WORDS` (`33-43`). The stop list removes question words and the domain words *video, frame, slide, speaker, instructor, professor, explainer, narrator, teacher, presenter* and *mentioned, said, show*. "Which example does the presenter give of an attack on integrity?" yields `example, give, attack, integrity`.

The text box is submitted only by the Ask button or by Ctrl+Enter. Leaving the box with the mouse no longer submits (the uncommitted change in `app.py`).

### 5b. Retrieval and score fusion

#### Figure 18. From raw vector hits to one ranked candidate list (`retriever.py:309-397`)

```mermaid
flowchart TB
    RET["retriever_engine.retrieve(question)"]:::proc
    TXT["text search: Chroma, 5 nearest moment texts<br/>similarity = exp(-squared distance) = exp(2·cos - 2)"]:::proc
    IMG["image search: SimpleVectorStore, 3 nearest frames<br/>cosine, but the store is EMPTY (ISSUE 1)"]:::issue
    N[/"scored nodes<br/>in practice: 5 moment texts"/]:::data
    TH{"score ≥ 0.25?"}:::dec
    DROP["dropped"]:::proc
    KIND{"image node?"}:::dec
    IS["image_scored[frame] = best image score"]:::proc
    CTX["texts.append(moment text)<br/>goes into the answer prompt, judged or not"]:::proc
    KS["adjusted = score + _calculate_keyword_score"]:::proc
    TH2{"adjusted ≥ 0.25?"}:::dec
    TS["text_scored[frame] = best adjusted score"]:::proc
    FU["fusion: each text frame,<br/>+ 0.3 × its image score if it also had an image hit"]:::proc
    IO{"image-only frame with score ≥ 0.35?"}:::dec
    IOA["add it with score × 0.7"]:::proc
    SORT[/"candidates sorted by fused score"/]:::data
    RET --> TXT & IMG --> N --> TH
    TH -->|"no"| DROP
    TH -->|"yes"| KIND
    KIND -->|"yes"| IS --> FU
    KIND -->|"no"| CTX --> KS --> TH2
    TH2 -->|"yes"| TS --> FU
    TH2 -->|"no"| DROP
    FU --> IO
    IO -->|"yes"| IOA --> SORT
    IO -->|"no"| SORT
    classDef proc fill:#E8F0FE,stroke:#1A73E8,color:#0B2E59
    classDef dec fill:#E6F4EA,stroke:#137333,color:#0B3D1C
    classDef data fill:#F1F3F4,stroke:#5F6368,color:#202124
    classDef issue fill:#FFF4E5,stroke:#E8710A,color:#5C2B00,stroke-dasharray:4 3
```

**Search.** The LlamaIndex retriever runs a text search over the moment vectors in Chroma (`similarity_top_k = 5`) and a text-to-image search over the frame vectors (`image_similarity_top_k = 3`). Because of [ISSUE 1](#issue-1) the second search always returns nothing, so in practice the input to everything below is **five moment texts**.

**Threshold and context** (`317-359`). Hits below a similarity of 0.25 are dropped. Every surviving moment text is appended to `texts`, which later becomes the answer's context *whatever the judges decide*. Each text hit is mapped to its `frame_number` (from metadata, or by parsing "Frame N" from the text) and keeps its best adjusted score.

**The keyword score** (`_calculate_keyword_score`, `654-723`) is added to each text similarity:

- boost: the share of keywords found as substrings of the lower-cased moment text, times 0.3,
- +0.4 when all keywords occur as one phrase (+0.25 for hyphen or space variants),
- -0.5 for an ALL-CAPS line whose words share nothing with the question, -0.3 when it shares some but at least 30 % of its words are new,
- -0.4 for a `**bold**` phrase sharing no keyword.

Moment texts keep OCR and speech on one line each and contain no bold markup, so the penalties fire rarely. In both example questions every candidate received the same boost (+0.15 and +0.18) and no penalty, which shifts all scores alike and leaves the order unchanged.

**Fusion** (`361-397`). Text moments lead. An image hit on the same frame adds 0.3 times its score (`IMAGE_BOOST_WEIGHT`), and a frame found only through its image needs a score of at least 0.35 (`score_threshold + IMAGE_STANDALONE_MARGIN`) and enters at 0.7 times its score. This protects against a frame that merely *looks* like the question (the "BBC headline vs. iceberg" case in the comments). None of it runs at present ([ISSUE 1](#issue-1)).

**⚠ ISSUE: two scales under one threshold** (latent). Text scores are `exp(2·cos - 2)`, image scores would be plain cosines. The same 0.25 means a cosine of 0.31 for text and 0.25 for images, and the 0.3 image boost adds a cosine to an exponential score. It has no effect today because no image hit ever arrives.

**In practice the threshold does not filter.** The example hits scored 0.60 to 0.62 for the answerable question and 0.53 to 0.55 for the unanswerable one, far above 0.25. The filter that actually decides what is shown is the text judge.

### 5c. Frame selection

This is where the system decides **which frames are evidence, in which order, and whether to show any at all**.

#### Figure 19. From ranked candidates to the frames on screen

```mermaid
flowchart TB
    IN[/"candidates sorted by fused score"/]:::data
    E1{"re-ranking on and<br/>a judge client?"}:::dec
    C1{"memo hit: same judge, model,<br/>question and candidate list?"}:::dec
    RP1["replay the stored list and best score"]:::proc
    TJ["TEXT JUDGE, gpt-5.4, up to 512 tokens<br/>top 9 candidates, first 400 characters of each moment,<br/>JSON scores 0 to 10"]:::proc
    O1{{"OpenAI API"}}:::ext
    KB1{"best score ≥ 5?"}:::dec
    K1["keep score ≥ max(5, best - 2)"]:::proc
    P1["pass all candidates on unchanged"]:::proc
    REP[/"relevance_report.text = best text score"/]:::data
    E2{"vision re-ranking on?"}:::dec
    VJ["VISION JUDGE, gpt-5.4, up to 1024 tokens<br/>top 6 survivors as 1024 px JPEGs in one message,<br/>JSON scores per image position"]:::proc
    KB2{"best vision score ≥ 5?"}:::dec
    K2["keep score ≥ max(5, best - 2)<br/>unrated image counts as 4"]:::proc
    P2["keep the text judge's list"]:::proc
    AB{"abstention on and<br/>best TEXT score ≤ 4?"}:::dec
    REF(["REFUSE: no frames shown<br/>moment texts still go to the answer"]):::ui
    DV["_select_diverse_frames, Figure 20<br/>at most 3, starts ≥ 10 s apart, no look-alikes"]:::proc
    OUT[/"image paths in rank order"/]:::data
    IN --> E1
    E1 -->|"no"| E2
    E1 -->|"yes"| C1
    C1 -->|"hit"| RP1 --> E2
    C1 -->|"miss"| TJ --> KB1
    TJ -.-> O1
    TJ --> REP
    KB1 -->|"yes"| K1 --> E2
    KB1 -->|"no"| P1 --> E2
    E2 -->|"no"| AB
    E2 -->|"yes"| VJ --> KB2
    VJ -.-> O1
    KB2 -->|"yes"| K2 --> AB
    KB2 -->|"no"| P2 --> AB
    AB -->|"yes"| REF
    AB -->|"no"| DV --> OUT
    classDef proc fill:#E8F0FE,stroke:#1A73E8,color:#0B2E59
    classDef ext fill:#FCE8E6,stroke:#C5221F,color:#5C0B07
    classDef dec fill:#E6F4EA,stroke:#137333,color:#0B3D1C
    classDef ui fill:#F3E8FD,stroke:#8430CE,color:#3B0F66
    classDef data fill:#F1F3F4,stroke:#5F6368,color:#202124
```

**Step 1, the text judge** (`_rerank_frames_with_llm`, `retriever.py:726-827`). It receives the top `3 × max_display_frames = 9` candidates (in practice the 5 hits), each as `Frame N: ` plus the **first 400 characters** of its moment text (`754-762`), and this rubric (`764-781`, verbatim):

```text
The user asked: "{query}"

Below are candidate video frames with their detected text.
Rate STRICTLY how relevant each frame is to the SPECIFIC question.

CRITICAL RULES:
- Score 8-10: Frame DIRECTLY shows the EXACT topic the user asked about
- Score 4-7: Frame is related but not specifically about the exact topic
- Score 0-3: Frame is about a DIFFERENT subtopic in the same general area

EXAMPLES of strict scoring:
- Question: 'desktop computers' → Frame showing 'DESKTOP COMPUTERS' → Score 10
- Question: 'desktop computers' → Frame showing 'TABLET COMPUTERS' → Score 1
- Question: 'desktop computers' → Frame showing 'LAPTOP COMPUTERS' → Score 2
- Question: 'ingredients' → Frame showing cooking steps (no ingredients) → Score 3

The key rule: if the frame's main heading/topic is DIFFERENT from the query,
score it LOW even if it's in the same general category.

Return ONLY a JSON array: [{"frame": NUMBER, "relevance": SCORE}, ...]

Candidates:
Frame 44: Video moment - Frame 44 at 0:08:46 ...

JSON output:
```

The first JSON array in the reply is parsed. The best score among the candidates goes into `relevance_report["text"]`, the candidates are sorted by score, and the **keep band** decides what survives (`_keep_by_relative_score`, `242-266`): if the best score is below 5 nothing is kept and *all* candidates pass on unchanged (the refusal gate decides later), otherwise every candidate within 2 points of the best and at least 5 is kept. The comparative band replaced two fixed tiers (7, then 5) whose cliff made the same question return one frame once and three the next time.

**⚠ The 400-character window.** The header and the OCR text come first, so a long slide pushes the speech out of the judge's view. For frame 44 the judge saw *no speech at all* (the cut falls inside the website address on the slide), and for frame 43 only five words of it. Over the whole corpus, of 46,047 moments with speech the judge sees all of it for 70.9 %, part of it for 26.5 % and **none of it for 2.5 %** (*measured* by rebuilding every moment text locally). Questions about what was *said* during text-heavy slides are judged mostly on the slide.

**Step 2, the vision judge** (`_rerank_frames_with_vision`, `837-961`). It receives the top `2 × max_display_frames = 6` survivors of step 1, so often only one or two frames. All images go into **one** message after an instruction with the same 0-10 rubric (`871-888`). Each image is a 1024-pixel JPEG data URL (`image_data_url`, `rag/image_payload.py:80-92`): Pillow thumbnail with Lanczos resampling, JPEG quality 82, cached by path, modification time and size. The comment there records the effect on eight frames: 14.46 MB, 8.47 s and 19,644 input tokens as PNG, against 0.76 MB, 1.41 s and 5,588 tokens as JPEG, with the same ranking. The reply is a list of `{frame_index, relevance}` in image order. An unrated image gets a neutral 4, and the same keep band applies. If the band is empty, the text judge's list stands.

**Step 3, the refusal gate** (`_should_abstain`, `116-127`). If refusal is on and the text judge's best score is **4 or less** (`ABSTAIN_MAX_TEXT_RELEVANCE`, line `113`), `retrieve_context` returns no frames, only the texts (`439-440`). The vision score is recorded but **never decides**. The comment at `63-112` records why: on the 75-question bank the text judge rated answerable questions 7 to 10 and 13 of 15 unanswerable ones 3 or less, while the vision judge spread answerable questions over 1 to 10. The cutoff sits at 4 because no question in the bank scored 4, so a one-point wobble of the judge does not cross it, and a cutoff of 5 had refused an answerable question on a re-run. No judgement (judge off, call failed, unparseable reply) means no refusal.

**Step 4, diversity** (`_select_diverse_frames`, `604-651`).

#### Figure 20. Diversity: is the next candidate allowed next to the frames already chosen?

```mermaid
flowchart TB
    S[/"next candidate in rank order"/]:::data
    F{"3 frames chosen already?"}:::dec
    P{"same image file as<br/>a chosen frame?"}:::dec
    T{"its moment start within 10 s<br/>of a chosen frame's start?"}:::dec
    H{"pHash Hamming ≤ 10<br/>to a chosen frame?"}:::dec
    GZ{"Hamming ≤ 28 AND colour ≥ 0.98<br/>AND texts agree: both empty,<br/>or plain word overlap ≥ 0.6?"}:::dec
    KEEP["choose it"]:::proc
    SKIP["skip it"]:::proc
    STOP["stop"]:::proc
    S --> F
    F -->|"yes"| STOP
    F -->|"no"| P
    P -->|"yes"| SKIP
    P -->|"no"| T
    T -->|"yes"| SKIP
    T -->|"no"| H
    H -->|"yes"| SKIP
    H -->|"no"| GZ
    GZ -->|"yes"| SKIP
    GZ -->|"no"| KEEP
    classDef proc fill:#E8F0FE,stroke:#1A73E8,color:#0B2E59
    classDef dec fill:#E6F4EA,stroke:#137333,color:#0B3D1C
    classDef data fill:#F1F3F4,stroke:#5F6368,color:#202124
```

The candidates are walked in rank order and a candidate is skipped if it would add nothing new:

- **Time.** Its first sighting (`spans[0][0]`, `_moment_start`, `592-601`) lies less than 10 s from a chosen frame's (`MIN_DISPLAY_SEPARATION_SEC`, line `501`). Measured on the Artemis re-entry, three genuinely different pictures within one second (capsule, plasma flash, capsule) told the viewer nothing new. There is deliberately no fallback that relaxes the rule.
- **Look.** Its pHash is within 10 bits of a chosen frame (`DISPLAY_DEDUP_HAMMING`), or within 28 bits with a colour correlation of at least 0.98 and agreeing text (`_is_visual_duplicate`, `562-589`). The pHash and the OCR text come from `frame_metadata`, the colour histogram from reading the PNG (`_FrameVisuals`, `518-559`). The text test here is a plain Jaccard overlap (`_word_overlap`, `504-515`), not the fuzzy one used during extraction. The thresholds are looser than at extraction on purpose: a false merge at display only promotes the next distinct frame.

**Which frame is "the most important"?** The final order is the order of the last judge that kept something. Python's sort is stable, so ties keep the previous order. Rank 1 is therefore the frame with the best vision score among those the text judge kept, or, if the vision band was empty, the best text-judge frame, and when the judges did not run, the best fused similarity. The interface numbers the cards 1 to 3 in this order.

**The memo** (`_rerank_cache`, `200-234`). Both judges store their result in `st.session_state["_rerank_cache"]`, keyed by judge, model, the lower-cased question and the exact list of candidate frame numbers. Asking the same question again in the same browser session returns the same evidence without calling the judges. Two further measures aim at the same repeatability across sessions: a fixed `seed=20261102` (`RERANK_SEED`, line `145`) and the comparative keep band.

**Parameter fallbacks** (`_safe_chat_completion`, `168-195`). Each judge call tries four parameter sets in turn (`_COMPLETION_ATTEMPTS`, `155-160`), from `temperature=0, max_tokens, seed` down to plain `max_completion_tokens`, moving on only when the error names a parameter. gpt-5.4 accepts neither `temperature=0` nor `max_tokens`, so every judge call first sends two requests that are rejected and succeeds on the third (`max_completion_tokens` with the seed). That costs round trips, not tokens.

### 5d. Context construction

#### Figure 21. What the answer model receives

```mermaid
flowchart LR
    T[/"texts: up to 5 moment texts<br/>search order, NOT filtered by the judges"/]:::data
    VM[/"video_metadata from load_demo_data:<br/>filename, frame_count, output_folder,<br/>transcription (the FULL transcript),<br/>frames_with_text,<br/>transcription_segments (ALL of them)"/]:::issue
    Q[/"question"/]:::data
    IMG[/"frames chosen in 5c, 0 to 3"/]:::data
    J1["context_str = texts joined by newlines"]:::proc
    J2["metadata_str = json.dumps(video_metadata)"]:::proc
    TPL[("DEFAULT_PROMPT, rag/prompts.py:13-32<br/>(or the Settings text area, custom_prompt_text)")]:::store
    FMT["template.format(context_str, query_str, metadata_str)"]:::proc
    ENC["image_data_url: 1024 px JPEG, quality 82"]:::proc
    MSG[/"one user message: the text,<br/>then up to 5 images"/]:::data
    T --> J1 --> FMT
    VM --> J2 --> FMT
    Q --> FMT
    TPL --> FMT --> MSG
    IMG --> ENC --> MSG
    classDef proc fill:#E8F0FE,stroke:#1A73E8,color:#0B2E59
    classDef store fill:#FEF7E0,stroke:#B06000,color:#4A2C00
    classDef data fill:#F1F3F4,stroke:#5F6368,color:#202124
    classDef issue fill:#FFF4E5,stroke:#E8710A,color:#5C2B00,stroke-dasharray:4 3
```

`ResponseGenerator.generate` (`rag/generator.py:49-79`) fills the template with three strings. The template, verbatim (`rag/prompts.py:13-32`):

```text
You are answering a viewer's question about a video, using the retrieved context below.

The context includes:
1. OCR text extracted from video frames (actual text shown on screen)
2. Audio transcription (spoken words)
3. Frame metadata (frame numbers, timestamps)

Context from video:
{context_str}

Video info: {metadata_str}

Question: {query_str}

Write the answer for the viewer, based only on what is shown or said in the video:
- Use clear, natural prose in short paragraphs. Simple dash lists are fine where they genuinely help; do not over-structure a short answer.
- You may highlight a few key terms or short section titles in bold using **double asterisks**. Do NOT use markdown headings (#, ##, ###), tables, or nested lists.
- Do NOT mention frame numbers, image file names, or timestamps. The interface already shows the supporting frames and their video positions. Only describe WHERE or WHEN something appears if the question itself asks about location or timing in the video (e.g. "when does the speaker discuss X?").

Answer:
```

- **`{context_str}`** is every moment text that passed the 0.25 threshold, in search order (`generator.py:59`). The judges do not filter it, so in the example the three moments the text judge rated 3 and 4 are in the prompt too. On a refusal the texts are passed as well, which is what lets the answer say what the video does cover.
- **`{metadata_str}`** is `json.dumps(video_metadata)` (`generator.py:60`). For a video opened from the library that dictionary comes from `load_demo_data` (`demo_manager.py:397-409`) and holds the **full transcript and every timed segment**, plus the absolute path of the folder.
- **`{query_str}`** is the question as typed.
- The frames are attached as images, at most 5 (`generator.py:160`), in practice the 0 to 3 chosen frames.

<a id="issue-2"></a>**⚠ ISSUE 2: the whole transcript is in every answer prompt.** *Measured*: the metadata string is 37,777 characters for the example video (the 14,773-character transcript plus the 156 segments with their times), with a median of 20,062 and a maximum of 56,313 characters over the 118 processed folders. The prompt of the first example question had 42,820 characters, of which the five moment texts and the template were about 5,000. Consequences:

- The answer model can use speech that retrieval never selected. Answers are grounded in the video, but not only in the retrieved moments. Answers to refused questions are written from the retrieved moment texts (passed on by design) and the complete transcript, so a refusal withholds the frames but not necessarily the answer. In the two refusals of answerable questions that participants rated 5, the answer was right and its fact is on screen in the video (the cricket total 241 on the scoreboard at 2:55, "GOETZE" in the full-time caption at 9:30). Neither fact is in the five retrieved moment texts (*checked* 31 October 2026). 241 is not in the transcript or the metadata either, so gpt-5.4-mini wrote it from its own knowledge of the match, which the file name in the metadata identifies. The transcript names the scorer only as "Mario got to smile for the world" (segment at 492 s, a misrecognition of "Mario Götze"), and the model completed the surname from the same knowledge.
- On-screen text, by contrast, reaches the model only through the 5 moment texts and the attached frames.
- Cost and latency: at about 4 characters per token, roughly 9,000 extra input tokens per answer for the example video and 5,000 for the median video, which the retrieval design was meant to avoid (estimate).
- Chapter 4 of the thesis says the answer is generated "from the text of all retrieved moments and from the selected frames". That is incomplete, and the refusal notice in the interface ("The answer above comes from the transcript and the on-screen text") is accurate only because the whole transcript is present.

A fix would pass only `filename` and `frame_count`. As with ISSUE 1, that changes the study system and belongs in a separate condition.

### 5e. The LLM call

#### Figure 22. Generation, model choice and retries

```mermaid
flowchart TB
    GEN["ResponseGenerator.generate"]:::proc
    PRV{"llm_provider"}:::dec
    OAI["_generate_with_openai(prompt, image paths)"]:::proc
    OTH["other providers, not used in the study:<br/>GWDG internvl3.5-30b-a3b and llama-3.3-70b-instruct,<br/>Gemini 2.0 Flash, Mistral"]:::proc
    IM{"at least one image attached?"}:::dec
    M1["model gpt-5.4"]:::proc
    M2["model gpt-5.4-mini<br/>(every refusal)"]:::proc
    RL["APIRateLimiter.call_with_retry<br/>15 per minute, 1.0 s spacing,<br/>3 tries, waits 5, 10, 20 s on rate errors"]:::proc
    OC["_openai_create: chat.completions.create(<br/>max_completion_tokens=4096),<br/>retry with max_tokens for older models"]:::proc
    API{{"OpenAI API"}}:::ext
    TXT{"content empty?"}:::dec
    A1[/"answer text"/]:::data
    A2[/"reasoning_content, or<br/>'The model returned an empty response'"/]:::data
    ER["exception: st.error, and the text<br/>'Error with OpenAI: ...' becomes the answer"]:::issue
    GEN --> PRV
    PRV -->|"openai (the study)"| OAI
    PRV -->|"other"| OTH
    OAI --> IM
    IM -->|"yes"| M1 --> RL
    IM -->|"no"| M2 --> RL
    RL --> OC
    OC -.-> API
    OC --> TXT
    TXT -->|"no"| A1
    TXT -->|"yes"| A2
    OAI -.-> ER
    classDef proc fill:#E8F0FE,stroke:#1A73E8,color:#0B2E59
    classDef ext fill:#FCE8E6,stroke:#C5221F,color:#5C0B07
    classDef dec fill:#E6F4EA,stroke:#137333,color:#0B3D1C
    classDef data fill:#F1F3F4,stroke:#5F6368,color:#202124
    classDef issue fill:#FFF4E5,stroke:#E8710A,color:#5C2B00,stroke-dasharray:4 3
```

**Provider.** `_init_state` sets `llm_provider = "openai"` whenever `OPENAI_API_KEY` exists (`app.py:3022-3055`), with `gpt-5.4` for answers with images, `gpt-5.4-mini` for text-only answers, and `gpt-5.4` for both judges (`3045-3048`). The comment there records why gpt-5.5 was dropped: 14.5 s per answer against 7.2 s, with ratings at least as good on gpt-5.4.

**Model choice per answer** (`_generate_with_openai`, `generator.py:142-180`). If at least one frame image could be encoded, the vision model answers, otherwise the chat model does. Every refusal is therefore written by `gpt-5.4-mini`, while the study log records `gpt-5.4` for all answers (`app.py:6702`, ⚠ minor).

**The request** (`_openai_create`, `182-218`). One user message with the text part and the image parts, `max_completion_tokens=4096` and the provider's default temperature (gpt-5.x accepts no other). If an older model rejects that parameter, the call is repeated with `max_tokens`. An empty `content` falls back to `reasoning_content`, then to a fixed message naming the `finish_reason`.

**Rate limiting** (`utils/rate_limiter.py:12-68`). Only answer generation goes through `APIRateLimiter`, created in the app with 15 requests per minute and at least 1.0 s between requests (`app.py:3007`). Rate errors (`rate`, `429`, `quota`) are retried after 5, 10 and 20 s. The judges and the embeddings bypass it and rely on their own retries.

**Errors.** An exception inside `_generate_with_openai` is caught and its message returned *as the answer* (`178-180`), which `_run_query` then logs like any answer. No answer in the frozen study data starts with an error text (*measured*), so this did not happen in the study.

### 5f. Rendering, playback and logging

#### Figure 23. From the stored answer to the screen and the study log

```mermaid
flowchart TB
    ST["_run_query stores last_query, last_response,<br/>last_frames, last_matched_texts, latency"]:::proc
    LOG["study_logger.log_answer<br/>interactions row, retrieved_frames rows"]:::proc
    DB[("study.db and study_events.jsonl")]:::store
    RR["Streamlit rerun"]:::proc
    RA["_render_answer_section"]:::proc
    QB(["question bubble, HTML-escaped"]):::ui
    AB(["answer bubble: _format_answer_html<br/>escape, bold, lists, line breaks"]):::ui
    HF{"frames to show?"}:::dec
    GRID(["'Where this came from': 1 to 3 cards<br/>image, rank, h:mm:ss stamp,<br/>button 'Play from h:mm:ss'"]):::ui
    NOF(["refusal notice:<br/>'No matching moment in this video'"]):::ui
    CLK(["participant clicks Play from"]):::ui
    PI["_play_inline: remember card and start,<br/>log_play_moment"]:::proc
    LI["_lead_in_start: start of the sentence spoken<br/>at that second, 1.5 to 8 s earlier"]:::proc
    VID(["st.video(cached bytes, start_time=int(start),<br/>autoplay) inside the same card"]):::ui
    RAT(["ratings: correctness, trust, helpfulness 1 to 5,<br/>frames right?, duplicates? (2 or more frames)"]):::ui
    SRC(["'Source of answer' panel: every span,<br/>Play buttons for the main player"]):::ui
    ST --> LOG --> DB
    ST --> RR --> RA --> QB & AB --> HF
    HF -->|"yes"| GRID --> CLK --> PI --> LI --> VID
    HF -->|"no"| NOF
    RA --> RAT & SRC
    PI --> DB
    classDef proc fill:#E8F0FE,stroke:#1A73E8,color:#0B2E59
    classDef store fill:#FEF7E0,stroke:#B06000,color:#4A2C00
    classDef dec fill:#E6F4EA,stroke:#137333,color:#0B3D1C
    classDef ui fill:#F3E8FD,stroke:#8430CE,color:#3B0F66
```

**Logging first** (`app.py:6640-6715`). The answer, the shown frames (rank, `frame_number`, `timestamp_sec`, first and last span second, first 500 characters of OCR), the settings and the latency are written before the page is redrawn, so an answer the participant never rates is still recorded. `abstained` is logged as *no frame shown while refusal is enabled* (`6697-6698`). Each event goes to the JSON Lines mirror and to SQLite (`utils/study_logger.py:1-20`).

**The answer bubble** (`_render_answer_section`, `app.py:5628`). `_format_answer_html` (`49-102`) escapes HTML, turns stray headings and `**bold**` into bold, dash and number lines into real lists, and blank lines into breaks. Latency and model are shown only to the facilitator.

**The evidence grid** (`5698-5785`). Under *Where this came from, N moments*, one to three cards in the judges' order. One frame sits in the middle column of a 1:2:1 grid and two frames use a 2:2:1 grid, so a single frame is not blown up to full width. Each card shows the PNG from disk, its rank, the stamp `timestamp_str` and a button *Play from h:mm:ss* with the first on-screen second.

**Playback in place** (`_play_inline`, `473-502`, and `_lead_in_start`, `532-548`). A click stores the card and a start time and logs a `playbacks` row. On the rerun the card replaces its image with `st.video(..., start_time=int(start), autoplay=True)`, fed from bytes cached in memory (`_video_bytes`, `6721-6738`), so a large video (the biggest is 636 MB) is not re-read on every click. The start is the beginning of the sentence being spoken when the content appeared, at least 1.5 s (`MOMENT_LEAD_IN_SEC`, line `375`) and at most 8 s (`MOMENT_MAX_LEAD_SEC`, line `516`) before it. For frame 44 that is 520.72 s, played from 8:40.

**No frames.** A refusal shows a designed notice instead of the grid (`5786-5806`): *No matching moment in this video. Nothing on screen answers this, so no frame is shown rather than the nearest unrelated one. The answer above comes from the transcript and the on-screen text.*

**Ratings and provenance.** Three 1-5 scales, the frame question when frames are shown and the duplicates question when two or more are shown, saved automatically when complete (`5808` onwards). The collapsed *Source of answer* panel lists every span of every shown frame with its own Play button, which seeks the main player through `_seek_player_to` (`6020-6062`, `445-470`). The facilitator also sees the matched moment texts under *Retrieval details* (`6073` onwards).

---

## 6. Worked example, end to end

Both questions are the curated suggestions of the cybersecurity lecture (`demo_metadata.json`). They were sent through the real pipeline on 31 October 2026 with the study's settings, with thin wrappers recording what passed between the steps and nothing written to the study database. Each took 3 OpenAI calls (two judges, one answer) and 4 Gemini embedding calls, two of them for an extra search that recorded the raw scores.

### Figure 24. Call chain of "Which example does the presenter give of an attack on integrity?" with the real values

```mermaid
flowchart TB
    Q(["Which example does the presenter give<br/>of an attack on integrity?"]):::ui
    K[/"keywords: example, give, attack, integrity"/]:::data
    E["Gemini query embedding, 3072-d<br/>two calls, 0.81 s together with the search"]:::proc
    S["Chroma, 5 nearest moments, similarity (cosine):<br/>44: 0.6217 (0.762), 43: 0.6188 (0.760), 38: 0.6097,<br/>36: 0.6095, 47: 0.6024. Image hits: none"]:::proc
    KW["keyword score +0.15 for all five (2 of 4 words found)<br/>fused: 44: 0.772, 43: 0.769, 38: 0.760, 36: 0.760, 47: 0.752"]:::proc
    TJ["text judge, gpt-5.4, 4.0 s<br/>44: 9, 43: 8, 38: 3, 36: 3, 47: 4<br/>band: score ≥ max(5, 9 - 2) = 7, keeps 44 and 43"]:::proc
    VJ["vision judge, gpt-5.4, 2 images, 2.4 s<br/>44: 9, 43: 2<br/>band: score ≥ 7, keeps 44"]:::proc
    AB{"best text score 9 ≤ 4?"}:::dec
    DV["diversity: 44 alone"]:::proc
    P["prompt of 42,820 characters:<br/>5 moment texts + 37,777 characters of video metadata<br/>+ frame_0044.png as a 1024 px JPEG"]:::proc
    G["gpt-5.4 writes the answer, 2.3 s"]:::proc
    R(["one card: frame 44, stamp 0:08:46, 'Play from 0:08:46'<br/>a click plays from 520.72 s, the player starts at 8:40"]):::ui
    Q --> K & E
    E --> S --> KW
    K --> KW
    KW --> TJ --> VJ --> AB
    AB -->|"no"| DV --> P --> G --> R
    classDef proc fill:#E8F0FE,stroke:#1A73E8,color:#0B2E59
    classDef dec fill:#E6F4EA,stroke:#137333,color:#0B3D1C
    classDef ui fill:#F3E8FD,stroke:#8430CE,color:#3B0F66
    classDef data fill:#F1F3F4,stroke:#5F6368,color:#202124
```

| Step | Function (file) | Input | Output | Example value |
|---|---|---|---|---|
| 1 Open the video | `_load_demo_video` → `load_demo_data`, `load_persisted_index` (`app.py:6749`, `demo_manager.py:383`, `indexer.py:348`) | video folder | frame records, video metadata, index and retriever | 85 records, 156 segments, 85 moment vectors in Chroma, 0 image vectors |
| 2 Submit | `_run_query` (`app.py:6512`) | question | | the question above |
| 3 Keywords | `_extract_keywords` (`retriever.py:130`) | question | keyword list | `example, give, attack, integrity` |
| 4 Embed | `_get_query_embedding` (`embeddings.py:149`) | question | 3072-d unit vector | 2 calls, text side and image side |
| 5 Search | LlamaIndex `retrieve`, Chroma | vector | 5 moment nodes with `exp(-d)` | 44: 0.6217, 43: 0.6188, 38: 0.6097, 36: 0.6095, 47: 0.6024 |
| 6 Threshold, keywords | `retrieve_context` (`retriever.py:317-359`), `_calculate_keyword_score` (`654`) | nodes | `text_scored`, `texts` | +0.15 each, all 5 texts kept for the prompt |
| 7 Fusion and sort | `retriever.py:361-397` | text and image scores | ranked candidates | 44: 0.7717, 43: 0.7688, 38: 0.7597, 36: 0.7595, 47: 0.7524 |
| 8 Text judge | `_rerank_frames_with_llm` (`726`) | 5 candidates, 400 characters each | kept list, best score | `[{"frame":44,"relevance":9},{"frame":43,"relevance":8},{"frame":38,"relevance":3},{"frame":36,"relevance":3},{"frame":47,"relevance":4}]` → 44, 43; best 9 |
| 9 Vision judge | `_rerank_frames_with_vision` (`837`) | frames 44 and 43 as JPEGs | kept list | `[{"frame_index": 0, "relevance": 9}, {"frame_index": 1, "relevance": 2}]` → 44 |
| 10 Refusal gate | `_should_abstain` (`116`) | best text score | show or refuse | 9 > 4, show |
| 11 Diversity | `_select_diverse_frames` (`604`) | [44] | [44] | nothing to compare |
| 12 Paths | `retriever.py:454` | | image paths | `frames/frame_0044.png` |
| 13 Prompt | `ResponseGenerator.generate` (`generator.py:49-66`) | 5 texts, video metadata, question | prompt text | 42,820 characters |
| 14 Answer | `_generate_with_openai` → `_openai_create` (`generator.py:142`, `182`) | prompt and 1 image | answer text | gpt-5.4, 2.32 s |
| 15 Store and log | `_run_query` (`app.py:6640-6715`), `log_answer` | answer, frames | session state, database rows | rank 1, frame 44, 526.53 s, span 526.53 to 542.28 s |
| 16 Render | `_render_answer_section` (`app.py:5628`) | session state | answer and one card | stamp `0:08:46`, button *Play from 0:08:46* |
| 17 Play | `_play_inline` → `_lead_in_start` (`app.py:473`, `532`) | 526.53 s | start second | 520.72 s, `st.video(start_time=520)` |

The answer, as generated:

> The presenter gives a few **integrity attack** examples.
>
> She says attacks on integrity include:
> - **penetrating a web server** to embed malware into web pages and corrupt the system
> - **maliciously accessing a financial server** to falsify financial records
> - a hacker **turning your machine into a zombie computer** so they can control it without you knowing
>
> So one clear example is **breaking into a financial server to falsify financial records**.

**What the example shows.**

- **The moment idea works.** The answer is spoken, not written on the slide, and the speech sits in frame 44's moment, so the search found the frame that was on screen while it was said.
- **Three of five search hits are one slide.** Frames 43, 44 and 47 are states of the same slide build ([3b](#3b-duplicate-detection-and-on-screen-spans)). The judges removed 43 and 47, and had 43 survived, diversity would have removed it (2 bits apart, first sightings 2.9 s apart).
- **The text judge decided from the slide.** Its 400-character window ended inside the slide's web address for frame 44, so it never saw the speech that answers the question. It still scored 9, because "Integrity" and "Web Penetration" are on the slide.
- **The prompt carried far more than the evidence.** About 88 % of the 42,820 characters were the video metadata with the full transcript ([ISSUE 2](#issue-2)).

### Figure 25. The unanswerable suggestion: one point above the refusal line

```mermaid
flowchart TB
    Q(["How much does the Edureka cybersecurity<br/>certification cost?"]):::ui
    S["Chroma: 12: 0.554 (cosine 0.705), 18: 0.5525,<br/>17: 0.5371, 26: 0.5362, 68: 0.531<br/>keywords much, edureka, cybersecurity, certification, cost:<br/>+0.18 each (3 of 5 found)"]:::proc
    TJ["text judge: 12: 5, 18: 3, 17: 3, 26: 2, 68: 1<br/>best 5, band ≥ 5 keeps frame 12"]:::proc
    VJ["vision judge: 12: 3<br/>band empty, frame 12 stays"]:::proc
    AB{"best text score 5 ≤ 4?"}:::dec
    SH(["shown: frame 12, the agenda slide,<br/>stamp 0:00:39"]):::ui
    A(["answer: the video does not mention the price"]):::ui
    Q --> S --> TJ --> VJ --> AB
    AB -->|"no, by one point"| SH --> A
    classDef proc fill:#E8F0FE,stroke:#1A73E8,color:#0B2E59
    classDef dec fill:#E6F4EA,stroke:#137333,color:#0B3D1C
    classDef ui fill:#F3E8FD,stroke:#8430CE,color:#3B0F66
```

The question was written to be unanswerable. The agenda slide's text includes *Cybersecurity Certification Training*, so the text judge rated it "related" (5), one point above the refusal line of 4. The vision judge rated it 3, but the vision score never decides. The answer text is right:

> The video does **not mention the price** of the Edureka cybersecurity certification training.
>
> What is shown on screen is the course name and website link for **“Cybersecurity Certification Training”** at Edureka, but no cost or fee is stated in the visible text or spoken audio.
>
> If you want, I can also tell you what the video **does** say about the course topic and agenda.

The interface nevertheless presents frame 12 under *Where this came from*. The text refuses while the evidence panel suggests support. This is the price of the cutoff at 4, which was set to keep wrong refusals of answerable questions at zero (`retriever.py:85-112`). In the study, the system declined 18 of the 22 unanswerable suggestions that participants asked, and 1 of the 32 answerable ones (thesis, Chapter 6).

---

## 7. Configuration reference

Every value the pipeline depends on, with its place in the code.

| Stage | Name | Value | Where | Effect |
|---|---|---|---|---|
| Extraction | `hist_threshold` | 0.7 | `video_processor.py:141` | histogram correlation below this is a scene change |
| | `diff_threshold` | 15.0 | `:142` | mean grey difference above this is a scene change |
| | `min_interval` | 0.3 s | `:143` | no scene or text trigger sooner after a save |
| | `max_interval` | 2.0 s | `:144` | heartbeat |
| | `extract_method` | `hybrid` | `:145` | histogram OR pixel difference |
| | `ocr_check_interval_sec` | 1.0 s | `:146` | spacing of the OCR checks |
| | `ocr_text_change_threshold` | 0.6 | `:147` | text similarity below it means changed text (trigger, gray zone, banner exception) |
| | `dedup_hash_threshold` | 4 bits | `:148` | tier-1 duplicate |
| | `GRAY_ZONE_BITS` | 24, so up to 28 bits | `:44` | ambiguous hash range |
| | `GRAY_ZONE_HIST_FLOOR` | 0.80 | `:65` | colour must not contradict agreeing text |
| | `GRAY_ZONE_HIST_CORREL` | 0.98 | `:45` | colour needed when neither frame has text |
| | `span_merge_gap_sec` | 4.0 s | `:313` | stretch the last span, or open a new one |
| | histogram bins | 64 and 8 per channel | `frame_extractor.py:22`, `97` | trigger histogram and gray-zone histogram |
| | pHash | 32x32 grey, 8x8 DCT, 64 bits | `frame_extractor.py:45-60` | fingerprint |
| | `TOKEN_MATCH_RATIO` | 0.82 | `frame_extractor.py:143` | two OCR words count as the same word |
| OCR | engine | EasyOCR, English | `ocr_processor.py:47-49` | |
| | confidence | above 0.3, dark retry above 0.2 | `:145`, `:152` | which boxes are kept |
| | dark frame | mean grey below 100 | `:101` | triggers the retry |
| | preprocessing | invert, CLAHE 2.0 with 8x8 tiles, blur 3x3 | `:105-139` | |
| Speech | Whisper | `base`, `language="en"`, fp16 on CUDA | `video_processor.py:578-588` | |
| Moments | `AUDIO_WINDOW_SEC` | 8.0 s | `indexer.py:66` | speech attached around each span |
| Embeddings | model and size | `gemini-embedding-2`, 3072 | `.env`, `embeddings.py:352-353` | |
| | task prefixes | off (`GEMINI_TASK_PREFIX`) | `embeddings.py:178` | symmetric query and document embedding |
| | backoff | 6 attempts, 4 to 64 s | `embeddings.py:104-126` | |
| Index | collection | `video_frames`, Chroma squared L2 | `indexer.py:222-225` | similarity `exp(-d)` |
| | top-k | 5 moment texts, 3 images | `app.py:3059-3060` | |
| | index cache | 6 videos | `indexer.py:312` | |
| Retrieval | `score_threshold` | 0.25 | `app.py:3061` | minimum similarity |
| | `IMAGE_BOOST_WEIGHT` | 0.3 | `retriever.py:306` | inactive, ISSUE 1 |
| | `IMAGE_STANDALONE_MARGIN` | 0.10, weight 0.7 | `retriever.py:307`, `382` | inactive, ISSUE 1 |
| | keyword weights | 0.3, +0.4, +0.25, -0.5, -0.3, -0.4 | `retriever.py:673-721` | |
| Judges | models | gpt-5.4 (text), gpt-5.4 (vision) | `app.py:3047-3048` | |
| | candidates | 9 text, 6 vision (at most 8) | `retriever.py:415`, `429`, `843` | |
| | text window | 400 characters per moment | `retriever.py:762` | |
| | output limit | 512 and 1024 tokens | `retriever.py:787`, `918` | |
| | keep band | at least 5, within 2 of the best | `retriever.py:238-239` | |
| | unrated image | 4 | `retriever.py:945` | |
| | `RERANK_SEED` | 20261102 | `retriever.py:145` | |
| | `ABSTAIN_MAX_TEXT_RELEVANCE` | 4 | `retriever.py:113` | refusal cutoff |
| Display | `max_display_frames` | 3 | `app.py:3062` | |
| | `MIN_DISPLAY_SEPARATION_SEC` | 10.0 s | `retriever.py:501` | |
| | `DISPLAY_DEDUP_HAMMING` | 10 bits | `retriever.py:477` | |
| | `DISPLAY_GRAY_HAMMING` | 28 bits | `retriever.py:478` | |
| | `DISPLAY_GRAY_HIST_CORREL` | 0.98 | `retriever.py:479` | |
| | text agreement | 0.6, plain Jaccard | `retriever.py:585` | |
| Generation | models | gpt-5.4 with images, gpt-5.4-mini without | `app.py:3045-3046` | |
| | output limit | 4096 tokens | `generator.py:174` | |
| | images | at most 5 per prompt | `generator.py:160` | |
| | image size | 1024 px, JPEG quality 82 | `image_payload.py:41`, `45` | judges and generator |
| | rate limiter | 15 per minute, 1.0 s spacing, 3 tries | `app.py:3007`, `rate_limiter.py:51-68` | generation only |
| Playback | `MOMENT_LEAD_IN_SEC` | 1.5 s | `app.py:375` | minimum lead-in |
| | `MOMENT_MAX_LEAD_SEC` | 8.0 s | `app.py:516` | maximum lead-in |

---

## 8. Weak points, duplicate frames, bugs and dead code

### Figure 26. Where duplicate frames come from, and where they are caught

```mermaid
flowchart LR
    subgraph EXT["At extraction: the index holds near-duplicates"]
        direction TB
        E1["Same picture, new words: subtitles, tickers,<br/>slide builds. Saved by design (banner exception)"]:::proc
        E2["Tie in nearest_hash goes to the OLDEST frame,<br/>and the banner exception checks only that frame"]:::issue
        E3["A merge resets the text baseline to the OLD frame's text,<br/>so the text trigger fires again: a copy every 3 s"]:::issue
        E4["Beyond the rules: motion over 28 bits, colour below<br/>0.80 or 0.98, OCR noise below 0.6"]:::proc
    end
    subgraph RET["At retrieval"]
        direction TB
        R1["near-duplicate frames share their speech window,<br/>so their moment texts are almost identical,<br/>they rank together and fill the top 5 and the judge slots"]:::proc
    end
    subgraph DSP["At display"]
        direction TB
        D1["caught: pHash within 10 bits, first sightings<br/>under 10 s apart, gray zone with colour ≥ 0.98<br/>and agreeing text"]:::proc
        D2["not caught: frames more than 10 bits apart that a person<br/>still reads as the same, such as one speaker in two poses,<br/>one scene in two framings, one fact on two slides"]:::issue
    end
    P(["participants: 'duplicates: yes' for 13 of 60<br/>answers with two or more frames"]):::ui
    E1 & E2 & E3 & E4 --> R1 --> D1 & D2
    D2 --> P
    classDef proc fill:#E8F0FE,stroke:#1A73E8,color:#0B2E59
    classDef ui fill:#F3E8FD,stroke:#8430CE,color:#3B0F66
    classDef issue fill:#FFF4E5,stroke:#E8710A,color:#5C2B00,stroke-dasharray:4 3
```

Duplicates are fought twice, and the two stages answer different questions. **Extraction** asks "is this the same content as a saved frame?" and decides with the hash and the on-screen text. **Display** asks "would this frame tell the viewer anything new next to the ones already chosen?" and decides with the hash, the colour, the text and the time.

- **By design.** A picture whose words changed is new content to the extractor. Over the corpus, 6,476 frames (13.8 %) lie within 4 bits of an earlier frame and were saved only because their text differed (*measured*, [3b](#3b-duplicate-detection-and-on-screen-spans)). For a ticker or a slide build that is right. To a viewer, two such frames side by side may still look the same, which is why display tests the picture first.
- **By fault.** 972 of those frames match an earlier frame within 4 bits on text as well, and 529 carry practically the same text. They exist because of the tie and the text-baseline loop shown with frames 45 to 51.
- **At retrieval.** Neighbouring frames share most of their speech, so near-duplicates come back together. Three of the five hits of the worked example were one slide.
- **At display.** No pair of frames shown together in the study was within 10 bits (thesis, Chapter 6). The duplicates participants still reported most likely come from frames that differ in pixels but not in meaning. **⚠ UNCLEAR:** the examples in Figure 26 are likely causes, not measured ones, and some participants may also have counted repeated information rather than repeated pictures.

### Figure 27. Two ways a refusal is logged although no judge refused

```mermaid
flowchart TB
    RC["retrieve_context"]:::proc
    EX{"exception anywhere inside,<br/>e.g. an API error"}:::dec
    NC{"no candidate above 0.25?"}:::dec
    J["judges run normally"]:::proc
    EMPTY[/"returns no images and no texts"/]:::data
    GEN["generate with an empty context:<br/>the prompt still holds the whole transcript"]:::proc
    MINI["gpt-5.4-mini writes an answer"]:::proc
    LOG["log_answer: n_frames 0,<br/>abstained = 1 because refusal is enabled"]:::issue
    UI(["participant sees 'No matching moment'<br/>and possibly a red 'Retrieval error' message"]):::ui
    RC --> EX
    EX -->|"yes"| EMPTY
    EX -->|"no"| NC
    NC -->|"yes: judges skipped"| EMPTY
    NC -->|"no"| J
    EMPTY --> GEN --> MINI --> LOG --> UI
    classDef proc fill:#E8F0FE,stroke:#1A73E8,color:#0B2E59
    classDef dec fill:#E6F4EA,stroke:#137333,color:#0B3D1C
    classDef ui fill:#F3E8FD,stroke:#8430CE,color:#3B0F66
    classDef data fill:#F1F3F4,stroke:#5F6368,color:#202124
    classDef issue fill:#FFF4E5,stroke:#E8710A,color:#5C2B00,stroke-dasharray:4 3
```

<a id="issue-3"></a>**⚠ ISSUE 3: a failure inside retrieval is logged as a refusal.** `retrieve_context` catches every exception, shows `st.error` and returns `([], [])` (`retriever.py:458-462`). `_run_query` cannot tell that from a refusal and logs `abstained = 1`, because the field means "no frame shown while refusal is enabled" (`app.py:6697-6698`). The answer is still written, from the full transcript in the prompt. The study data contain one candidate: a refusal that took **2.68 s**, for a question not asked before in that session or any earlier one, so no memo could have skipped the judges. The other 87 refusals took at least 4.89 s (median of all 88: 6.98 s), because a real refusal needs the search, both judges and the answer. Its answer states facts from the video, which fits an answer written from the full transcript without retrieved evidence. **⚠ UNCLEAR:** the logs cannot tell whether retrieval raised an exception or found no candidate above 0.25. The case should be checked against the facilitator's notes and marked in the refusal analysis.

### All issues found

| ID | Severity | Where | What | Evidence | Suggested fix |
|---|---|---|---|---|---|
| 1 | High | `indexer.py:321-327`; LlamaIndex `_add_nodes_to_index` and `as_retriever` | Image search returns nothing: the image vectors are not loaded, and with Chroma no node ids are recorded, so even loaded vectors are never searched | 46,884 on disk, 0 loaded; loaded, still 0 image hits | search the saved vectors directly and map hits through `metadata_dict`, or rebuild with `store_nodes_override=True` ([3f](#3f-indexing-and-storage)); evaluate as a separate condition |
| 2 | High | `generator.py:60`, `demo_manager.py:397-409` | The whole transcript is in every answer prompt | 37,777 characters for the example video, median 20,062 | pass only `filename` and `frame_count`, or describe it in the thesis |
| 3 | Medium | `retriever.py:458-462`, `app.py:6697-6698` | A retrieval failure, or zero candidates, is logged as a refusal | one refusal at 2.68 s | return an error flag and write it to the `error` column |
| 4 | Medium | `video_processor.py:394-398`, `437-448`, `468-469` | Duplicate loop at extraction: oldest-frame tie and text baseline reset | frames 45 to 51; 972 text-matching and 529 practically identical frames in the corpus | compare with every frame within 4 bits and merge into the best text match; keep the candidate's own OCR as the text baseline after a merge |
| 5 | Medium | `retriever.py:762` | The text judge reads only 400 characters per moment | speech unseen for 2.5 % of moments with speech, partly seen for 26.5 % | put the speech before the OCR, shorten the OCR, or raise the limit |
| 6 | Low | `indexer.py:137-138` | "on screen until" uses the end of the last span | frame 12: "until 273.0s" for three short sightings | list the spans, or write "seen at" |
| 7 | Low, latent | `retriever.py:319`, `369`, `376-383` | Text and image scores on different scales under one threshold | `exp(2·cos - 2)` against cosine | convert both to cosine; matters once ISSUE 1 is fixed |
| 8 | Low, latent | `retriever.py:890-907`, `944-946` | Vision scores are matched to candidates by position even when an image was skipped | `valid_indices` is built but never used | map the reply through `valid_indices` |
| 9 | Low | `app.py:6702` | The log names gpt-5.4 for refusals written by gpt-5.4-mini | 88 refusal rows | log the model actually used |
| 10 | Low | `generator.py:178-180` | A generation error becomes the answer text | none in the study data | re-raise to `_run_query`'s error path |
| 11 | Low | `retriever.py:155-195` | Each judge call sends two requests that gpt-5.4 rejects first | follows from the parameter list | start with `max_completion_tokens` and the seed |
| 12 | Low | `video_processor.py:487-495` | Frames saved by the text trigger keep OCR without the dark-frame retry | 47 of 85 frames in the example | run the retry when saving |
| 13 | Low | `video_processor.py:502`, `demo_manager.py:329` | Absolute paths in `frame_metadata.json` and in the index metadata | `D:\RAG_openai_gemini\...` in every record | store paths relative to the video folder |
| 14 | Info | `embeddings.py:142`, `150`, `178` | Query and moments embedded symmetrically | prefixes never compared | test `GEMINI_TASK_PREFIX=true` offline |
| 15 | Info | `retriever.py:130-136`, `671` | Keywords match as substrings, and length is checked before punctuation is stripped | "AI?" keeps "ai", which matches inside "again" | match whole words |
| 16 | Info | `indexer.py:228-231` | The FAISS branch builds a 768-dimensional index for 3072-dimensional vectors | `faiss.IndexFlatL2(768)` | use the embedder's dimension, or remove the branch |

### Dead code and write-only output

| Item | Where | Status |
|---|---|---|
| `_find_nearest_frame` | `indexer.py:51-56` | defined, never called |
| `ImprovedFrameExtractor.find_duplicate` | `frame_extractor.py:84-93` | never called, extraction uses `nearest_hash` directly |
| `text_data/frame_NNNN_content.txt` | written by `generate_frame_text_documents` (`video_processor.py:621-647`), copied by `save_demo_data` (`demo_manager.py:373-378`) | in every video folder, never read |
| `all_frames_text_content.txt`, `frames_data.json` | `video_processor.py:649-691` | written into the scratch folder, deleted with it |
| image fusion and image-only frames | `retriever.py:326-330`, `367-386` | never reached because of ISSUE 1 |
| "Full Audio Transcription" document | `indexer.py:158-167` | never created, every video has segments |
| `duration` in `demo_metadata.json` | `demo_manager.py:367` | always "unknown"; the app reads the length from the video file (`video_duration_sec`, `179-197`) |

### What this means for the thesis

1. **Describe the system as it ran.** Retrieval in the study was text-only over moments, and the answer prompt held the full transcript. Chapters 2, 4 and 5 should say so, and the image-search fault can be reported as a finding of the final code review.
2. **Keep the offline run comparable.** Run it on the unchanged code so that it describes the system the participants used. A version with ISSUE 1 and ISSUE 2 fixed would be a second condition, not a replacement.
3. **Refusal analysis.** Mark the 2.68 s refusal as a possible system failure.
4. **RQ2 recommendations.** ISSUE 4 (compare with every close frame, keep the text baseline) and ISSUE 5 (put the speech where the judge can read it) are concrete, measured recommendations about reliable, duplicate-free evidence.

---

## 9. Glossary

| Term | Meaning in this system |
|---|---|
| Abstention, refusal | showing no frames because the text judge rated every candidate 4 or less; the answer is still written |
| Banner exception | the rule that saves a hash-duplicate anyway when it came from the text trigger and its words differ from the matched frame |
| Candidate | a decoded frame that fired a trigger and now faces the duplicate check |
| Chroma | the local vector database holding the moment vectors, collection `video_frames`, in `chroma_db/` |
| CLAHE | contrast-limited adaptive histogram equalisation, used to make dark frames readable |
| Context string | the moment texts joined for the answer prompt (`{context_str}`) |
| Data URL | an image embedded in a request as base64 text, `data:image/jpeg;base64,...` |
| DCT | discrete cosine transform, which turns pixels into frequencies; the pHash keeps the lowest ones |
| Diversity selection | the final pick of at most three frames that are neither look-alikes nor within 10 s of each other |
| Docstore | `index_store/docstore.json`, LlamaIndex's copy of every document and its metadata |
| Embedding | a 3072-number vector from `gemini-embedding-2`; similar meaning, close vectors |
| Fusion | combining text and image search scores into one ranking; inactive in practice |
| Gray zone | a hash distance of 5 to 28 bits, where the on-screen text decides whether two frames are the same |
| Hamming distance | the number of differing bits between two 64-bit hashes |
| Heartbeat | the `max_interval` trigger that samples the video at least every 2 s |
| Image document | a frame image as a LlamaIndex document, embedded but never loaded back |
| Judge | a gpt-5.4 call that scores candidates from 0 to 10, the text judge on moment texts, the vision judge on frame images |
| Keep band | the candidates within 2 points of the best judge score and at least 5 |
| Keyword score | a small bonus or penalty for the question's words appearing in a moment text |
| Lead-in | how far before a frame's first sighting playback starts: the start of the sentence then being spoken, 1.5 to 8 s |
| Memo | the per-session store of judge results that makes a repeated question return the same frames |
| Metadata string | `json.dumps(video_metadata)` in the prompt, including the full transcript |
| Moment, moment document | one frame's header, on-screen text and nearby speech as one searchable text |
| pHash | perceptual hash, a 64-bit fingerprint of a frame's coarse structure |
| Relevance report | the best text and vision judge scores of one question, read by the refusal gate |
| Similarity `exp(-d)` | LlamaIndex's conversion of Chroma's squared distance, equal to `exp(2·cos - 2)` for unit vectors |
| SimpleVectorStore | LlamaIndex's in-memory vector store, used for the image vectors |
| Span | an interval during which a frame's content was on screen; a frame has one per sighting |
| Speech window | 8 s on both sides of each span; a segment whose midpoint falls inside joins the moment |
| Text similarity | the fuzzy Jaccard index of extraction, where near-identical words count as one |
| Top-k | how many nearest results a search returns: 5 moment texts and 3 images |
| Virtual save | a merge that resets the save clock and baselines as if a frame had been saved |
| Whisper segment | a stretch of speech with start and end times, the unit that is attached to moments |
| Word overlap | the plain Jaccard index used at display, exact words only |
