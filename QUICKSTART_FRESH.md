# QUICKSTART — Fresh start, from zero

This builds the whole system from scratch: install → keys → add videos →
preprocess (frames + OCR + transcription) → build the Gemini multimodal
index → run. For a fresh build you do NOT need reindex.py — prepare_demo.py
builds the index directly.

## 0. Requirements on your machine
- Python 3.10–3.12
- ffmpeg (Whisper needs it). Windows: `winget install Gyan.FFmpeg` or
  download from ffmpeg.org and add to PATH.

## 1. Unzip and create a virtual environment
```powershell
# Unzip to e.g. D:\RAG_JinaCLIP_Gemini
cd D:\RAG_JinaCLIP_Gemini
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
(First install pulls EasyOCR + Whisper, which include a torch build — a few
hundred MB. That's only used for OCR/transcription, not for embeddings.)

## 2. Get your two API keys
- Google (embeddings): see GET_GEMINI_KEY below → put in GOOGLE_API_KEY
- OpenAI (rerank + generation): https://platform.openai.com/api-keys →
  put in OPENAI_API_KEY

## 3. Configure .env
Rename `.env.example` → `.env` and fill in both keys:
```
OPENAI_API_KEY=sk-...
GOOGLE_API_KEY=...
EMBEDDING_PROVIDER=gemini
GEMINI_EMBED_MODEL=gemini-embedding-2
GEMINI_EMBED_DIM=3072
TEXT_ONLY_EMBEDDINGS=false
USE_LOCAL_EMBEDDINGS=false
```

## 4. Create the video folders
```powershell
python prepare_demo.py
```
On the first run with no videos, it creates `demo_videos/` with one folder
per category:
```
demo_videos/
  lecture_slides/
  coding_tutorial/
  conference_talk/
  documentary/
  howto_cooking/
  news_report/
  whiteboard/
```

## 5. Drop your videos in
Put each video in the matching category folder, e.g.
`demo_videos/coding_tutorial/python_tutorial.mp4`. One video per category is
enough to start. Supported: .mp4, .mov, .mkv, .avi.

## 6. Preprocess + build the index
```powershell
python -u prepare_demo.py
```
For each video this:
  1. extracts frames,
  2. runs OCR on each frame (EasyOCR),
  3. transcribes the audio with timestamps (Whisper),
  4. embeds every moment (OCR+audio text) AND every frame image with
     gemini-embedding-2 into ONE unified index.
Already-processed videos are skipped, so it's safe to re-run.

(Whisper transcription is the slow part the first time. The Gemini indexing
makes ~2 API calls per frame — a few minutes per video.)

## 7. Run the app
```powershell
streamlit run app.py
```
Sidebar should read: "Gemini Embedding 2 (gemini-embedding-2, 3072-dim)".
Pick a video, ask a question. Generation + reranking run on OpenAI.

## When do I need reindex.py?
Only if you change the embedder or its dimension LATER (e.g. switch
GEMINI_EMBED_DIM to 1536, or try GEMINI_TASK_PREFIX=true) and want to
rebuild the index WITHOUT re-extracting frames/OCR/audio. For a first build,
ignore it.

## Adding more videos later
Drop new files into the category folders and run `python -u prepare_demo.py`
again — only the new videos are processed.
