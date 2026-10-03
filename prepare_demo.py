"""
prepare_demo.py - Auto-process all videos from demo_videos/ folder.

SIMPLE WORKFLOW:
    1. Put your videos in category folders:

        demo_videos/
        ├── lecture_slides/
        │   ├── any_lecture_video.mp4
        │   └── another_lecture.mp4
        ├── coding_tutorial/
        │   └── python_basics.mp4
        ├── documentary/
        │   └── crashcourse_ai.mp4
        ├── conference_talk/
        │   └── ted_talk.mp4
        └── howto_cooking/
            └── cooking_recipe.mp4

    2. Run: python prepare_demo.py

    3. Done! All videos are processed and ready for demo mode.

SUPPORTED CATEGORIES (folder names):
    lecture_slides, coding_tutorial, conference_talk, documentary,
    howto_cooking, science_medical, news_report, whiteboard

VIDEO FORMATS: .mp4, .avi, .mov, .mkv, .webm
"""

import json
import os
import sys
import shutil
import time

# This script prints emoji, and on Windows a redirected stdout defaults to
# cp1252, which cannot encode them. Sending the output to a file, which is
# exactly what an overnight run over the whole corpus needs, killed the run
# on its first status line before any video was touched. Reconfiguring with
# a replacement fallback means the run survives wherever it is pointed.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, OSError):
    pass

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ── Mock Streamlit for command-line usage ────────────────
import types
_mock_st = types.ModuleType("streamlit")
def _noop(*a, **kw): pass
def _mock_print(*a, **kw):
    if a:
        msg = str(a[0]).replace("**", "").replace("*", "")
        print(f"  {msg}")
for attr in ["info", "success", "warning", "error", "text", "markdown",
             "subheader", "caption", "code", "balloons", "stop"]:
    setattr(_mock_st, attr, _mock_print)

class _MockProgress:
    def progress(self, val):
        bar_len = 40
        filled = int(bar_len * val)
        bar = "█" * filled + "░" * (bar_len - filled)
        print(f"\r  Progress: |{bar}| {val*100:.0f}%", end="", flush=True)
        if val >= 1.0:
            print()

_mock_st.progress = lambda val: _MockProgress()

class _MockEmpty:
    def text(self, *a): pass
_mock_st.empty = lambda: _MockEmpty()

class _MockCol:
    def metric(self, *a, **kw): pass
    def __enter__(self): return self
    def __exit__(self, *a): pass
_mock_st.columns = lambda n: [_MockCol() for _ in range(n if isinstance(n, int) else len(n))]

class _MockCtx:
    def __enter__(self): return self
    def __exit__(self, *a): pass
_mock_st.expander = lambda *a, **kw: _MockCtx()
_mock_st.spinner = lambda *a, **kw: _MockCtx()
_mock_st.tabs = lambda x: x

class _MockSidebar:
    def __getattr__(self, name): return _noop
_mock_st.sidebar = _MockSidebar()
_mock_st.session_state = {}
_mock_st.set_page_config = _noop
_mock_st.file_uploader = _noop
_mock_st.button = lambda *a, **kw: False
_mock_st.text_area = lambda *a, **kw: ""
_mock_st.text_input = lambda *a, **kw: ""
_mock_st.selectbox = lambda *a, **kw: a[1][0] if len(a) > 1 else ""
_mock_st.slider = lambda *a, **kw: a[2] if len(a) > 2 else 0
_mock_st.checkbox = lambda *a, **kw: kw.get("value", False)
_mock_st.download_button = _noop
sys.modules["streamlit"] = _mock_st

# ── Now safe to import project modules ──────────────────
from processors.video_processor import VideoProcessor
from demo_manager import save_demo_data
from rag.indexer import create_multimodal_index
from rag.embeddings import setup_embedding_model

# Setup embedding model once (needed for index building)
print("🔑 Setting up embedding model...")
_provider, _gwdg_client = setup_embedding_model()
if _provider:
    print(f"  ✅ Embedding provider: {_provider}")
else:
    print("  ⚠️ No API key found — indexing will be skipped")
    print("  Set GWDG_API_KEY in .env file for full preprocessing")

# ── Configuration ───────────────────────────────────────
DEMO_VIDEOS_DIR = "demo_videos"
DEMO_DATA_DIR = "demo_data"
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

CATEGORY_INFO = {
    "lecture_slides": {
        "display": "Lessons and lectures",
        "description": "Professor with PowerPoint/slides (OCR: High, Audio: High)",
        "sample_questions": [
            "What title or heading is shown on the slides?",
            "What did the professor verbally explain about the main topic?",
            "Explain the concept shown on the slide with the professor's explanation.",
            "Which frames show key definitions or formulas?",
            "Summarize the main points covered in this lecture.",
        ],
    },
    "coding_tutorial": {
        "display": "How-to guides",
        "description": "Code editor on screen with narration (OCR: High, Audio: High)",
        "sample_questions": [
            "What code or function is visible on the screen?",
            "What did the instructor say about how the code works?",
            "Explain the programming concept shown in the editor with the instructor's explanation.",
            "What output or error is shown in the terminal or console?",
            "What programming language and tools are used in this tutorial?",
        ],
    },
    "conference_talk": {
        "display": "Talks and interviews",
        "description": "Speaker on stage with slides behind them (OCR: Medium, Audio: High)",
        "sample_questions": [
            "What text or title is displayed on the presentation slides?",
            "What main argument or claim did the speaker make?",
            "What example did the speaker give to support their point on the slides?",
            "At what point in the video does the speaker introduce the key topic?",
            "Summarize the conclusion of this talk.",
        ],
    },
    "documentary": {
        "display": "Documentary and News",
        "description": "Fast narration with animations, minimal text (OCR: Low, Audio: High)",
        "sample_questions": [
            "Is there any text or label shown on screen during the narration?",
            "What topic does the narrator explain in detail?",
            "What specific example or story does the narrator describe?",
            "Does the video mention any specific person, technology, or event?",
            "Summarize the key points and main argument of this video.",
        ],
    },
    "howto_cooking": {
        "display": "How-to guides",
        "description": "Physical actions with spoken instructions (OCR: Low, Audio: High)",
        "sample_questions": [
            "Is there any text overlay showing recipe name or measurements?",
            "What ingredients does the instructor mention verbally?",
            "What cooking steps or instructions are described in the video?",
            "Which frames show the key preparation or cooking actions?",
            "What dish is being prepared and how long does it take?",
        ],
    },
    "cooking": {
        "display": "How-to guides",
        "description": "Physical actions with spoken instructions (OCR: Low, Audio: High)",
        "sample_questions": [
            "Is there any text overlay showing recipe name or measurements?",
            "What ingredients does the instructor mention verbally?",
            "What cooking steps or instructions are described in the video?",
            "Which frames show the key preparation or cooking actions?",
            "What dish is being prepared and how long does it take?",
        ],
    },
    "news_report": {
        "display": "Documentary and News",
        "description": "News anchor with ticker text and headlines (OCR: Medium, Audio: High)",
        "sample_questions": [
            "What text is shown in the headline, ticker, or lower third?",
            "What did the reporter or anchor say about the main story?",
            "What location or event is discussed with on-screen graphics?",
            "Who is mentioned or shown in this news report?",
            "Summarize the main news story covered in this report.",
        ],
    },
    "sports": {
        "display": "Sports",
        "description": "Narrated sports countdowns and stories, a number, a name and a club on screen for each item (OCR: Medium, Audio: High)",
        "sample_questions": [
            "Which moment is ranked number one?",
            "Which players or teams are named on screen?",
            "In which year and competition did this moment happen?",
            "What makes this moment remarkable, according to the narrator?",
            "What was the score, according to the video?",
        ],
    },
    "whiteboard": {
        "display": "Lessons and lectures",
        "description": "Handwritten text on board with explanation (OCR: Medium, Audio: High)",
        "sample_questions": [
            "What text, formula, or diagram is written on the whiteboard?",
            "What did the teacher verbally explain about the topic?",
            "Explain the concept drawn on the board with the teacher's verbal explanation.",
            "What examples did the teacher give while writing on the board?",
            "Summarize the main lesson taught in this video.",
        ],
    },
}


def create_demo_folders():
    """Create the demo_videos/ folder structure."""
    os.makedirs(DEMO_VIDEOS_DIR, exist_ok=True)
    for cat_folder, info in CATEGORY_INFO.items():
        cat_path = os.path.join(DEMO_VIDEOS_DIR, cat_folder)
        os.makedirs(cat_path, exist_ok=True)
        readme = os.path.join(cat_path, "PUT_VIDEOS_HERE.txt")
        if not os.path.exists(readme):
            with open(readme, "w") as f:
                f.write(f"Category: {info['display']}\n")
                f.write(f"{info['description']}\n\n")
                f.write("Put your .mp4/.avi/.mov/.mkv/.webm video files here.\n")

    print(f"✅ Created folder structure:\n")
    for cat in sorted(CATEGORY_INFO.keys()):
        info = CATEGORY_INFO[cat]
        print(f"   📁 {DEMO_VIDEOS_DIR}/{cat}/  ← {info['display']}")
    print(f"\n👉 Put your videos in these folders, then run: python prepare_demo.py\n")


def scan_videos():
    """Scan demo_videos/ for video files."""
    found = []
    if not os.path.exists(DEMO_VIDEOS_DIR):
        return found
    for cat_folder in sorted(os.listdir(DEMO_VIDEOS_DIR)):
        cat_path = os.path.join(DEMO_VIDEOS_DIR, cat_folder)
        if not os.path.isdir(cat_path) or cat_folder.startswith(("_", ".")):
            continue
        for filename in sorted(os.listdir(cat_path)):
            ext = os.path.splitext(filename)[1].lower()
            if ext in VIDEO_EXTENSIONS:
                video_name = os.path.splitext(filename)[0]
                safe_name = _ascii_folder_name(video_name)
                found.append({
                    "video_path": os.path.join(cat_path, filename),
                    "category": cat_folder,
                    "name": safe_name,
                    "title": video_name.replace("_", " ").replace("-", " ").title(),
                    "filename": filename,
                })
    return found


def _ascii_folder_name(video_name: str) -> str:
    """Fold a video title to a folder name OpenCV can actually write to.

    cv2.imwrite and cv2.imread go through the Windows ANSI codepage, so a
    path holding an a-umlaut, an en dash, a curly apostrophe or an emoji
    cannot be written or read. imwrite returns False and writes nothing
    rather than raising, which is how five videos reached a state of
    having full frame metadata and an empty frames folder while every
    plain-ASCII video in the corpus came through untouched.

    Only the characters that break are changed. Everything already ASCII
    passes through the same two replaces the folder names were always
    built with, so the folders already on disk keep matching and are not
    re-processed as new videos. The title a participant reads is stored
    separately and keeps its real spelling, umlauts and all.
    """
    import unicodedata

    swaps = {
        "\u2013": "-", "\u2014": "-",   # en and em dash to hyphen
        "\u2018": "'", "\u2019": "'",   # curly single quotes
        "\u201c": '"', "\u201d": '"',   # curly double quotes
        "\u00df": "ss",                 # sharp s
        "\u00e6": "ae", "\u0153": "oe",
    }
    for bad, good in swaps.items():
        video_name = video_name.replace(bad, good)

    # NFKD splits an accented letter into its base letter plus a combining
    # mark; encoding to ASCII then drops the marks, and anything else that
    # is not ASCII at all, such as an emoji.
    folded = (unicodedata.normalize("NFKD", video_name)
              .encode("ascii", "ignore").decode("ascii"))

    folded = folded.replace(" ", "_").replace("-", "_").lower()

    # Windows drops dots and spaces from the end of a folder name when it
    # creates the folder, but not from a path that passes through it. A
    # title ending "Broken..." got a folder named "broken" on disk while
    # every frame was written to "broken..\frame_0000.png", a folder that
    # does not exist, so not one frame was saved and the run stopped.
    return folded.rstrip(". ").strip("_") or "video"


def is_already_processed(category, name):
    """True only when the video is both extracted AND searchable.

    Checking for demo_metadata.json alone is not enough. Frames are saved
    before the vector index is built, so a network failure during indexing
    leaves a folder that looks complete and is not: the video appears in
    the library, loads, and then answers nothing. Worse, the next run skips
    it, so the damage is permanent and silent.

    This happened on the first full corpus run, when the embedding API
    disconnected mid-index on one video out of fifteen. Requiring the index
    as well means that video is simply picked up again next time.
    """
    folder = os.path.join(DEMO_DATA_DIR, category, name)
    if not os.path.exists(os.path.join(folder, "demo_metadata.json")):
        return False
    index_dir = os.path.join(folder, "index_store")
    return os.path.isdir(index_dir) and bool(os.listdir(index_dir))


def process_video(video_info):
    """Process one video."""
    vp = video_info["video_path"]
    cat = video_info["category"]
    name = video_info["name"]
    title = video_info["title"]
    cat_info = CATEGORY_INFO.get(cat, CATEGORY_INFO.get(cat.lower(), {}))

    print(f"\n{'='*60}")
    print(f"  Video:    {video_info['filename']}")
    print(f"  Category: {cat_info.get('display', cat)}")
    print(f"  Title:    {title}")
    size_mb = os.path.getsize(vp) / (1024*1024)
    print(f"  Size:     {size_mb:.1f} MB")
    print(f"{'='*60}")

    proc = VideoProcessor()
    temp = os.path.join(DEMO_DATA_DIR, "_temp", name)
    os.makedirs(temp, exist_ok=True)
    proc.set_output_folder(temp)

    class FW:
        def __init__(self, p):
            self.name = os.path.basename(p)
            with open(p, "rb") as f: self._d = f.read()
            self.size = len(self._d)
        def getbuffer(self): return self._d

    print(f"\n  🔄 Processing...")
    t0 = time.time()
    ok = proc.process_uploaded_video(FW(vp), _MockProgress())
    elapsed = time.time() - t0

    if not ok:
        print(f"  ❌ Failed!")
        return False

    ft = sum(1 for m in proc.frame_metadata if m.get("has_text"))
    tl = len(proc.video_metadata.get("transcription", ""))
    print(f"\n  ✅ Done in {elapsed:.0f}s | Frames: {proc.extracted_frames_count} | With text: {ft} | Transcription: {tl} chars")

    print(f"  💾 Saving...")
    try:
        demo_path = save_demo_data(
            category_folder=cat, video_name=name,
            frame_metadata=proc.frame_metadata,
            video_metadata=proc.video_metadata,
            source_frames_dir=temp,
            source_video_path=vp,
            video_title=title,
            description=cat_info.get("description", ""),
            sample_questions=cat_info.get("sample_questions", []),
        )
    except RuntimeError as exc:
        # Half a video is worse than none of it. A folder holding metadata
        # for frames that were never copied reads as a finished video
        # everywhere that counts them, and only fails when a participant
        # is looking at it, so the partial folder goes too.
        print(f"  ❌ {exc}")
        partial = os.path.join(DEMO_DATA_DIR, cat, name)
        if os.path.isdir(partial):
            shutil.rmtree(partial, ignore_errors=True)
            print(f"  🧹 Removed the partial folder at {partial}")
        return False
    print(f"  ✅ Saved to demo_data/{cat}/{name}/")

    # Build and persist vector index
    if _provider:
        print(f"  🔗 Building vector index (embeddings)...")
        t1 = time.time()
        transcription = proc.video_metadata.get("transcription", "")
        segments = proc.video_metadata.get("transcription_segments", [])
        print(f"     Transcription segments: {len(segments)}")
        idx, ret = create_multimodal_index(
            proc.frame_metadata, transcription,
            vector_store_type="chroma",
            persist_dir=demo_path,
            transcription_segments=segments,
        )
        idx_time = time.time() - t1
        if idx:
            print(f"  ✅ Index built and saved in {idx_time:.0f}s")
        else:
            print(f"  ⚠️ Index build failed — will build at load time")
    else:
        print(f"  ⏭️ Skipping index (no API key) — will build at load time")

    tp = os.path.join(DEMO_DATA_DIR, "_temp")
    if os.path.exists(tp): shutil.rmtree(tp, ignore_errors=True)
    return True


LOCK_PATH = os.path.join(DEMO_DATA_DIR, "_temp", "prepare_demo.lock")


def acquire_lock():
    """Refuse to start when another preparation run is already going.

    Two runs at once corrupt each other silently. Both write frames into
    demo_data/_temp/<video>/, and the second one clears that folder as it
    starts, deleting the frames the first has already extracted. It was
    caught with a folder whose newest file was frame_0050.png but which held
    only 15 files, the other 36 having been removed underneath a run that
    carried on regardless and would have saved a video with most of its
    frames missing.

    A plain file is enough here. There is one machine, one corpus, and the
    failure being prevented is starting the script twice by hand.
    """
    os.makedirs(os.path.dirname(LOCK_PATH), exist_ok=True)
    if os.path.exists(LOCK_PATH):
        try:
            with open(LOCK_PATH, encoding="utf-8") as fh:
                held = fh.read().strip()
        except OSError:
            held = "unknown"
        print("\n⚠️  Another preparation run appears to be in progress")
        print(f"   ({held})")
        print("\n   Running two at once deletes one another's frames, so this")
        print("   one is stopping. If you are sure nothing else is running,")
        print(f"   delete this file and try again:\n\n     {LOCK_PATH}\n")
        return False
    with open(LOCK_PATH, "w", encoding="utf-8") as fh:
        fh.write(f"pid {os.getpid()}, started {time.strftime('%Y-%m-%d %H:%M:%S')}")
    return True


def release_lock():
    try:
        os.remove(LOCK_PATH)
    except OSError:
        pass


def main():
    print()
    print("╔══════════════════════════════════════════════════════════╗")
    print("║   Multimodal RAG Video Analyzer — Demo Preparation      ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()

    if not os.path.exists(DEMO_VIDEOS_DIR):
        print("📁 demo_videos/ not found. Creating folders...\n")
        create_demo_folders()
        return

    videos = scan_videos()
    if not videos:
        print(f"⚠️  No videos found in {DEMO_VIDEOS_DIR}/\n")
        for c in sorted(CATEGORY_INFO.keys()):
            p = os.path.join(DEMO_VIDEOS_DIR, c)
            e = "✅" if os.path.exists(p) else "❌"
            print(f"   {e} {p}/")
        print(f"\n   Put .mp4 files in these folders, then run again.\n")
        return

    print(f"📋 Found {len(videos)} video(s):\n")
    to_do, done = [], []
    for v in videos:
        cd = CATEGORY_INFO.get(v["category"], {}).get("display", v["category"])
        if is_already_processed(v["category"], v["name"]):
            done.append(v)
            print(f"   ⏭️  [{cd}] {v['filename']} — already done")
        else:
            to_do.append(v)
            print(f"   🔄 [{cd}] {v['filename']} — will process")

    if not to_do:
        print(f"\n✅ All {len(done)} videos already processed!")
        print(f"\n🎯 Run: streamlit run app.py")
        print(f"   To re-process: delete the folder in demo_data/ and run again.\n")
        return

    print(f"\n📊 {len(to_do)} to process, {len(done)} already done\n")

    results = []
    for i, v in enumerate(to_do):
        print(f"\n[{i+1}/{len(to_do)}]")
        results.append({"fn": v["filename"], "ok": process_video(v)})

    # Re-processing a video rewrites its demo_metadata.json, which is where
    # the curated per-video questions live. Without this they are silently
    # replaced by the generic per-category defaults, and the loss only shows
    # up later as the wrong questions appearing in the interface. Restoring
    # them here costs nothing and cannot be forgotten.
    if any(r["ok"] for r in results):
        try:
            import set_suggestions
            print("\n📝 Restoring curated per-video questions...")
            set_suggestions.main()
        except Exception as e:
            print(f"   ⚠️ Could not restore questions: {e}")
            print("   Run 'python set_suggestions.py' by hand before the study.")

    print(f"\n{'='*60}")
    print("📊 SUMMARY")
    print(f"{'='*60}")
    for r in results:
        print(f"   {'✅' if r['ok'] else '❌'} {r['fn']}")
    ok = sum(1 for r in results if r["ok"])
    print(f"\n   {ok}/{len(results)} succeeded")
    print(f"\n🎯 Run: streamlit run app.py  →  Click 'Demo Mode' tab\n")


if __name__ == "__main__":
    if acquire_lock():
        try:
            main()
        finally:
            # Released even on Ctrl+C, so stopping a run by hand does not
            # leave a lock behind that blocks the next one.
            release_lock()
