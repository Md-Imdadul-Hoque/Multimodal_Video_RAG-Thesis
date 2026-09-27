"""
demo_manager.py - Save and load pre-processed video data for demo mode.

Sample questions are defined HERE so they are always available,
regardless of what was saved in demo_metadata.json.
"""

import json
import os
import shutil
from typing import Tuple

# ── Category display names ───────────────────────────────
# What a participant sees, and the only place a category is renamed.
#
# The folder names on disk are deliberately left alone. Each indexed video
# records absolute paths to its own frames in frame_metadata.json, in the
# llama-index store and in about a hundred rows of its Chroma database, so
# renaming a folder invalidates all of them and the evidence frames stop
# loading. Re-extracting to repair that costs hours and the paid OCR and
# embedding calls again. Renaming here costs nothing and is what a
# participant actually reads.
#
# Two folders may share one display name, which is how a category grows
# without disturbing what is already indexed: the two recipes stay in
# "Cooking Video" and every new practical video goes into "how_to", and
# the two appear as one category.
#
# The emoji are gone. Icons come from CATEGORY_COLOURS in app.py now, so
# an emoji here was a second, inconsistent icon riding along in the name.
FOLDER_TO_CATEGORY = {
    # Lessons and lectures. The whiteboard videos were moved into the
    # lecture_slides folder when the two categories merged, and each one's
    # demo_metadata.json records origin_category so printed slides and
    # handwriting can still be reported apart. "whiteboard" stays mapped
    # so a folder by that name would land here rather than alone.
    "lecture_slides": "Lessons and lectures",
    "whiteboard": "Lessons and lectures",
    # Sports
    "sports": "Sports",
    "sport": "Sports",
    # News was merged into Documentary. Both spellings stay mapped so an
    # older folder, or a new one named for either genre, lands in the
    # merged category rather than appearing as a category of its own.
    "news_report": "Documentary and News",
    "news": "Documentary and News",
    # Product review
    "product_review": "Product review",
    "product review": "Product review",
    # Talks, interviews and podcasts
    "conference_talk": "Talks and interviews",
    "talks": "Talks and interviews",
    # How-to guides, which a recipe is one case of
    "cooking video": "How-to guides",
    "howto_cooking": "How-to guides",
    "cooking": "How-to guides",
    "how_to": "How-to guides",
    "coding_tutorial": "How-to guides",
    # Documentary and News
    "documentary video": "Documentary and News",
    "documentary": "Documentary and News",
    # Vlog and influencer
    "vlog": "Vlog and influencer",
    "vlog and influencer": "Vlog and influencer",
}

# ── Sample questions per category (always available) ─────
CATEGORY_QUESTIONS = {
    "product_review": [
        "Which model is being reviewed?",
        "What does the reviewer say it costs?",
        "Which specifications are shown on screen?",
        "What does the reviewer say is the biggest drawback?",
        "What is the final verdict?",
    ],
    "vlog": [
        "Where is the presenter in this video?",
        "What does the presenter say they are doing?",
        "What is shown on screen at the start?",
        "Which places or things are named?",
        "What does the presenter recommend?",
    ],
    "sports": [
        "Which moment is ranked number one?",
        "Which players or teams are named on screen?",
        "In which year and competition did this moment happen?",
        "What makes this moment remarkable, according to the narrator?",
        "What was the score, according to the video?",
    ],
    "how_to": [
        "What is being made or fixed in this video?",
        "Which materials or tools are listed?",
        "What is the first step the presenter takes?",
        "What does the presenter warn against?",
        "How long does the process take?",
    ],
    "talks": [
        "What is the speaker's main argument?",
        "Which examples does the speaker give?",
        "What is written on the slide behind the speaker?",
        "What does the speaker recommend the audience do?",
        "How does the speaker open the talk?",
    ],
    "lecture_slides": [
        "What title or heading is shown on the slides?",
        "What did the professor verbally explain about the main topic?",
        "Explain the concept shown on the slide with the professor's explanation.",
        "Which frames show key definitions or formulas?",
        "Summarize the main points covered in this lecture.",
    ],
    "coding_tutorial": [
        "What code or function is visible on the screen?",
        "What did the instructor say about how the code works?",
        "Explain the programming concept shown in the editor with the instructor's explanation.",
        "What output or error is shown in the terminal or console?",
        "What programming language and tools are used in this tutorial?",
    ],
    "conference_talk": [
        "What text or title is displayed on the presentation slides?",
        "What main argument or claim did the speaker make?",
        "What example did the speaker give to support their point on the slides?",
        "At what point in the video does the speaker introduce the key topic?",
        "Summarize the conclusion of this talk.",
    ],
    "documentary": [
        "Is there any text or label shown on screen during the narration?",
        "What topic does the narrator explain in detail?",
        "What specific example or story does the narrator describe?",
        "Does the video mention any specific person, technology, or event?",
        "Summarize the key points and main argument of this video.",
    ],
    "howto_cooking": [
        "Is there any text overlay showing recipe name or measurements?",
        "What ingredients does the instructor mention verbally?",
        "What cooking steps or instructions are described in the video?",
        "Which frames show the key preparation or cooking actions?",
        "What dish is being prepared and how long does it take?",
    ],
    "cooking": [
        "Is there any text overlay showing recipe name or measurements?",
        "What ingredients does the instructor mention verbally?",
        "What cooking steps or instructions are described in the video?",
        "Which frames show the key preparation or cooking actions?",
        "What dish is being prepared and how long does it take?",
    ],
    "science_medical": [
        "What scientific concept is explained?",
        "What diagrams or charts are shown?",
        "What key terms are mentioned?",
        "What process or mechanism is described?",
        "Summarize the main finding or explanation.",
    ],
    "news_report": [
        "What text is shown in the headline, ticker, or lower third?",
        "What did the reporter or anchor say about the main story?",
        "What location or event is discussed with on-screen graphics?",
        "Who is mentioned or shown in this news report?",
        "Summarize the main news story covered in this report.",
    ],
    "whiteboard": [
        "What text, formula, or diagram is written on the whiteboard?",
        "What did the teacher verbally explain about the topic?",
        "Explain the concept drawn on the board with the teacher's verbal explanation.",
        "What examples did the teacher give while writing on the board?",
        "Summarize the main lesson taught in this video.",
    ],
}

DEMO_DATA_DIR = "demo_data"

# Durations are read from the video files themselves. demo_metadata.json
# carries a "duration" field but every video was saved with "unknown" in
# it, so the stored value cannot be trusted. Reading the header costs a
# few milliseconds and the result is cached for the process, because the
# catalogue is rescanned on every Streamlit rerun.
_DURATION_CACHE = {}


def video_duration_sec(video_path: str) -> float:
    """Length of a video in seconds, or 0.0 when it cannot be read."""
    if not video_path:
        return 0.0
    if video_path in _DURATION_CACHE:
        return _DURATION_CACHE[video_path]
    seconds = 0.0
    try:
        import cv2
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 0
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        cap.release()
        if fps > 0 and frames > 0:
            seconds = frames / fps
    except Exception:
        seconds = 0.0
    _DURATION_CACHE[video_path] = seconds
    return seconds


def format_duration(seconds: float) -> str:
    """Seconds as m:ss, or h:mm:ss past an hour. Empty when unknown."""
    if not seconds or seconds <= 0:
        return ""
    total = int(round(seconds))
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def _get_questions_for_folder(folder_name: str) -> list:
    """Get sample questions for a category folder (case-insensitive)."""
    return (
        CATEGORY_QUESTIONS.get(folder_name)
        or CATEGORY_QUESTIONS.get(folder_name.lower())
        or []
    )


def _get_display_name(folder_name: str) -> str:
    """Get display name for a category folder (case-insensitive)."""
    return (
        FOLDER_TO_CATEGORY.get(folder_name)
        or FOLDER_TO_CATEGORY.get(folder_name.lower())
        or folder_name
    )


def get_demo_base_dir() -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), DEMO_DATA_DIR)


def _find_video_file(demo_path: str) -> str:
    """Find the video file inside a demo folder."""
    for fname in os.listdir(demo_path):
        if any(fname.lower().endswith(e) for e in [".mp4",".avi",".mov",".mkv",".webm"]):
            if not fname.startswith("."):
                return os.path.join(demo_path, fname)
    return ""


def scan_demo_videos() -> dict:
    """Scan demo_data/ and return available videos organized by category."""
    base = get_demo_base_dir()
    catalog = {}

    if not os.path.exists(base):
        return catalog

    for cat_folder in sorted(os.listdir(base)):
        cat_path = os.path.join(base, cat_folder)
        if not os.path.isdir(cat_path) or cat_folder.startswith(("_", ".")):
            continue

        display_name = _get_display_name(cat_folder)

        for video_folder in sorted(os.listdir(cat_path)):
            video_path = os.path.join(cat_path, video_folder)
            metadata_file = os.path.join(video_path, "demo_metadata.json")

            if os.path.isdir(video_path) and os.path.exists(metadata_file):
                with open(metadata_file, "r", encoding="utf-8") as f:
                    meta = json.load(f)

                if display_name not in catalog:
                    catalog[display_name] = []

                index_path = os.path.join(video_path, "index_store")
                has_index = os.path.exists(index_path) and len(os.listdir(index_path)) > 0
                video_file = _find_video_file(video_path)

                # Per-video questions from demo_metadata.json take precedence.
                # They are written by set_suggestions.py from the evaluation
                # question bank, so they name what the video actually contains,
                # and the last one is deliberately outside its content so the
                # abstention behaviour is reachable in one click. The built-in
                # per-category set below is only a fallback for a video whose
                # metadata has none.
                questions = (
                    meta.get("sample_questions")
                    or _get_questions_for_folder(cat_folder)
                )

                catalog[display_name].append({
                    "name": meta.get("video_title", video_folder),
                    "path": video_path,
                    "category": display_name,
                    "category_folder": cat_folder,
                    "frame_count": meta.get("frame_count", 0),
                    "frames_with_text": meta.get("frames_with_text", 0),
                    "duration": meta.get("duration", "unknown"),
                    "source": meta.get("source", ""),
                    "description": meta.get("description", ""),
                    "sample_questions": questions,
                    "has_index": has_index,
                    "video_file": video_file,
                    "duration_sec": video_duration_sec(video_file),
                })

    return catalog


def save_demo_data(
    category_folder, video_name, frame_metadata, video_metadata,
    source_frames_dir, source_video_path="", video_title="",
    source_url="", description="", sample_questions=None,
) -> str:
    """Save processed video data for demo use."""
    base = get_demo_base_dir()
    demo_dir = os.path.join(base, category_folder, video_name)
    frames_dir = os.path.join(demo_dir, "frames")
    os.makedirs(frames_dir, exist_ok=True)

    # A frame whose source has gone is not a frame to skip. Skipping it
    # silently is what produced videos that looked complete, with a full
    # frame_metadata.json and an empty frames/ folder, whose evidence
    # images then failed to load in front of a participant with nothing
    # anywhere reporting why. The extraction temp folder is deleted after
    # every video, so anything that disturbs it mid-run loses the frames,
    # and the only honest response is to refuse to write the video at all.
    missing = []
    for meta in frame_metadata:
        src = meta["file_path"]
        if os.path.exists(src):
            filename = os.path.basename(src)
            dst = os.path.join(frames_dir, filename)
            shutil.copy2(src, dst)
            meta["file_path"] = dst
        else:
            missing.append(src)
    if missing:
        raise RuntimeError(
            f"{len(missing)} of {len(frame_metadata)} extracted frames were "
            f"gone before they could be saved, the first being {missing[0]!r}. "
            f"Nothing was written for this video. The usual cause is a second "
            f"preparation run clearing demo_data/_temp/ underneath this one."
        )

    if source_video_path and os.path.exists(source_video_path):
        ext = os.path.splitext(source_video_path)[1]
        video_dst = os.path.join(demo_dir, f"video{ext}")
        if not os.path.exists(video_dst):
            shutil.copy2(source_video_path, video_dst)

    with open(os.path.join(demo_dir, "frame_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(frame_metadata, f, indent=2, ensure_ascii=False)

    transcription = video_metadata.get("transcription", "")
    with open(os.path.join(demo_dir, "transcription.txt"), "w", encoding="utf-8") as f:
        f.write(transcription)

    # Save transcription segments (with timestamps) if available
    segments = video_metadata.get("transcription_segments", [])
    if segments:
        with open(os.path.join(demo_dir, "transcription_segments.json"), "w", encoding="utf-8") as f:
            json.dump(segments, f, indent=2, ensure_ascii=False)

    demo_meta = {
        "video_title": video_title or video_name,
        "category": category_folder,
        "frame_count": len(frame_metadata),
        "frames_with_text": sum(1 for m in frame_metadata if m.get("has_text")),
        "source": source_url,
        "description": description,
        "sample_questions": sample_questions or _get_questions_for_folder(category_folder),
        "duration": video_metadata.get("duration", "unknown"),
        "filename": video_metadata.get("filename", ""),
    }
    with open(os.path.join(demo_dir, "demo_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(demo_meta, f, indent=2, ensure_ascii=False)

    text_data_src = os.path.join(source_frames_dir, "text_data")
    text_data_dst = os.path.join(demo_dir, "text_data")
    if os.path.exists(text_data_src):
        if os.path.exists(text_data_dst):
            shutil.rmtree(text_data_dst)
        shutil.copytree(text_data_src, text_data_dst)

    return demo_dir


def load_demo_data(demo_path: str) -> Tuple[list, dict, str]:
    """Load pre-processed demo video data."""
    with open(os.path.join(demo_path, "frame_metadata.json"), "r", encoding="utf-8") as f:
        frame_metadata = json.load(f)

    transcription = ""
    trans_file = os.path.join(demo_path, "transcription.txt")
    if os.path.exists(trans_file):
        with open(trans_file, "r", encoding="utf-8") as f:
            transcription = f.read()

    with open(os.path.join(demo_path, "demo_metadata.json"), "r", encoding="utf-8") as f:
        demo_meta = json.load(f)

    video_metadata = {
        "filename": demo_meta.get("filename", "demo_video"),
        "frame_count": demo_meta.get("frame_count", len(frame_metadata)),
        "output_folder": demo_path,
        "transcription": transcription,
        "frames_with_text": demo_meta.get("frames_with_text", 0),
    }

    # Load transcription segments if available
    seg_file = os.path.join(demo_path, "transcription_segments.json")
    if os.path.exists(seg_file):
        with open(seg_file, "r", encoding="utf-8") as f:
            video_metadata["transcription_segments"] = json.load(f)

    return frame_metadata, video_metadata, transcription
