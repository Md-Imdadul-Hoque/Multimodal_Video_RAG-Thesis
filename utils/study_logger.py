"""utils/study_logger.py - Append-only event log for the user study.

Every answer, rating, and moment playback is written as one JSON object on
its own line (JSON Lines). Three event types share the log and are joined
on ``query_id`` during analysis:

    answer        one per generated answer, with the question, the video,
                  how many frames were shown, whether the system abstained,
                  the latency, and the retrieval settings in force
    rating        one per rating the participant gives on an answer
    play_moment   one per click on "Play this moment", which measures
                  whether the playback feature is actually used

Why JSON Lines rather than CSV. Appending never rewrites earlier rows, so a
crash cannot corrupt the file; nested values such as the list of displayed
frames need no escaping; and new fields can be added later without breaking
rows already written. ``pandas.read_json(path, lines=True)`` loads it
directly. ``analyze_study.py`` turns it into per-participant tables and a
spreadsheet.

The log holds participant identifiers, so ``study_logs/`` is git-ignored and
must stay on university infrastructure.
"""

import json
import os
import uuid
from datetime import datetime, timezone
from typing import Optional

LOG_DIR = "study_logs"
LOG_FILE = "study_events.jsonl"


def _log_path() -> str:
    os.makedirs(LOG_DIR, exist_ok=True)
    return os.path.join(LOG_DIR, LOG_FILE)


def new_session_id() -> str:
    """Short random id identifying one run of the app."""
    return uuid.uuid4().hex[:8]


def make_query_id(session_id: str, query_number: int) -> str:
    """Stable id for one answer, used to join ratings back to it."""
    return f"{session_id}-q{query_number:03d}"


def _write(event: dict) -> bool:
    """Append one event. Returns False if writing failed.

    Logging must never interrupt a study session, so any failure is
    swallowed here and surfaced by the caller as a warning at most.
    """
    event["ts"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    try:
        with open(_log_path(), "a", encoding="utf-8") as fh:
            fh.write(json.dumps(event, ensure_ascii=False) + "\n")
        return True
    except OSError:
        return False


def log_answer(
    *,
    session_id: str,
    query_id: str,
    participant: str,
    condition: str,
    question: str,
    video_name: str,
    category: str,
    n_frames: int,
    abstained: bool,
    latency_s: float,
    frames: list,
    provider: str,
    model: str,
    settings: dict,
) -> bool:
    """Record a generated answer.

    ``abstained`` is True when retrieval withheld every frame, which is the
    correct behaviour for a question the video does not cover. It is stored
    explicitly rather than inferred from ``n_frames == 0`` so that the
    analysis can distinguish a deliberate refusal from a retrieval failure.
    """
    return _write({
        "event": "answer",
        "session": session_id,
        "query_id": query_id,
        "participant": participant,
        "condition": condition,
        "question": question,
        "video": video_name,
        "category": category,
        "n_frames": n_frames,
        "abstained": abstained,
        "latency_s": round(float(latency_s), 2),
        "frames": frames,
        "provider": provider,
        "model": model,
        "settings": settings,
    })


def log_rating(
    *,
    session_id: str,
    query_id: str,
    participant: str,
    rating: int,
    scale_max: int,
) -> bool:
    """Record the rating a participant gave one answer."""
    return _write({
        "event": "rating",
        "session": session_id,
        "query_id": query_id,
        "participant": participant,
        "rating": int(rating),
        "scale_max": int(scale_max),
    })


def log_play_moment(
    *,
    session_id: str,
    query_id: str,
    participant: str,
    frame_number: Optional[int],
    start_s: float,
    source: str,
) -> bool:
    """Record a click that played the video from a retrieved moment.

    ``source`` distinguishes the button under a frame from the one inside
    the "Source of answer" panel, so the two can be compared.
    """
    return _write({
        "event": "play_moment",
        "session": session_id,
        "query_id": query_id,
        "participant": participant,
        "frame_number": frame_number,
        "start_s": round(float(start_s), 2),
        "source": source,
    })


def event_count() -> int:
    """Number of events logged so far, for the sidebar counter."""
    path = os.path.join(LOG_DIR, LOG_FILE)
    if not os.path.exists(path):
        return 0
    try:
        with open(path, encoding="utf-8") as fh:
            return sum(1 for line in fh if line.strip())
    except OSError:
        return 0
