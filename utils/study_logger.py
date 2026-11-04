"""utils/study_logger.py - One façade over the study's two stores.

The app calls only this module. Behind it, every event is written twice:

    study_logs/study.db            SQLite, the store the analysis reads
    study_logs/study_events.jsonl  append-only mirror

The mirror is kept rather than dropped because the two failure modes are
different. SQLite can be corrupted by a bad shutdown or made unreadable by a
schema change made halfway through a study; a JSON Lines file appends whole
records and can be replayed into a fresh database afterwards. It costs one
extra line write per event, which is nothing against losing a session that a
participant already sat through.

If the two ever disagree, the JSONL is the record of what happened and the
database is a view of it. ``migrate_jsonl`` rebuilds the database from it.

Both files hold participant identifiers, so ``study_logs/`` is git-ignored
and must stay on university infrastructure.
"""

import json
import os
import uuid
from datetime import datetime, timezone
from typing import Optional

from utils import study_db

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


# Sessions logged under this code are the facilitator testing the system,
# not a participant using it, and they are never analysed. Recording them
# meant every check before a session left rows to be found and deleted
# afterwards, and a delete that is remembered every time except once is how
# a developer run ends up in the results.
#
# The cost of this is real and worth stating. Testing under `dev` no longer
# exercises the writing path at all, so a fault in logging cannot be caught
# by using the app as `dev`. Before a study day, verify recording with a
# throwaway participant code instead, and delete that:
#
#     python study_data.py --delete PILOT
DEV_CODE = "dev"


def is_dev(participant: str) -> bool:
    """True when this session is the facilitator's own, and not recorded."""
    return (participant or "").strip().lower() == DEV_CODE


def _write(event: dict) -> bool:
    """Append one event to the mirror. Returns False if writing failed.

    Logging must never interrupt a study session, so any failure is
    swallowed here and surfaced by the caller as a warning at most.
    """
    event.setdefault("ts", datetime.now(timezone.utc).isoformat(timespec="seconds"))
    try:
        with open(_log_path(), "a", encoding="utf-8") as fh:
            fh.write(json.dumps(event, ensure_ascii=False) + "\n")
        return True
    except OSError:
        return False


# ── Session start ────────────────────────────────────────────────

def log_participant(
    *,
    session_id: str,
    participant: str,
    condition: str,
    age: Optional[int],
    gender: str,
    consent: bool,
    # No longer asked at sign in. Kept as optional arguments so sessions
    # recorded before they were dropped still replay from their log files.
    education: str = "",
    field: str = "",
) -> bool:
    """Record who is doing this session, written once at login."""
    if is_dev(participant):
        return True
    ok_db = study_db.upsert_participant(
        participant_id=participant,
        session_id=session_id,
        condition=condition,
        age=age,
        gender=gender,
        education=education,
        field=field,
        consent=consent,
    )
    ok_file = _write({
        "event": "participant",
        "session": session_id,
        "participant": participant,
        "condition": condition,
        "age": age,
        "gender": gender,
        "education": education,
        "field": field,
        "consent": bool(consent),
    })
    return ok_db and ok_file


def log_background(
    *,
    session_id: str,
    participant: str,
    answers: list,
) -> bool:
    """Record the background questionnaire.

    ``answers`` is a list of (key, question_text, answer).
    """
    if is_dev(participant):
        return True
    ok_db = study_db.save_background(
        participant_id=participant,
        session_id=session_id,
        answers=answers,
    )
    ok_file = _write({
        "event": "background",
        "session": session_id,
        "participant": participant,
        "answers": [{"key": k, "question": q, "answer": a} for k, q, a in answers],
    })
    return ok_db and ok_file


def log_post_study(
    *,
    session_id: str,
    participant: str,
    answers: list,
) -> bool:
    """Record the closing questionnaire, asked once the session is over.

    ``answers`` is a list of (key, question_text, answer), the same shape
    as the background questionnaire, and it lands in its own table so the
    two are never confused in analysis.
    """
    if is_dev(participant):
        return True
    ok_db = study_db.save_post_study(
        participant_id=participant,
        session_id=session_id,
        answers=answers,
    )
    ok_file = _write({
        "event": "post_study",
        "session": session_id,
        "participant": participant,
        "answers": [{"key": k, "question": q, "answer": a} for k, q, a in answers],
    })
    return ok_db and ok_file


def log_category_feedback(
    *,
    session_id: str,
    participant: str,
    category: str,
    position: int,
    n_answers: int,
    n_videos: int,
    answers: list,
) -> bool:
    """Record the questionnaire asked when a participant leaves a category.

    ``answers`` is a list of (key, question_text, answer). ``position`` is
    1 for the first category the participant gave feedback on, and so on;
    ``n_answers`` and ``n_videos`` say how much of the category they saw,
    so a brief visit can be told from a full block afterwards.
    """
    if is_dev(participant):
        return True
    ok_db = study_db.save_category_feedback(
        participant_id=participant,
        session_id=session_id,
        category=category,
        position=position,
        n_answers=n_answers,
        n_videos=n_videos,
        answers=answers,
    )
    ok_file = _write({
        "event": "category_feedback",
        "session": session_id,
        "participant": participant,
        "category": category,
        "position": position,
        "n_answers": n_answers,
        "n_videos": n_videos,
        "answers": [{"key": k, "question": q, "answer": a} for k, q, a in answers],
    })
    return ok_db and ok_file


# ── During the session ───────────────────────────────────────────

def log_answer(
    *,
    session_id: str,
    query_id: str,
    participant: str,
    condition: str,
    question: str,
    answer: str,
    video_name: str,
    category: str,
    n_frames: int,
    abstained: bool,
    latency_s: float,
    frames: list,
    provider: str,
    model: str,
    settings: dict,
    error: str = "",
) -> bool:
    """Record a generated answer.

    The answer text is stored alongside the question. Without it the ratings
    cannot be interpreted later, and nothing in the thesis can quote what
    the system actually said.

    ``abstained`` is True when retrieval withheld every frame, which is the
    correct behaviour for a question the video does not cover. It is stored
    explicitly rather than inferred from ``n_frames == 0`` so that the
    analysis can distinguish a deliberate refusal from a retrieval failure.

    ``error`` is set only when the question failed and no answer was
    produced. Such a question used to be dropped entirely, so a question the
    participant asked and waited for left nothing behind and the gap could
    not be seen in the data afterwards.
    """
    if is_dev(participant):
        return True
    ok_db = study_db.record_answer(
        query_id=query_id,
        session_id=session_id,
        participant_id=participant,
        condition=condition,
        question=question,
        answer=answer,
        video=video_name,
        category=category,
        n_frames=n_frames,
        abstained=abstained,
        latency_s=latency_s,
        frames=frames,
        provider=provider,
        model=model,
        settings=settings,
        error=error,
    )
    ok_file = _write({
        "event": "answer",
        "session": session_id,
        "query_id": query_id,
        "participant": participant,
        "condition": condition,
        "question": question,
        "answer": answer,
        "video": video_name,
        "category": category,
        "n_frames": n_frames,
        "abstained": abstained,
        "latency_s": round(float(latency_s), 2),
        "frames": frames,
        "provider": provider,
        "model": model,
        "settings": settings,
        "error": error,
    })
    return ok_db and ok_file


def log_ratings(
    *,
    session_id: str,
    query_id: str,
    participant: str,
    correctness: Optional[int],
    trust: Optional[int],
    helpfulness: Optional[int],
    scale_max: int,
    frames_right: Optional[str] = None,
    duplicates: Optional[str] = None,
) -> bool:
    """Record the ratings a participant gave one answer.

    Separate constructs rather than one overall score. An answer can be
    correct and still unhelpful, and a participant can find an answer
    helpful while not trusting it. Collapsing them into a single star
    loses exactly the distinction the study is asking about.

    ``frames_right`` judges the evidence rather than the answer, and is
    None when the system abstained, because there were no frames to judge
    and the question was never put. ``duplicates`` is None when fewer than
    two frames were shown, for the same reason.
    """
    if is_dev(participant):
        return True
    ok_db = study_db.record_ratings(
        query_id=query_id,
        correctness=correctness,
        trust=trust,
        helpfulness=helpfulness,
        scale_max=scale_max,
        frames_right=frames_right,
        duplicates=duplicates,
    )
    ok_file = _write({
        "event": "rating",
        "session": session_id,
        "query_id": query_id,
        "participant": participant,
        "correctness": correctness,
        "trust": trust,
        "helpfulness": helpfulness,
        "scale_max": int(scale_max),
        "frames_right": frames_right,
        "duplicates": duplicates,
    })
    return ok_db and ok_file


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
    if is_dev(participant):
        return True
    ok_db = study_db.record_playback(
        query_id=query_id,
        session_id=session_id,
        participant_id=participant,
        frame_number=frame_number,
        start_s=start_s,
        source=source,
    )
    ok_file = _write({
        "event": "play_moment",
        "session": session_id,
        "query_id": query_id,
        "participant": participant,
        "frame_number": frame_number,
        "start_s": round(float(start_s), 2),
        "source": source,
    })
    return ok_db and ok_file


def log_session_end(*, session_id: str, participant: str) -> bool:
    """Stamp the end of a session, so partial ones are identifiable."""
    if is_dev(participant):
        return True
    ok_db = study_db.mark_finished(participant)
    ok_file = _write({
        "event": "session_end",
        "session": session_id,
        "participant": participant,
    })
    return ok_db and ok_file


# ── Status and recovery ──────────────────────────────────────────

def time_spent(participant: str) -> int:
    """Seconds a participant has spent in the session, breaks left out.

    Each sitting is one session id, from its sign in to its last recorded
    step. A session that broke off and was resumed has two or more, and
    the time between them is not counted, so the clock of a resumed
    session goes on from the time actually spent. Read from the mirror,
    because only it has the moment of every sign in.
    """
    spans = {}
    try:
        with open(os.path.join(LOG_DIR, LOG_FILE), encoding="utf-8") as fh:
            for line in fh:
                try:
                    event = json.loads(line)
                    if event.get("participant") != participant:
                        continue
                    # A correction is written after the session, under its
                    # session id, and is not part of any sitting. Counting
                    # it stretched one participant's single sitting to
                    # nine days.
                    if "correction" in event:
                        continue
                    t = datetime.fromisoformat(event["ts"])
                except (ValueError, KeyError, TypeError):
                    continue
                first, last = spans.get(event.get("session"), (t, t))
                spans[event.get("session")] = (min(first, t), max(last, t))
    except OSError:
        return 0
    return int(sum((last - first).total_seconds()
                   for first, last in spans.values()))


def event_count() -> int:
    """Number of events in the mirror, for the sidebar counter."""
    path = os.path.join(LOG_DIR, LOG_FILE)
    if not os.path.exists(path):
        return 0
    try:
        with open(path, encoding="utf-8") as fh:
            return sum(1 for line in fh if line.strip())
    except OSError:
        return 0


def db_counts() -> dict:
    """Row counts from the database, for the sidebar counter."""
    return study_db.counts()


def migrate_jsonl(path: Optional[str] = None) -> dict:
    """Replay the JSON Lines mirror into the database.

    Used two ways. Once, to bring events logged before the database existed
    into it. And afterwards, to rebuild the database from the mirror if it
    is ever lost or corrupted. Every write is an upsert keyed on the
    participant or the query id, so replaying the same file twice produces
    the same rows rather than duplicates.

    Ratings are replayed after answers because a rating is an UPDATE and
    would be dropped if its answer row did not exist yet. Events written in
    the old single-rating format are read into ``helpfulness``, which is
    what that star measured.
    """
    path = path or os.path.join(LOG_DIR, LOG_FILE)
    stats = {"read": 0, "participants": 0, "background": 0,
             "answers": 0, "ratings": 0, "playbacks": 0, "post_study": 0,
             "category_feedback": 0, "skipped": 0}
    if not os.path.exists(path):
        return stats

    events = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            stats["read"] += 1
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                stats["skipped"] += 1

    # Answers before ratings and playbacks, which both reference them.
    order = {"participant": 0, "background": 1, "answer": 2,
             "rating": 3, "play_moment": 4, "category_feedback": 5,
             "post_study": 6, "session_end": 7}
    events.sort(key=lambda e: order.get(e.get("event"), 9))

    for e in events:
        kind = e.get("event")
        who = e.get("participant", "anonymous")
        sess = e.get("session", "")
        if kind == "participant":
            if study_db.upsert_participant(
                participant_id=who, session_id=sess,
                condition=e.get("condition", "full"), age=e.get("age"),
                gender=e.get("gender", ""), education=e.get("education", ""),
                field=e.get("field", ""), consent=e.get("consent", False),
            ):
                stats["participants"] += 1
        elif kind == "background":
            rows = [(a.get("key", ""), a.get("question", ""), a.get("answer", ""))
                    for a in e.get("answers", [])]
            if rows and study_db.save_background(
                participant_id=who, session_id=sess, answers=rows,
            ):
                stats["background"] += 1
        elif kind == "post_study":
            rows = [(a.get("key", ""), a.get("question", ""), a.get("answer", ""))
                    for a in e.get("answers", [])]
            if rows and study_db.save_post_study(
                participant_id=who, session_id=sess, answers=rows,
            ):
                stats["post_study"] += 1
        elif kind == "category_feedback":
            rows = [(a.get("key", ""), a.get("question", ""), a.get("answer", ""))
                    for a in e.get("answers", [])]
            if rows and study_db.save_category_feedback(
                participant_id=who, session_id=sess,
                category=e.get("category", ""), position=e.get("position"),
                n_answers=e.get("n_answers"), n_videos=e.get("n_videos"),
                answers=rows,
            ):
                stats["category_feedback"] += 1
        elif kind == "answer":
            if study_db.record_answer(
                query_id=e.get("query_id", ""), session_id=sess,
                participant_id=who, condition=e.get("condition", "full"),
                question=e.get("question", ""),
                answer=e.get("answer", ""), video=e.get("video", ""),
                category=e.get("category", ""), n_frames=e.get("n_frames", 0),
                abstained=e.get("abstained", False),
                latency_s=e.get("latency_s", 0.0), frames=e.get("frames", []),
                provider=e.get("provider", ""), model=e.get("model", ""),
                settings=e.get("settings", {}), error=e.get("error", ""),
            ):
                stats["answers"] += 1
        elif kind == "rating":
            # "rating" is the pre-database single-star field.
            legacy = e.get("rating")
            if study_db.record_ratings(
                query_id=e.get("query_id", ""),
                correctness=e.get("correctness"),
                trust=e.get("trust"),
                helpfulness=e.get("helpfulness", legacy),
                scale_max=e.get("scale_max", 5),
                frames_right=e.get("frames_right"),
                duplicates=e.get("duplicates"),
            ):
                stats["ratings"] += 1
        elif kind == "play_moment":
            if study_db.record_playback(
                query_id=e.get("query_id", ""), session_id=sess,
                participant_id=who, frame_number=e.get("frame_number"),
                start_s=e.get("start_s", 0.0), source=e.get("source", ""),
            ):
                stats["playbacks"] += 1
        elif kind == "session_end":
            study_db.mark_finished(who)

    return stats


if __name__ == "__main__":
    result = migrate_jsonl()
    print("Replayed the event mirror into the database.")
    for key, value in result.items():
        print(f"  {key:<14} {value}")
