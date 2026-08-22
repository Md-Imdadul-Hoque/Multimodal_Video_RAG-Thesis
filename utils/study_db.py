"""utils/study_db.py - SQLite store for the user study.

The study needs to survive a laptop closing mid-session, be readable without
the app running, and stay queryable after the schema grows. SQLite gives all
three: one file, no server, ships with Python, opens in any spreadsheet tool
and reads straight into pandas.

Schema. Four tables, normalised on the grain of the thing being recorded.

    participants        one row per person, written at login
    background_answers  one row per background question answered
    interactions        one row per answer the system produced, and the
                        three ratings the participant gave it
    playbacks           one row per click on "Play this moment"

Nina asked for the first three. ``playbacks`` is the fourth because a
participant may play zero, one or several moments for a single answer, so
those clicks cannot live inside an ``interactions`` row without either
aggregating them away or duplicating the answer. ``interactions`` keeps a
``play_count`` for convenience, and ``playbacks`` keeps the detail.

Ratings live as columns on ``interactions`` rather than as their own table.
Every answer gets exactly the same three ratings, so a separate table would
add a join without adding any flexibility.

Writing never raises. A failed write must not interrupt a session in front
of a participant, so every function returns True or False and the caller
decides whether to say anything.

``study_logs/`` holds participant data, so it is git-ignored and stays on
university infrastructure.
"""

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Optional

DB_DIR = "study_logs"
DB_FILE = "study.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS participants (
    participant_id TEXT PRIMARY KEY,
    session_id     TEXT,
    condition      TEXT,
    age            INTEGER,
    gender         TEXT,
    education      TEXT,
    field          TEXT,
    consent        INTEGER,
    started_at     TEXT,
    finished_at    TEXT
);

CREATE TABLE IF NOT EXISTS background_answers (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    participant_id TEXT NOT NULL,
    session_id     TEXT,
    question_key   TEXT NOT NULL,
    question_text  TEXT,
    answer         TEXT,
    answered_at    TEXT,
    UNIQUE (participant_id, question_key)
);

CREATE TABLE IF NOT EXISTS interactions (
    query_id           TEXT PRIMARY KEY,
    session_id         TEXT,
    participant_id     TEXT,
    condition          TEXT,
    question           TEXT,
    video              TEXT,
    category           TEXT,
    n_frames           INTEGER,
    abstained          INTEGER,
    latency_s          REAL,
    frames_json        TEXT,
    provider           TEXT,
    model              TEXT,
    settings_json      TEXT,
    rating_correctness INTEGER,
    rating_trust       INTEGER,
    rating_helpfulness INTEGER,
    rating_scale_max   INTEGER,
    rated_at           TEXT,
    play_count         INTEGER NOT NULL DEFAULT 0,
    asked_at           TEXT
);

CREATE TABLE IF NOT EXISTS playbacks (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    query_id       TEXT,
    session_id     TEXT,
    participant_id TEXT,
    frame_number   INTEGER,
    start_s        REAL,
    source         TEXT,
    clicked_at     TEXT
);

CREATE INDEX IF NOT EXISTS idx_interactions_participant
    ON interactions (participant_id);
CREATE INDEX IF NOT EXISTS idx_playbacks_query
    ON playbacks (query_id);
"""


def db_path() -> str:
    os.makedirs(DB_DIR, exist_ok=True)
    return os.path.join(DB_DIR, DB_FILE)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


_schema_ready = False


def connect() -> sqlite3.Connection:
    """Open the database, creating it and its schema on first use.

    WAL journalling is enabled so a reader (the analysis script, a
    spreadsheet) cannot block the app mid-session, and so an interrupted
    write rolls back cleanly rather than truncating the file.

    The caller owns the connection and must close it. Inside this module use
    ``_session()``, which closes for you.
    """
    global _schema_ready
    first = not os.path.exists(db_path())
    conn = sqlite3.connect(db_path(), timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    if first or not _schema_ready:
        conn.executescript(SCHEMA)
        _schema_ready = True
    return conn


@contextmanager
def _session():
    """Open, commit on success, and always close.

    ``sqlite3.Connection`` used directly as a context manager commits or
    rolls back but does not close. On Windows that leaves the file locked,
    and in a long-running Streamlit session it leaks handles, so every
    internal write goes through here instead.
    """
    conn = connect()
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def _run(sql: str, params: tuple = ()) -> bool:
    try:
        with _session() as conn:
            conn.execute(sql, params)
        return True
    except sqlite3.Error:
        return False


# ── Writes ───────────────────────────────────────────────────────

def upsert_participant(
    *,
    participant_id: str,
    session_id: str,
    condition: str,
    age: Optional[int],
    gender: str,
    education: str,
    field: str,
    consent: bool,
) -> bool:
    """Create or update the participant row written at login.

    Upsert rather than insert because a participant whose browser reloads
    mid-session lands on the login page again, and re-entering the same code
    should resume the session rather than fail on a duplicate key.
    """
    return _run(
        """
        INSERT INTO participants
            (participant_id, session_id, condition, age, gender,
             education, field, consent, started_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(participant_id) DO UPDATE SET
            session_id = excluded.session_id,
            condition  = excluded.condition,
            age        = excluded.age,
            gender     = excluded.gender,
            education  = excluded.education,
            field      = excluded.field,
            consent    = excluded.consent
        """,
        (participant_id, session_id, condition, age, gender,
         education, field, int(bool(consent)), _now()),
    )


def save_background(
    *,
    participant_id: str,
    session_id: str,
    answers: list,
) -> bool:
    """Store the background questionnaire.

    ``answers`` is a list of (key, question_text, answer). The unique index
    on (participant, key) means re-submitting overwrites rather than
    duplicating, which is what should happen if someone goes back a step.
    """
    try:
        with _session() as conn:
            conn.executemany(
                """
                INSERT INTO background_answers
                    (participant_id, session_id, question_key,
                     question_text, answer, answered_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(participant_id, question_key) DO UPDATE SET
                    answer = excluded.answer,
                    answered_at = excluded.answered_at
                """,
                [(participant_id, session_id, k, q, str(a), _now())
                 for k, q, a in answers],
            )
        return True
    except sqlite3.Error:
        return False


def record_answer(
    *,
    query_id: str,
    session_id: str,
    participant_id: str,
    condition: str,
    question: str,
    video: str,
    category: str,
    n_frames: int,
    abstained: bool,
    latency_s: float,
    frames: list,
    provider: str,
    model: str,
    settings: dict,
) -> bool:
    """Record one generated answer, before any rating exists.

    ``abstained`` is stored explicitly rather than inferred from
    ``n_frames == 0`` so the analysis can tell a deliberate refusal apart
    from a retrieval failure.

    The upsert names the answer columns explicitly instead of using
    INSERT OR REPLACE. Replacing a row rewrites every column, so a second
    write for the same query_id would blank the ratings and the play count
    already collected against it. Naming the columns leaves participant
    data untouched no matter how often this is called.
    """
    return _run(
        """
        INSERT INTO interactions
            (query_id, session_id, participant_id, condition, question,
             video, category, n_frames, abstained, latency_s, frames_json,
             provider, model, settings_json, asked_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(query_id) DO UPDATE SET
            session_id     = excluded.session_id,
            participant_id = excluded.participant_id,
            condition      = excluded.condition,
            question       = excluded.question,
            video          = excluded.video,
            category       = excluded.category,
            n_frames       = excluded.n_frames,
            abstained      = excluded.abstained,
            latency_s      = excluded.latency_s,
            frames_json    = excluded.frames_json,
            provider       = excluded.provider,
            model          = excluded.model,
            settings_json  = excluded.settings_json,
            asked_at       = excluded.asked_at
        """,
        (query_id, session_id, participant_id, condition, question,
         video, category, int(n_frames), int(bool(abstained)),
         round(float(latency_s), 2), json.dumps(frames, ensure_ascii=False),
         provider, model, json.dumps(settings, ensure_ascii=False), _now()),
    )


def record_ratings(
    *,
    query_id: str,
    correctness: Optional[int],
    trust: Optional[int],
    helpfulness: Optional[int],
    scale_max: int,
) -> bool:
    """Attach the three ratings to an answer already recorded.

    An UPDATE rather than an INSERT, so a rating can never create a row for
    an answer that was never generated.
    """
    return _run(
        """
        UPDATE interactions
           SET rating_correctness = ?,
               rating_trust       = ?,
               rating_helpfulness = ?,
               rating_scale_max   = ?,
               rated_at           = ?
         WHERE query_id = ?
        """,
        (correctness, trust, helpfulness, int(scale_max), _now(), query_id),
    )


def record_playback(
    *,
    query_id: str,
    session_id: str,
    participant_id: str,
    frame_number: Optional[int],
    start_s: float,
    source: str,
) -> bool:
    """Record a click that played the video from a retrieved moment.

    ``source`` distinguishes the button under a frame from the one inside
    the "Source of answer" panel, so the two can be compared.
    """
    try:
        with _session() as conn:
            conn.execute(
                """
                INSERT INTO playbacks
                    (query_id, session_id, participant_id, frame_number,
                     start_s, source, clicked_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (query_id, session_id, participant_id, frame_number,
                 round(float(start_s), 2), source, _now()),
            )
            conn.execute(
                "UPDATE interactions SET play_count = play_count + 1 "
                "WHERE query_id = ?",
                (query_id,),
            )
        return True
    except sqlite3.Error:
        return False


def mark_finished(participant_id: str) -> bool:
    """Stamp the end of a session, so partial sessions are identifiable."""
    return _run(
        "UPDATE participants SET finished_at = ? WHERE participant_id = ?",
        (_now(), participant_id),
    )


# ── Reads ────────────────────────────────────────────────────────

def counts() -> dict:
    """Row counts per table, for the sidebar status line."""
    out = {"participants": 0, "interactions": 0, "rated": 0, "playbacks": 0}
    try:
        with _session() as conn:
            out["participants"] = conn.execute(
                "SELECT COUNT(*) FROM participants").fetchone()[0]
            out["interactions"] = conn.execute(
                "SELECT COUNT(*) FROM interactions").fetchone()[0]
            out["rated"] = conn.execute(
                "SELECT COUNT(*) FROM interactions "
                "WHERE rating_helpfulness IS NOT NULL").fetchone()[0]
            out["playbacks"] = conn.execute(
                "SELECT COUNT(*) FROM playbacks").fetchone()[0]
    except sqlite3.Error:
        pass
    return out


def participant_exists(participant_id: str) -> bool:
    try:
        with _session() as conn:
            row = conn.execute(
                "SELECT 1 FROM participants WHERE participant_id = ?",
                (participant_id,)).fetchone()
        return row is not None
    except sqlite3.Error:
        return False
