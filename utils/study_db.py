"""utils/study_db.py - SQLite store for the user study.

The study needs to survive a laptop closing mid-session, be readable without
the app running, and stay queryable after the schema grows. SQLite gives all
three: one file, no server, ships with Python, opens in DB Browser for
SQLite or any spreadsheet tool, and reads straight into pandas.

Tables, normalised on the grain of the thing being recorded:

    participants        one row per person, written at login
    background_answers  one row per background question answered
    interactions        one row per answer the system produced, the answer
                        text itself, and the three ratings given to it
    retrieved_frames    one row per frame shown in support of an answer
    playbacks           one row per click on "Play this moment"
    category_feedback   one row per item of the short questionnaire asked
                        when a participant leaves a video category

Nina asked for the first three. ``playbacks`` exists because a participant
may play zero, one or several moments for a single answer, which cannot fit
in an ``interactions`` row without either aggregating the clicks away or
duplicating the answer. ``retrieved_frames`` exists for the same reason on
the retrieval side, and because the frames shown are the evidence the whole
thesis is about, so they deserve rows that can be counted, joined and
filtered rather than a JSON blob nobody can query.

Ratings stay as columns on ``interactions``. Every answer gets exactly the
same three, so a separate table would add a join without adding flexibility.

Views. Everything prefixed ``v_`` is a read-only, human-readable join meant
to be opened directly in a database browser or pulled into pandas with one
line. They are dropped and recreated on every connection, so improving one
takes effect immediately without a migration.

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

# Bumped whenever the table shapes change. ``_migrate`` brings an older file
# up to this without losing what is already in it.
SCHEMA_VERSION = 7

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

CREATE TABLE IF NOT EXISTS post_study_answers (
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
    answer             TEXT,
    video              TEXT,
    category           TEXT,
    n_frames           INTEGER,
    abstained          INTEGER,
    latency_s          REAL,
    provider           TEXT,
    model              TEXT,
    settings_json      TEXT,
    rating_correctness INTEGER,
    rating_trust       INTEGER,
    rating_helpfulness INTEGER,
    rating_scale_max   INTEGER,
    -- Whether the participant judged the retrieved frames right for their
    -- question. Text, not a number, because the answer is one of three
    -- named states and averaging "partly correct" would invent a scale
    -- nobody was offered. Null when the system abstained, since there was
    -- no frame to judge.
    rating_frames      TEXT,
    -- Whether the participant saw duplicates among the frames, "Yes" or
    -- "No". Null when fewer than two frames were shown, since one frame
    -- cannot duplicate itself and the question was never put.
    rating_duplicates  TEXT,
    rated_at           TEXT,
    play_count         INTEGER NOT NULL DEFAULT 0,
    asked_at           TEXT,
    -- Set only when the question failed. A question that errors is still a
    -- question the participant asked, and it used to leave no row at all, so
    -- the gap was invisible afterwards and only the facilitator's notes could
    -- say a question had gone missing.
    error              TEXT
);

CREATE TABLE IF NOT EXISTS retrieved_frames (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    query_id      TEXT NOT NULL,
    rank          INTEGER,
    frame_number  INTEGER,
    timestamp_sec REAL,
    span_start    REAL,
    span_end      REAL,
    ocr_text      TEXT,
    played        INTEGER NOT NULL DEFAULT 0,
    UNIQUE (query_id, frame_number)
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

-- The questionnaire asked each time a participant leaves a video category,
-- so the judgement is about that category while it is still fresh. One row
-- per item, the same shape as the two other questionnaires, plus the
-- category it is about and two facts about the visit: how many answers the
-- participant got in it, and in which position the category came. A brief
-- visit and a warm up can then be told from a full block in the analysis
-- rather than being guessed at.
CREATE TABLE IF NOT EXISTS category_feedback (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    participant_id TEXT NOT NULL,
    session_id     TEXT,
    category       TEXT NOT NULL,
    position       INTEGER,
    n_answers      INTEGER,
    n_videos       INTEGER,
    question_key   TEXT NOT NULL,
    question_text  TEXT,
    answer         TEXT,
    answered_at    TEXT,
    UNIQUE (participant_id, category, question_key)
);

CREATE INDEX IF NOT EXISTS idx_interactions_participant
    ON interactions (participant_id);
CREATE INDEX IF NOT EXISTS idx_frames_query
    ON retrieved_frames (query_id);
CREATE INDEX IF NOT EXISTS idx_playbacks_query
    ON playbacks (query_id);
"""

# Read-only conveniences. Column names stay snake_case rather than prose, so
# the same view is pleasant to read in a browser and still easy to write SQL
# against without quoting every identifier.
VIEWS = """
DROP VIEW IF EXISTS v_answers;
CREATE VIEW v_answers AS
SELECT
    i.asked_at              AS asked_at,
    i.participant_id        AS participant,
    i.condition             AS condition,
    i.category              AS category,
    i.video                 AS video,
    i.question              AS question,
    i.answer                AS answer,
    CASE i.abstained WHEN 1 THEN 'yes' ELSE 'no' END AS abstained,
    i.n_frames              AS frames_shown,
    i.play_count            AS moments_played,
    i.rating_correctness    AS correctness,
    i.rating_trust          AS trust,
    i.rating_helpfulness    AS helpfulness,
    i.rating_frames         AS frames_right,
    i.rating_duplicates     AS duplicates,
    ROUND(i.latency_s, 1)   AS seconds,
    i.model                 AS model,
    i.error                 AS error,
    i.query_id              AS query_id
FROM interactions i;

DROP VIEW IF EXISTS v_frames;
CREATE VIEW v_frames AS
SELECT
    i.participant_id        AS participant,
    i.category              AS category,
    i.video                 AS video,
    i.question              AS question,
    f.rank                  AS rank,
    f.frame_number          AS frame_number,
    ROUND(f.timestamp_sec, 2) AS at_second,
    CASE f.played WHEN 1 THEN 'yes' ELSE 'no' END AS played,
    f.ocr_text              AS on_screen_text,
    f.query_id              AS query_id
FROM retrieved_frames f
JOIN interactions i ON i.query_id = f.query_id;

DROP VIEW IF EXISTS v_participants;
CREATE VIEW v_participants AS
SELECT
    p.participant_id                     AS participant,
    p.condition                          AS condition,
    p.age                                AS age,
    p.gender                             AS gender,
    -- Education and field of study were asked at sign in until they were
    -- dropped. The columns stay in the participants table, so nothing
    -- recorded earlier is lost; they simply stop appearing here.
    COUNT(i.query_id)                    AS questions_asked,
    SUM(CASE WHEN i.rating_helpfulness IS NOT NULL THEN 1 ELSE 0 END)
                                         AS answers_rated,
    ROUND(AVG(i.rating_correctness), 2)  AS mean_correctness,
    ROUND(AVG(i.rating_trust), 2)        AS mean_trust,
    ROUND(AVG(i.rating_helpfulness), 2)  AS mean_helpfulness,
    SUM(i.play_count)                    AS moments_played,
    p.started_at                         AS started_at,
    CASE WHEN p.finished_at IS NULL THEN 'no' ELSE 'yes' END AS finished
FROM participants p
LEFT JOIN interactions i ON i.participant_id = p.participant_id
GROUP BY p.participant_id;

DROP VIEW IF EXISTS v_background;
CREATE VIEW v_background AS
SELECT
    participant_id AS participant,
    MAX(CASE WHEN question_key = 'video_freq'    THEN answer END) AS video_freq,
    -- The two multiple answer questions hold their picks joined with "; ".
    MAX(CASE WHEN question_key = 'video_types'   THEN answer END) AS video_types,
    MAX(CASE WHEN question_key = 'video_sources' THEN answer END) AS video_sources,
    MAX(CASE WHEN question_key = 'find_habit'    THEN answer END) AS find_habit,
    MAX(CASE WHEN question_key = 'ai_freq'       THEN answer END) AS ai_freq,
    MAX(CASE WHEN question_key = 'ai_trust'      THEN answer END) AS ai_trust
    -- Two earlier questions are gone from here: 'english', which every
    -- participant answered the same way, and 'verify_habit', which moved
    -- to the closing questionnaire so it cannot prime the session. Rows
    -- written under either key stay in background_answers and simply
    -- stop appearing in this view; nothing is deleted.
FROM background_answers
GROUP BY participant_id;

-- One row per participant who reached the closing questionnaire.
--
-- Raw NASA-TLX (Hart 2006): four subscales, each 0 to 100, where higher is
-- more workload on all four (performance runs from Very successful to Not
-- successful). raw_tlx is their mean.
--
-- Trust in the system's information: the UEQ+ scale Trustworthiness of
-- Content, complete, four positions from 1 to 7, each scored as the
-- position minus four, -3 to +3, averaged into trust_content.
--
-- User experience: the UEQ-S, eight positions from 1 to 7 scored the same
-- way. ueq_pragmatic is the first four, ueq_hedonic the last four, and
-- ueq_overall all eight (Schrepp, Hinderks and Thomaschewski 2017).
--
-- bi_future is the intention to use the system again, 1 to 5 agreement,
-- and final_comments the optional last box, both from the page after the
-- questionnaire.
--
-- NULL arithmetic leaves a score NULL until all its items are in, which is
-- the right reading of an incomplete scale. Rows under keys from earlier
-- versions of this page stay in post_study_answers and no longer appear
-- here; nothing is deleted.
DROP VIEW IF EXISTS v_post_study;
CREATE VIEW v_post_study AS
SELECT
    *,
    ROUND((tlx_mental + tlx_performance + tlx_effort + tlx_frustration)
          / 4.0, 1) AS raw_tlx,
    ROUND((trust_useful + trust_plausible + trust_trustworthy
           + trust_accurate) / 4.0 - 4, 2) AS trust_content,
    ROUND((ueq_01 + ueq_02 + ueq_03 + ueq_04) / 4.0 - 4, 2) AS ueq_pragmatic,
    ROUND((ueq_05 + ueq_06 + ueq_07 + ueq_08) / 4.0 - 4, 2) AS ueq_hedonic,
    ROUND((ueq_01 + ueq_02 + ueq_03 + ueq_04
         + ueq_05 + ueq_06 + ueq_07 + ueq_08) / 8.0 - 4, 2) AS ueq_overall
FROM (
    SELECT
        participant_id AS participant,
        MAX(CASE WHEN question_key = 'tlx_mental'        THEN CAST(answer AS INTEGER) END) AS tlx_mental,
        MAX(CASE WHEN question_key = 'tlx_performance'   THEN CAST(answer AS INTEGER) END) AS tlx_performance,
        MAX(CASE WHEN question_key = 'tlx_effort'        THEN CAST(answer AS INTEGER) END) AS tlx_effort,
        MAX(CASE WHEN question_key = 'tlx_frustration'   THEN CAST(answer AS INTEGER) END) AS tlx_frustration,
        MAX(CASE WHEN question_key = 'trust_useful'      THEN CAST(answer AS INTEGER) END) AS trust_useful,
        MAX(CASE WHEN question_key = 'trust_plausible'   THEN CAST(answer AS INTEGER) END) AS trust_plausible,
        MAX(CASE WHEN question_key = 'trust_trustworthy' THEN CAST(answer AS INTEGER) END) AS trust_trustworthy,
        MAX(CASE WHEN question_key = 'trust_accurate'    THEN CAST(answer AS INTEGER) END) AS trust_accurate,
        MAX(CASE WHEN question_key = 'ueq_01'           THEN CAST(answer AS INTEGER) END) AS ueq_01,
        MAX(CASE WHEN question_key = 'ueq_02'           THEN CAST(answer AS INTEGER) END) AS ueq_02,
        MAX(CASE WHEN question_key = 'ueq_03'           THEN CAST(answer AS INTEGER) END) AS ueq_03,
        MAX(CASE WHEN question_key = 'ueq_04'           THEN CAST(answer AS INTEGER) END) AS ueq_04,
        MAX(CASE WHEN question_key = 'ueq_05'           THEN CAST(answer AS INTEGER) END) AS ueq_05,
        MAX(CASE WHEN question_key = 'ueq_06'           THEN CAST(answer AS INTEGER) END) AS ueq_06,
        MAX(CASE WHEN question_key = 'ueq_07'           THEN CAST(answer AS INTEGER) END) AS ueq_07,
        MAX(CASE WHEN question_key = 'ueq_08'           THEN CAST(answer AS INTEGER) END) AS ueq_08,
        MAX(CASE WHEN question_key = 'bi_future'         THEN CAST(answer AS INTEGER) END) AS bi_future,
        MAX(CASE WHEN question_key = 'final_comments'    THEN answer END) AS final_comments,
        MIN(answered_at) AS answered_at
    FROM post_study_answers
    GROUP BY participant_id
);

-- One row per participant per category they gave feedback on, items as
-- columns. position says whether the category came first, second or third
-- in the session, which is what an order effect would be checked against.
-- The four statements are worded the same in every category, so they can
-- be compared across categories: the answers were right (cat_correct), the
-- frames led to the right place (cat_find), they would rely on the system
-- for this kind of video (cat_rely), and they would use it to find a
-- specific part or piece of information in a video (cat_use, added in
-- October 2026, so empty for windows answered before). Two optional boxes
-- ask what worked well (cat_positive) and what did not (cat_negative).
DROP VIEW IF EXISTS v_category_feedback;
CREATE VIEW v_category_feedback AS
SELECT
    participant_id AS participant,
    category,
    MAX(position)  AS position,
    MAX(n_answers) AS n_answers,
    MAX(n_videos)  AS n_videos,
    MAX(CASE WHEN question_key = 'cat_correct' THEN CAST(answer AS INTEGER) END) AS cat_correct,
    MAX(CASE WHEN question_key = 'cat_find'    THEN CAST(answer AS INTEGER) END) AS cat_find,
    MAX(CASE WHEN question_key = 'cat_rely'    THEN CAST(answer AS INTEGER) END) AS cat_rely,
    MAX(CASE WHEN question_key = 'cat_use'     THEN CAST(answer AS INTEGER) END) AS cat_use,
    MAX(CASE WHEN question_key = 'cat_positive' THEN answer END) AS cat_positive,
    MAX(CASE WHEN question_key = 'cat_negative' THEN answer END) AS cat_negative,
    MIN(answered_at) AS answered_at
FROM category_feedback
GROUP BY participant_id, category;

-- The same, averaged per category: the participants' side of RQ1, next to
-- the per answer means in v_by_category.
DROP VIEW IF EXISTS v_category_feedback_summary;
CREATE VIEW v_category_feedback_summary AS
SELECT
    category,
    COUNT(*)                   AS participants,
    ROUND(AVG(n_answers), 1)   AS mean_answers,
    ROUND(AVG(cat_correct), 2) AS correct,
    ROUND(AVG(cat_find), 2)    AS find,
    ROUND(AVG(cat_rely), 2)    AS rely,
    ROUND(AVG(cat_use), 2)     AS use
FROM v_category_feedback
GROUP BY category;

DROP VIEW IF EXISTS v_by_category;
CREATE VIEW v_by_category AS
SELECT
    category                              AS category,
    COUNT(*)                              AS answers,
    ROUND(AVG(rating_correctness), 2)     AS mean_correctness,
    ROUND(AVG(rating_trust), 2)           AS mean_trust,
    ROUND(AVG(rating_helpfulness), 2)     AS mean_helpfulness,
    ROUND(100.0 * SUM(abstained) / COUNT(*), 0)  AS abstained_pct,
    ROUND(AVG(n_frames), 2)               AS mean_frames_shown,
    ROUND(AVG(latency_s), 1)              AS mean_seconds
FROM interactions
GROUP BY category;
"""


def db_path() -> str:
    os.makedirs(DB_DIR, exist_ok=True)
    return os.path.join(DB_DIR, DB_FILE)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


_schema_ready = False


def _columns(conn, table) -> set:
    return {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}


def _migrate(conn):
    """Bring a database written by an older version up to date.

    Version 1 stored the frames as a JSON blob on the answer row and did not
    keep the answer text at all. Version 2 adds the answer and expands the
    blob into ``retrieved_frames``, so a study that already collected data
    keeps it and gains rows for the frames rather than starting over.
    Version 3 adds ``error``, so a question that failed leaves a row instead
    of leaving nothing. Version 4 adds ``rating_frames``, the fourth
    rating, which judges the evidence rather than the answer. Version 5 adds
    the ``post_study_answers`` table for the closing questionnaire; the
    CREATE IF NOT EXISTS in ``SCHEMA`` brings it in on an older file, so
    nothing here has to move data. Version 6 adds ``category_feedback`` the
    same way. Version 7 adds ``rating_duplicates``, whether the participant
    saw duplicates among two or more frames.
    """
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    if version >= SCHEMA_VERSION:
        return

    existing = _columns(conn, "interactions")
    if existing and "answer" not in existing:
        conn.execute("ALTER TABLE interactions ADD COLUMN answer TEXT")

    if existing and "error" not in existing:
        conn.execute("ALTER TABLE interactions ADD COLUMN error TEXT")

    if existing and "rating_frames" not in existing:
        conn.execute("ALTER TABLE interactions ADD COLUMN rating_frames TEXT")

    if existing and "rating_duplicates" not in existing:
        conn.execute(
            "ALTER TABLE interactions ADD COLUMN rating_duplicates TEXT")

    if existing and "frames_json" in existing:
        rows = conn.execute(
            "SELECT query_id, frames_json FROM interactions "
            "WHERE frames_json IS NOT NULL AND frames_json != ''").fetchall()
        for query_id, blob in rows:
            try:
                frames = json.loads(blob)
            except (json.JSONDecodeError, TypeError):
                continue
            for rank, frame in enumerate(frames or [], start=1):
                if not isinstance(frame, dict):
                    continue
                conn.execute(
                    "INSERT OR IGNORE INTO retrieved_frames "
                    "(query_id, rank, frame_number, timestamp_sec) "
                    "VALUES (?, ?, ?, ?)",
                    (query_id, rank, frame.get("frame_number"),
                     frame.get("timestamp_sec")),
                )
        conn.execute("ALTER TABLE interactions DROP COLUMN frames_json")

    conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")


def connect() -> sqlite3.Connection:
    """Open the database, creating or upgrading its schema on first use.

    WAL journalling is enabled so a reader (the analysis script, a database
    browser) cannot block the app mid-session, and so an interrupted write
    rolls back cleanly rather than truncating the file.

    The caller owns the connection and must close it. Inside this module use
    ``_session()``, which closes for you.
    """
    global _schema_ready
    conn = sqlite3.connect(db_path(), timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    if not _schema_ready:
        conn.executescript(SCHEMA)
        _migrate(conn)
        conn.executescript(VIEWS)
        conn.commit()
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
    consent: bool,
    education: str = "",
    field: str = "",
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


# The two questionnaires have the same shape and the same write, so one
# function serves both. The table comes from this tuple and never from a
# caller, so the f-string below is not a way to reach an arbitrary table.
_ANSWER_TABLES = ("background_answers", "post_study_answers")


def _save_answers(table: str, *, participant_id: str, session_id: str,
                  answers: list) -> bool:
    """Store one questionnaire.

    ``answers`` is a list of (key, question_text, answer). The unique index
    on (participant, key) means re-submitting overwrites rather than
    duplicating, which is what should happen if someone goes back a step.
    """
    if table not in _ANSWER_TABLES:
        raise ValueError(table)
    try:
        with _session() as conn:
            conn.executemany(
                f"""
                INSERT INTO {table}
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


def save_background(*, participant_id: str, session_id: str,
                    answers: list) -> bool:
    """Store the background questionnaire asked before the session."""
    return _save_answers("background_answers", participant_id=participant_id,
                         session_id=session_id, answers=answers)


def save_post_study(*, participant_id: str, session_id: str,
                    answers: list) -> bool:
    """Store the closing questionnaire asked after the session."""
    return _save_answers("post_study_answers", participant_id=participant_id,
                         session_id=session_id, answers=answers)


def save_category_feedback(*, participant_id: str, session_id: str,
                           category: str, position: int, n_answers: int,
                           n_videos: int, answers: list) -> bool:
    """Store the questionnaire asked when a participant leaves a category.

    ``answers`` is a list of (key, question_text, answer), as for the other
    two questionnaires. Keyed on participant, category and item, so
    submitting the same category twice overwrites rather than duplicates.
    """
    try:
        with _session() as conn:
            conn.executemany(
                """
                INSERT INTO category_feedback
                    (participant_id, session_id, category, position,
                     n_answers, n_videos, question_key, question_text,
                     answer, answered_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(participant_id, category, question_key)
                DO UPDATE SET
                    answer      = excluded.answer,
                    position    = excluded.position,
                    n_answers   = excluded.n_answers,
                    n_videos    = excluded.n_videos,
                    answered_at = excluded.answered_at
                """,
                [(participant_id, session_id, category, position, n_answers,
                  n_videos, k, q, str(a), _now()) for k, q, a in answers],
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
    answer: str,
    video: str,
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
    """Record one generated answer and the frames shown with it.

    The answer text is stored, not only the question. Without it the ratings
    cannot be interpreted later, a disagreement between two participants
    cannot be examined, and nothing in the thesis can quote what the system
    actually said.

    ``abstained`` is stored explicitly rather than inferred from
    ``n_frames == 0`` so the analysis can tell a deliberate refusal apart
    from a retrieval failure.

    ``error`` is set only when the question failed. A failed question is
    still a question the participant asked, and recording it is the only way
    the gap is visible when the data is read months later.

    The upsert names the answer columns explicitly instead of using
    INSERT OR REPLACE. Replacing a row rewrites every column, so a second
    write for the same query_id would blank the ratings and the play count
    already collected against it.
    """
    try:
        with _session() as conn:
            conn.execute(
                """
                INSERT INTO interactions
                    (query_id, session_id, participant_id, condition,
                     question, answer, video, category, n_frames, abstained,
                     latency_s, provider, model, settings_json, asked_at,
                     error)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(query_id) DO UPDATE SET
                    session_id     = excluded.session_id,
                    participant_id = excluded.participant_id,
                    condition      = excluded.condition,
                    question       = excluded.question,
                    answer         = excluded.answer,
                    video          = excluded.video,
                    category       = excluded.category,
                    n_frames       = excluded.n_frames,
                    abstained      = excluded.abstained,
                    latency_s      = excluded.latency_s,
                    provider       = excluded.provider,
                    model          = excluded.model,
                    settings_json  = excluded.settings_json,
                    asked_at       = excluded.asked_at,
                    error          = excluded.error
                """,
                (query_id, session_id, participant_id, condition,
                 question, answer, video, category, int(n_frames),
                 int(bool(abstained)), round(float(latency_s), 2),
                 provider, model, json.dumps(settings, ensure_ascii=False),
                 _now(), error or None),
            )
            for rank, frame in enumerate(frames or [], start=1):
                conn.execute(
                    """
                    INSERT INTO retrieved_frames
                        (query_id, rank, frame_number, timestamp_sec,
                         span_start, span_end, ocr_text)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(query_id, frame_number) DO UPDATE SET
                        rank          = excluded.rank,
                        timestamp_sec = excluded.timestamp_sec,
                        span_start    = excluded.span_start,
                        span_end      = excluded.span_end,
                        ocr_text      = excluded.ocr_text
                    """,
                    (query_id, frame.get("rank", rank),
                     frame.get("frame_number"), frame.get("timestamp_sec"),
                     frame.get("span_start"), frame.get("span_end"),
                     frame.get("ocr_text")),
                )
        return True
    except sqlite3.Error:
        return False


def record_ratings(
    *,
    query_id: str,
    correctness: Optional[int],
    trust: Optional[int],
    helpfulness: Optional[int],
    scale_max: int,
    frames_right: Optional[str] = None,
    duplicates: Optional[str] = None,
) -> bool:
    """Attach the ratings to an answer already recorded.

    An UPDATE rather than an INSERT, so a rating can never create a row for
    an answer that was never generated.

    ``frames_right`` is None when the system abstained. There were no
    frames, so the question was never put, and a null says that rather than
    a "No" that would read as retrieval having failed.

    ``duplicates`` is None when fewer than two frames were shown, for the
    same reason: there was nothing to compare.
    """
    return _run(
        """
        UPDATE interactions
           SET rating_correctness = ?,
               rating_trust       = ?,
               rating_helpfulness = ?,
               rating_scale_max   = ?,
               rating_frames      = ?,
               rating_duplicates  = ?,
               rated_at           = ?
         WHERE query_id = ?
        """,
        (correctness, trust, helpfulness, int(scale_max), frames_right,
         duplicates, _now(), query_id),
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
    the "Source of answer" panel, so the two can be compared. The matching
    retrieved frame is flagged as played, which is what makes "were the
    frames we showed the ones people actually opened" answerable.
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
            if frame_number is not None:
                conn.execute(
                    "UPDATE retrieved_frames SET played = 1 "
                    "WHERE query_id = ? AND frame_number = ?",
                    (query_id, frame_number),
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
    out = {"participants": 0, "interactions": 0, "rated": 0,
           "frames": 0, "playbacks": 0}
    try:
        with _session() as conn:
            out["participants"] = conn.execute(
                "SELECT COUNT(*) FROM participants").fetchone()[0]
            out["interactions"] = conn.execute(
                "SELECT COUNT(*) FROM interactions").fetchone()[0]
            out["rated"] = conn.execute(
                "SELECT COUNT(*) FROM interactions "
                "WHERE rating_helpfulness IS NOT NULL").fetchone()[0]
            out["frames"] = conn.execute(
                "SELECT COUNT(*) FROM retrieved_frames").fetchone()[0]
            out["playbacks"] = conn.execute(
                "SELECT COUNT(*) FROM playbacks").fetchone()[0]
    except sqlite3.Error:
        pass
    return out


def used_participant_ids() -> set:
    """Every participant code already in the database.

    The sign in page offers only the codes not in here, so each code is
    used once. Deleting a participant with ``study_data.py --delete``
    frees the code again, which is how the slot of a session that could
    not be used goes back into the list.
    """
    try:
        with _session() as conn:
            return {row[0] for row in conn.execute(
                "SELECT participant_id FROM participants")}
    except sqlite3.Error:
        return set()


def participant_progress(participant_id: str) -> Optional[dict]:
    """How far a participant got before their session broke off.

    Read when the facilitator resumes a session with ``?pid=``, so the app
    carries on from where it stopped instead of from zero: answers and
    videos per category, the position and answer count each category's
    feedback was given at, whether the background questions are done,
    the age and gender given at sign in, and how long the session had
    run up to its last recorded step. None if the code is unknown.

    Answers that failed with an error are left out, as the app leaves
    them out of its own count.
    """
    try:
        with _session() as conn:
            person = conn.execute(
                "SELECT age, gender, started_at FROM participants "
                "WHERE participant_id = ?", (participant_id,)).fetchone()
            if person is None:
                return None
            answered = """
                FROM interactions
                WHERE participant_id = ? AND category NOT IN ('', 'Uploaded')
                  AND (error IS NULL OR error = '')"""
            answers, videos = {}, {}
            for cat, video in conn.execute(
                    "SELECT category, video" + answered, (participant_id,)):
                answers[cat] = answers.get(cat, 0) + 1
                videos.setdefault(cat, set()).add(video or "")
            # The count at feedback time is the answers asked before it,
            # so a category asked in again afterwards is owed it again.
            feedback = {}
            for cat, pos, at in conn.execute(
                    "SELECT category, MIN(position), MAX(answered_at) "
                    "FROM category_feedback WHERE participant_id = ? "
                    "GROUP BY category", (participant_id,)).fetchall():
                n = conn.execute(
                    "SELECT COUNT(*)" + answered
                    + " AND category = ? AND asked_at <= ?",
                    (participant_id, cat, at)).fetchone()[0]
                feedback[cat] = (pos, n)
            background = conn.execute(
                "SELECT COUNT(*) FROM background_answers "
                "WHERE participant_id = ?", (participant_id,)).fetchone()[0]
            last = max(
                (row[0] for row in conn.execute(
                    """
                    SELECT MAX(asked_at) FROM interactions WHERE participant_id = ?
                    UNION ALL SELECT MAX(rated_at) FROM interactions WHERE participant_id = ?
                    UNION ALL SELECT MAX(answered_at) FROM category_feedback WHERE participant_id = ?
                    UNION ALL SELECT MAX(answered_at) FROM background_answers WHERE participant_id = ?
                    UNION ALL SELECT MAX(clicked_at) FROM playbacks WHERE participant_id = ?
                    """, (participant_id,) * 5) if row[0]),
                default=None)
    except sqlite3.Error:
        return None
    elapsed = 0
    if person[2] and last:
        try:
            elapsed = max(0, int((datetime.fromisoformat(last)
                                  - datetime.fromisoformat(person[2]))
                                 .total_seconds()))
        except ValueError:
            pass
    return {"answers": answers, "videos": videos, "feedback": feedback,
            "background": background > 0, "age": person[0],
            "gender": person[1] or "", "elapsed_s": elapsed}


def participant_exists(participant_id: str) -> bool:
    try:
        with _session() as conn:
            row = conn.execute(
                "SELECT 1 FROM participants WHERE participant_id = ?",
                (participant_id,)).fetchone()
        return row is not None
    except sqlite3.Error:
        return False
