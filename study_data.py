"""study_data.py - Look at the study data, and clear test runs out of it.

Everything a session records lives in two files under ``study_logs/``:

    study.db             SQLite. Seven tables plus v_ views, and what the
                         analysis reads.
    study_events.jsonl   The same events as plain text, one per line.

Both matter when deleting. Removing rows from the database alone is not
enough, because ``analyze_study.py`` rebuilds the database from the mirror
whenever the database is missing, which would quietly bring deleted test
runs back. Every delete here touches both files.

Usage:

    python study_data.py                    what is stored right now
    python study_data.py --show             every answer, with its ratings
    python study_data.py --show P01         just that participant
    python study_data.py --delete P01       remove one participant
    python study_data.py --delete dev       remove development sessions
    python study_data.py --rename hasan PILOT1   give a participant a new code
    python study_data.py --reset            remove everything
    python study_data.py --backup           timestamped copy, no changes
    python study_data.py --pilot            any of the above, on the pilot
                                            study's files in study_logs/pilot

Deleting always writes a backup into ``study_logs/backups/`` first, so a
mistake costs a minute rather than a participant. ``--reset`` additionally
requires ``--yes``, because it is the one action that cannot be narrowed
down after the fact.
"""

import argparse
import json
import os
import shutil
import sqlite3
import sys
from datetime import datetime

LOG_DIR = "study_logs"
DB_PATH = os.path.join(LOG_DIR, "study.db")
JSONL_PATH = os.path.join(LOG_DIR, "study_events.jsonl")
BACKUP_DIR = os.path.join(LOG_DIR, "backups")
# The pilot study's own files, kept apart from the main study's. --pilot
# points every command at them.
PILOT_DIR = os.path.join(LOG_DIR, "pilot")

TABLES = ["participants", "background_answers", "post_study_answers",
          "category_feedback", "interactions", "retrieved_frames",
          "playbacks"]


def _has_table(conn, name):
    """True when the database already has this table.

    A file written before category feedback existed has no such table until
    the app opens it once, and a count or delete must not fail on it.
    """
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
        (name,)).fetchone() is not None


def setup_console():
    """Windows consoles default to cp1252 and cannot print the rule lines."""
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError):
        pass


def rule(title):
    print(f"\n{title}")
    print("─" * max(46, len(title)))


def connect():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def have_data():
    return os.path.exists(DB_PATH) or os.path.exists(JSONL_PATH)


# ── Backup ───────────────────────────────────────────────────────

def backup(label="backup"):
    """Copy both files into study_logs/backups/ under a timestamp."""
    if not have_data():
        return None
    os.makedirs(BACKUP_DIR, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    made = []
    for path, suffix in ((DB_PATH, "db"), (JSONL_PATH, "jsonl")):
        if os.path.exists(path):
            dest = os.path.join(BACKUP_DIR, f"{stamp}-{label}.{suffix}")
            shutil.copy2(path, dest)
            made.append(dest)
    return made


# ── Showing ──────────────────────────────────────────────────────

def summary():
    rule("What is stored")
    if not os.path.exists(DB_PATH):
        print(f"No database at {DB_PATH}.")
        if os.path.exists(JSONL_PATH):
            n = sum(1 for line in open(JSONL_PATH, encoding="utf-8")
                    if line.strip())
            print(f"The mirror has {n} event(s). Run analyze_study.py to "
                  f"rebuild the database from it.")
        else:
            print("Nothing recorded yet.")
        return

    conn = connect()
    try:
        for table in TABLES:
            if not _has_table(conn, table):
                continue
            n = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            print(f"  {table:<20}{n:>5} rows")

        people = conn.execute(
            "SELECT p.participant_id, p.age, p.condition, p.started_at,"
            "       COUNT(i.query_id) AS asked,"
            "       SUM(CASE WHEN i.rating_helpfulness IS NOT NULL"
            "                THEN 1 ELSE 0 END) AS rated "
            "  FROM participants p "
            "  LEFT JOIN interactions i"
            "         ON i.participant_id = p.participant_id "
            " GROUP BY p.participant_id ORDER BY p.started_at").fetchall()
    finally:
        conn.close()

    if not people:
        return
    rule("Participants")
    print(f"{'Code':<12}{'Asked':>6}{'Rated':>7}  {'Condition':<11}Started")
    for p in people:
        print(f"{p['participant_id']:<12}{p['asked'] or 0:>6}"
              f"{p['rated'] or 0:>7}  {(p['condition'] or ''):<11}"
              f"{(p['started_at'] or '')[:16]}")
    print(f"\nFiles:\n  {DB_PATH}\n  {JSONL_PATH}")


def show(participant=None):
    if not os.path.exists(DB_PATH):
        print(f"No database at {DB_PATH}.")
        return
    conn = connect()
    try:
        sql = ("SELECT participant_id, question, answer, video, category,"
               "       n_frames, abstained, latency_s, rating_correctness,"
               "       rating_trust, rating_helpfulness, play_count, asked_at"
               "  FROM interactions")
        params = ()
        if participant:
            sql += " WHERE participant_id = ?"
            params = (participant,)
        rows = conn.execute(sql + " ORDER BY asked_at", params).fetchall()

        where = " WHERE participant_id = ?" if participant else ""
        bg = conn.execute(
            "SELECT participant_id, question_text, answer "
            "FROM background_answers" + where, params).fetchall()
        post = conn.execute(
            "SELECT participant_id, question_text, answer "
            "FROM post_study_answers" + where + " ORDER BY id", params).fetchall()
        # The scores v_post_study computes for the closing pages. Read by
        # name, and only those the view has: the page has changed several
        # times, the view is rebuilt only when the app next opens the
        # database, and a column that is not there stops --show outright.
        have = {r[1] for r in conn.execute("PRAGMA table_info(v_post_study)")}
        wanted = [c for c in ("raw_tlx", "trust_content", "ueq_pragmatic",
                              "ueq_hedonic", "bi_future") if c in have]
        scores = conn.execute(
            "SELECT participant, " + ", ".join(wanted) + " FROM v_post_study"
            + (" WHERE participant = ?" if participant else ""),
            params).fetchall() if wanted else []
        catfb = (conn.execute(
            "SELECT participant_id, category, position, n_answers, "
            "question_text, answer FROM category_feedback" + where +
            " ORDER BY participant_id, position, id", params).fetchall()
            if _has_table(conn, "category_feedback") else [])
    finally:
        conn.close()

    if bg:
        rule("Background answers")
        for b in bg:
            print(f"  [{b['participant_id']}] {b['question_text']}")
            print(f"      → {b['answer']}")

    if catfb:
        rule("Category feedback")
        last = None
        for c in catfb:
            head = (c["participant_id"], c["category"])
            if head != last:
                print(f"  [{c['participant_id']}] {c['category']} "
                      f"(position {c['position']}, {c['n_answers']} answers)")
                last = head
            print(f"      {c['question_text']}")
            print(f"        → {c['answer']}")

    if post:
        rule("Closing questionnaire")
        names = {"raw_tlx": "workload (Raw TLX)", "trust_content": "trust",
                 "ueq_pragmatic": "UEQ-S pragmatic",
                 "ueq_hedonic": "UEQ-S hedonic", "bi_future": "use again"}
        for row in scores:
            parts = [f"{names[k]} "
                     f"{'incomplete' if row[k] is None else row[k]}"
                     for k in row.keys() if k != "participant"]
            print(f"  [{row['participant']}] " + ", ".join(parts))
        for b in post:
            print(f"  [{b['participant_id']}] {b['question_text']}")
            print(f"      → {b['answer']}")

    rule(f"Answers{f' by {participant}' if participant else ''}")
    if not rows:
        print("None recorded.")
        return
    for r in rows:
        print(f"\n  [{r['participant_id']}] {(r['asked_at'] or '')[:16]}  "
              f"{r['video'][:44]}  ({r['category']})")
        print(f"  Q: {r['question']}")
        answer = (r["answer"] or "").strip()
        if answer:
            # Wrapped and trimmed, because a full answer is several
            # paragraphs and this is a listing, not a transcript. Open
            # v_answers in a database browser to read one in full.
            flat = " ".join(answer.split())
            print(f"  A: {flat[:220]}{'…' if len(flat) > 220 else ''}")
        else:
            print("  A: (not stored, answer predates the schema change)")
        verdict = ("abstained, no frames shown" if r["abstained"]
                   else f"{r['n_frames']} frame(s) shown")
        print(f"     {verdict}, {r['latency_s']}s, "
              f"{r['play_count']} moment(s) played")
        if r["rating_helpfulness"] is None:
            print("     not rated")
        else:
            print(f"     correctness {r['rating_correctness']}  "
                  f"trust {r['rating_trust']}  "
                  f"helpfulness {r['rating_helpfulness']}")


# ── Deleting ─────────────────────────────────────────────────────

def filter_mirror(keep):
    """Rewrite the JSONL mirror, keeping only lines ``keep(event)`` accepts."""
    if not os.path.exists(JSONL_PATH):
        return 0
    kept, dropped = [], 0
    with open(JSONL_PATH, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                kept.append(line)      # unreadable, but do not silently lose it
                continue
            if keep(event):
                kept.append(line)
            else:
                dropped += 1
    with open(JSONL_PATH, "w", encoding="utf-8") as fh:
        fh.writelines(kept)
    return dropped


def delete_participant(participant):
    if not have_data():
        print("Nothing recorded yet.")
        return
    made = backup(f"before-delete-{participant}")

    removed = {}
    if os.path.exists(DB_PATH):
        conn = connect()
        try:
            # retrieved_frames has no participant column of its own, so it
            # is cleared through the answers it belongs to, before those
            # answers disappear.
            cur = conn.execute(
                "DELETE FROM retrieved_frames WHERE query_id IN "
                "(SELECT query_id FROM interactions WHERE participant_id = ?)",
                (participant,))
            removed["retrieved_frames"] = cur.rowcount
            for table in TABLES:
                if table == "retrieved_frames" or not _has_table(conn, table):
                    continue
                cur = conn.execute(
                    f"DELETE FROM {table} WHERE participant_id = ?",
                    (participant,))
                removed[table] = cur.rowcount
            conn.commit()
            conn.execute("VACUUM")
        finally:
            conn.close()

    dropped = filter_mirror(lambda e: e.get("participant") != participant)

    print(f"Removed participant {participant}.")
    for table, n in removed.items():
        print(f"  {table:<20}{n:>5} rows")
    print(f"  mirror{'':<14}{dropped:>5} events")
    if made:
        print("\nBacked up first to:")
        for path in made:
            print(f"  {path}")


def rename_participant(old, new):
    """Give a participant a new code in both files, changing nothing else.

    Made for the pilot sessions. Participants pick their code from the
    rows of the counterbalancing table, P01 to P21, and the app does not
    offer a code that is already used, so a pilot recorded as P02 would
    take P02's row and leave the design one row short.
    """
    if not os.path.exists(DB_PATH):
        print("Nothing recorded yet.")
        return
    conn = connect()
    try:
        has_old = conn.execute(
            "SELECT 1 FROM participants WHERE participant_id = ?",
            (old,)).fetchone()
        has_new = conn.execute(
            "SELECT 1 FROM participants WHERE participant_id = ?",
            (new,)).fetchone()
    finally:
        conn.close()
    if not has_old:
        print(f"No participant {old}.")
        return
    if has_new:
        print(f"{new} is already a participant. Choose another code.")
        return
    made = backup(f"before-rename-{old}")

    changed = {}
    conn = connect()
    try:
        for table in TABLES:
            # retrieved_frames hangs off interactions by query_id and
            # has no participant column to change.
            if table == "retrieved_frames" or not _has_table(conn, table):
                continue
            cur = conn.execute(
                f"UPDATE {table} SET participant_id = ? "
                f"WHERE participant_id = ?", (new, old))
            changed[table] = cur.rowcount
        conn.commit()
    finally:
        conn.close()

    # The mirror too, or analyze_study.py rebuilding the database from it
    # would bring the old code back.
    renamed = 0
    if os.path.exists(JSONL_PATH):
        lines = []
        with open(JSONL_PATH, encoding="utf-8") as fh:
            for line in fh:
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    lines.append(line)
                    continue
                if event.get("participant") == old:
                    event["participant"] = new
                    line = json.dumps(event, ensure_ascii=False) + "\n"
                    renamed += 1
                lines.append(line)
        with open(JSONL_PATH, "w", encoding="utf-8") as fh:
            fh.writelines(lines)

    print(f"Renamed participant {old} to {new}.")
    for table, n in changed.items():
        print(f"  {table:<20}{n:>5} rows")
    print(f"  mirror{'':<14}{renamed:>5} events")
    if made:
        print("\nBacked up first to:")
        for path in made:
            print(f"  {path}")


def reset(confirmed):
    if not have_data():
        print("Nothing recorded yet.")
        return
    if not confirmed:
        print("This removes every participant, answer, rating and playback.")
        print("A backup is written first, but re-run with --yes to confirm:")
        print("\n    python study_data.py --reset --yes\n")
        return
    made = backup("before-reset")
    for path in (DB_PATH, JSONL_PATH,
                 DB_PATH + "-wal", DB_PATH + "-shm",
                 os.path.join(LOG_DIR, "study_data.csv"),
                 os.path.join(LOG_DIR, "study_data.xlsx")):
        if os.path.exists(path):
            os.remove(path)
    print("Study data cleared. The next session starts from empty.")
    if made:
        print("\nBacked up first to:")
        for path in made:
            print(f"  {path}")


# ── Entry point ──────────────────────────────────────────────────

def main():
    setup_console()
    ap = argparse.ArgumentParser(
        description="Inspect and clear the user study data.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)
    ap.add_argument("--show", nargs="?", const="__all__", metavar="CODE",
                    help="print every answer, or just one participant's")
    ap.add_argument("--delete", metavar="CODE",
                    help="remove one participant from both files")
    ap.add_argument("--rename", nargs=2, metavar=("OLD", "NEW"),
                    help="give one participant a new code in both files")
    ap.add_argument("--reset", action="store_true",
                    help="remove every participant from both files")
    ap.add_argument("--backup", action="store_true",
                    help="write a timestamped copy and change nothing")
    ap.add_argument("--yes", action="store_true",
                    help="confirm --reset")
    ap.add_argument("--pilot", action="store_true",
                    help="work on the pilot study's files in study_logs/pilot")
    args = ap.parse_args()

    if args.pilot:
        global DB_PATH, JSONL_PATH, BACKUP_DIR
        DB_PATH = os.path.join(PILOT_DIR, "study.db")
        JSONL_PATH = os.path.join(PILOT_DIR, "study_events.jsonl")
        BACKUP_DIR = os.path.join(PILOT_DIR, "backups")
        print("PILOT STUDY data in", PILOT_DIR)
        # The pilot is finished and kept for its own analysis; a single
        # participant can still be deleted on request, but not all at once.
        if args.reset:
            print("--reset is not allowed on the pilot study's data.")
            return

    if args.backup:
        made = backup("manual")
        if made:
            print("Backed up to:")
            for path in made:
                print(f"  {path}")
        else:
            print("Nothing recorded yet.")
        return
    if args.delete:
        delete_participant(args.delete)
        return
    if args.rename:
        rename_participant(*args.rename)
        return
    if args.reset:
        reset(args.yes)
        return
    if args.show:
        show(None if args.show == "__all__" else args.show)
        return
    summary()


if __name__ == "__main__":
    main()
