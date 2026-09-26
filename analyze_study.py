"""analyze_study.py - Turn the user study database into tables.

Reads study_logs/study.db and prints the summaries the evaluation chapter
needs: the three per-answer ratings overall and per category, abstention
behaviour, playback usage, a per-participant breakdown, and the background
questionnaire. Also writes study_logs/study_data.csv, one row per answer,
which opens directly in Excel, R or SPSS.

Run:  python analyze_study.py
      python analyze_study.py --db some/other/study.db

If the database is missing but the JSON Lines mirror is not, the mirror is
replayed into a fresh database first, so a machine that only has the log
file still produces the same tables.

No third-party dependency is required. pandas is used only if present, to
add a spreadsheet export with one sheet per table.
"""

import argparse
import csv
import json
import os
import sqlite3
import statistics
import sys
from collections import defaultdict

DEFAULT_DB = os.path.join("study_logs", "study.db")
DEFAULT_LOG = os.path.join("study_logs", "study_events.jsonl")

RATING_COLUMNS = [
    ("rating_correctness", "Correctness"),
    ("rating_trust", "Trust"),
    ("rating_helpfulness", "Helpfulness"),
]


# ── Loading ──────────────────────────────────────────────────────

def ensure_db(db_path):
    """Return a usable database path, rebuilding from the mirror if needed."""
    if os.path.exists(db_path):
        return db_path
    if os.path.exists(DEFAULT_LOG):
        print(f"No database at {db_path}. Replaying {DEFAULT_LOG} into it.\n")
        from utils import study_logger
        stats = study_logger.migrate_jsonl(DEFAULT_LOG)
        print("  " + ", ".join(f"{k} {v}" for k, v in stats.items()) + "\n")
        return db_path if os.path.exists(db_path) else None
    return None


def load(db_path):
    """Read every table into plain dicts."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        rows = [dict(r) for r in conn.execute(
            "SELECT * FROM interactions ORDER BY asked_at")]
        people = [dict(r) for r in conn.execute(
            "SELECT * FROM participants ORDER BY started_at")]
        background = [dict(r) for r in conn.execute(
            "SELECT * FROM background_answers")]
        post = [dict(r) for r in conn.execute(
            "SELECT * FROM post_study_answers ORDER BY id")]
        plays = [dict(r) for r in conn.execute("SELECT * FROM playbacks")]
        frames = [dict(r) for r in conn.execute(
            "SELECT * FROM v_frames")]
    finally:
        conn.close()
    return rows, people, background, post, plays, frames


# ── Small helpers ────────────────────────────────────────────────

def mean(values):
    values = [v for v in values if v is not None]
    return statistics.mean(values) if values else None


def fmt(value, nd=2):
    return "—" if value is None else f"{value:.{nd}f}"


def setup_console():
    """Print reliably on a Windows console.

    Windows defaults stdout to cp1252, which cannot encode the rule lines
    or the em dashes used in these tables, and the script dies on its first
    heading. Reconfiguring to UTF-8 with a replacement fallback means the
    tables print everywhere instead.
    """
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError):
        pass


def rule(title):
    print(f"\n{title}")
    print("─" * max(48, len(title)))


# ── Reports ──────────────────────────────────────────────────────

def report_participants(people, rows):
    rule("Participants")
    if not people:
        print("None recorded.")
        return
    asked = defaultdict(int)
    for r in rows:
        asked[r["participant_id"]] += 1

    print(f"{'Code':<10}{'Age':>4}  {'Condition':<10}{'Asked':>6}"
          f"  {'Gender':<22}{'Finished':<10}")
    for p in people:
        print(f"{p['participant_id']:<10}"
              f"{p['age'] if p['age'] is not None else '—':>4}  "
              f"{(p['condition'] or ''):<10}"
              f"{asked.get(p['participant_id'], 0):>6}  "
              f"{(p['gender'] or '')[:20]:<22}"
              f"{'yes' if p['finished_at'] else 'no':<10}")

    ages = [p["age"] for p in people if p["age"] is not None]
    if ages:
        print(f"\nAge: mean {fmt(mean(ages), 1)}, "
              f"range {min(ages)} to {max(ages)}")

    dev = [p["participant_id"] for p in people if p["participant_id"] == "dev"]
    if dev:
        print("\n⚠  A `dev` participant is present. Those are development "
              "sessions.\n   Exclude them before reporting anything.")


def _print_distribution(answers):
    """Answer counts per question, in the order the questions were asked."""
    by_question = {}
    text = {}
    for a in answers:
        by_question.setdefault(a["question_key"], defaultdict(int))
        by_question[a["question_key"]][a["answer"]] += 1
        text[a["question_key"]] = a["question_text"]
    for key, counts in by_question.items():
        print(f"\n{text.get(key, key)}")
        total = sum(counts.values())
        for answer, n in sorted(counts.items(), key=lambda kv: -kv[1]):
            share = 100 * n / total if total else 0
            print(f"   {str(answer)[:60]:<62}{n:>3}  ({share:.0f}%)")


def report_background(background):
    rule("Background questionnaire")
    if not background:
        print("None recorded.")
        return
    _print_distribution(background)


SUS_KEYS = [f"sus_{i:02d}" for i in range(1, 11)]


def sus_score(answers: dict):
    """Brooke's (1996) scoring: 0 to 100, or None until all ten are in.

    Odd items are worded positively and score answer minus one; even items
    are worded negatively and score five minus answer. The sum of the ten
    contributions, each 0 to 4, is multiplied by 2.5.
    """
    try:
        values = [int(answers[k]) for k in SUS_KEYS]
    except (KeyError, ValueError, TypeError):
        return None
    total = sum((v - 1) if i % 2 == 0 else (5 - v) for i, v in enumerate(values))
    return 2.5 * total


def report_post_study(post):
    rule("Closing questionnaire")
    if not post:
        print("None recorded.")
        return
    by_person = defaultdict(dict)
    for a in post:
        by_person[a["participant_id"]][a["question_key"]] = a["answer"]

    scores = [(who, sus_score(a)) for who, a in by_person.items()]
    scored = [sc for _, sc in scores if sc is not None]
    print(f"{len(by_person)} participant(s) answered, {len(scored)} with a "
          f"complete SUS")
    for who, sc in scores:
        print(f"   {who:<10}SUS {'incomplete' if sc is None else f'{sc:.1f}'}")
    if scored:
        sd = statistics.stdev(scored) if len(scored) > 1 else 0.0
        print(f"\n   SUS mean {fmt(mean(scored), 1)}  sd {fmt(sd, 1)}  "
              f"n {len(scored)}")
        # About 68 to 70 is the mean across large pools of studies: 70 in
        # the 2,324 questionnaires Bangor, Kortum and Miller (2008)
        # collected, 68 in the roughly 500 studies Sauro (2011) pooled.
        # With twenty-one participants the interval around the mean is
        # wide, so the number is a position rather than a verdict.
        print("   reference: about 68 to 70 is the average across large "
              "pools of studies (Bangor et al. 2008; Sauro 2011)")

    # Everything that is not a SUS item, as a distribution. The free text
    # answers appear one per line, since counting them is meaningless.
    rest = [a for a in post if a["question_key"] not in SUS_KEYS
            and not a["question_key"].startswith("open_")]
    if rest:
        _print_distribution(rest)
    free = [a for a in post if a["question_key"].startswith("open_")
            and (a["answer"] or "").strip()]
    for a in free:
        print(f"\n{a['question_text']}")
        print(f"   [{a['participant_id']}] {a['answer'].strip()}")


def report_ratings(rows):
    rule("Ratings overall")
    rated = [r for r in rows if r["rating_helpfulness"] is not None]
    print(f"{len(rows)} answers, {len(rated)} rated "
          f"({100 * len(rated) / len(rows):.0f}%)" if rows else "No answers.")
    if not rated:
        return
    print()
    for col, label in RATING_COLUMNS:
        values = [r[col] for r in rated if r[col] is not None]
        if not values:
            continue
        sd = statistics.stdev(values) if len(values) > 1 else 0.0
        print(f"  {label:<14}mean {fmt(mean(values))}  "
              f"sd {fmt(sd)}  median {fmt(statistics.median(values), 1)}  "
              f"n {len(values)}")

    # Correctness and trust are the pair worth watching. A large gap means
    # participants believe the answer and still do not trust the system,
    # which is a finding about the evidence display rather than the answer.
    c = mean([r["rating_correctness"] for r in rated])
    t = mean([r["rating_trust"] for r in rated])
    if c is not None and t is not None:
        print(f"\n  Correctness minus trust: {fmt(c - t)}")


def report_by_category(rows):
    rule("Ratings by video category")
    groups = defaultdict(list)
    for r in rows:
        groups[r["category"] or "unknown"].append(r)
    if not groups:
        print("No answers.")
        return
    print(f"{'Category':<22}{'n':>4}{'Corr':>7}{'Trust':>7}{'Help':>7}"
          f"{'Abst':>7}{'Play':>7}")
    for cat in sorted(groups):
        g = groups[cat]
        abst = 100 * sum(1 for r in g if r["abstained"]) / len(g)
        play = 100 * sum(1 for r in g if (r["play_count"] or 0) > 0) / len(g)
        print(f"{cat[:21]:<22}{len(g):>4}"
              f"{fmt(mean([r['rating_correctness'] for r in g])):>7}"
              f"{fmt(mean([r['rating_trust'] for r in g])):>7}"
              f"{fmt(mean([r['rating_helpfulness'] for r in g])):>7}"
              f"{abst:>6.0f}%{play:>6.0f}%")


def report_abstention(rows):
    rule("Abstention")
    if not rows:
        print("No answers.")
        return
    abst = [r for r in rows if r["abstained"]]
    shown = [r for r in rows if not r["abstained"]]
    print(f"Withheld frames on {len(abst)} of {len(rows)} answers "
          f"({100 * len(abst) / len(rows):.0f}%)")
    if abst and shown:
        print(f"  mean helpfulness when abstaining : "
              f"{fmt(mean([r['rating_helpfulness'] for r in abst]))}")
        print(f"  mean helpfulness when showing    : "
              f"{fmt(mean([r['rating_helpfulness'] for r in shown]))}")
        print("\n  A question the video cannot answer should still score "
              "well here.\n  A low score means the refusal was worded badly, "
              "or was wrong.")
    if shown:
        counts = defaultdict(int)
        for r in shown:
            counts[r["n_frames"]] += 1
        spread = ", ".join(f"{n} frame{'s' if n != 1 else ''}: {c}"
                           for n, c in sorted(counts.items()))
        print(f"\n  Frames shown when not abstaining: {spread}")


def report_frame_rating(rows):
    """Whether the frames shown were the right ones, as participants saw it.

    Counted rather than averaged. The three answers are named states, not
    points on a scale, and a mean of "partly correct" would be a number
    nobody gave.

    Answers where the system abstained are excluded, not counted as No.
    There was no frame to judge and the question was never put, so a null
    means "not asked" and treating it as a failure would make retrieval
    look worse the better the abstention works.
    """
    rule("Were the retrieved frames right?")
    asked = [r for r in rows if r.get("rating_frames")]
    if not asked:
        print("Not rated yet.")
        return
    counts = defaultdict(int)
    for r in asked:
        counts[r["rating_frames"]] += 1
    total = len(asked)
    for label in ("Yes", "Partly correct", "No"):
        n = counts.get(label, 0)
        print(f"   {label:<16} {n:>3}  ({100 * n / total:.0f}%)")
    other = {k: v for k, v in counts.items()
             if k not in ("Yes", "Partly correct", "No")}
    for label, n in other.items():
        print(f"   {label:<16} {n:>3}  ({100 * n / total:.0f}%)")
    print()
    print(f"  Asked on {total} of {len(rows)} answers. The rest abstained, "
          f"so there was no frame to judge.")


def report_playback(rows, plays):
    rule("Playback")
    if not rows:
        print("No answers.")
        return
    used = sum(1 for r in rows if (r["play_count"] or 0) > 0)
    print(f"Played a moment on {used} of {len(rows)} answers "
          f"({100 * used / len(rows):.0f}%), {len(plays)} clicks in total")
    if plays:
        by_source = defaultdict(int)
        for p in plays:
            by_source[p["source"] or "unknown"] += 1
        for source, n in sorted(by_source.items(), key=lambda kv: -kv[1]):
            print(f"   {source:<20}{n:>4}")


def report_latency(rows):
    rule("Response time")
    values = [r["latency_s"] for r in rows if r["latency_s"] is not None]
    if not values:
        print("Not recorded.")
        return
    values.sort()
    p95 = values[max(0, int(0.95 * len(values)) - 1)]
    print(f"mean {fmt(mean(values), 1)}s  median "
          f"{fmt(statistics.median(values), 1)}s  "
          f"95th percentile {fmt(p95, 1)}s  slowest {fmt(values[-1], 1)}s")


# ── Export ───────────────────────────────────────────────────────

CSV_COLUMNS = [
    "query_id", "participant_id", "condition", "video", "category",
    "question", "answer", "n_frames", "abstained", "latency_s",
    "rating_correctness", "rating_trust", "rating_helpfulness",
    "play_count", "provider", "model", "asked_at",
]


def write_csv(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS,
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_spreadsheet(rows, people, background, post, frames, path):
    """One sheet per table, if pandas and an Excel writer are installed."""
    try:
        import pandas as pd
    except ImportError:
        return None
    try:
        with pd.ExcelWriter(path) as writer:
            pd.DataFrame(rows)[CSV_COLUMNS].to_excel(
                writer, sheet_name="answers", index=False)
            if people:
                pd.DataFrame(people).to_excel(
                    writer, sheet_name="participants", index=False)
            if background:
                # Wide format, one row per participant, is what a statistics
                # package expects for questionnaire items.
                pd.DataFrame(background).pivot(
                    index="participant_id", columns="question_key",
                    values="answer").reset_index().to_excel(
                    writer, sheet_name="background", index=False)
            if post:
                pd.DataFrame(post).pivot(
                    index="participant_id", columns="question_key",
                    values="answer").reset_index().to_excel(
                    writer, sheet_name="closing", index=False)
            if frames:
                pd.DataFrame(frames).to_excel(
                    writer, sheet_name="frames_shown", index=False)
        return path
    except Exception:
        return None


# ── Entry point ──────────────────────────────────────────────────

def main():
    setup_console()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", default=DEFAULT_DB,
                    help="path to the study database")
    ap.add_argument("--exclude-dev", action="store_true",
                    help="drop the `dev` participant before reporting")
    args = ap.parse_args()

    db_path = ensure_db(args.db)
    if not db_path:
        print(f"No study data found. Expected {args.db} or {DEFAULT_LOG}.")
        print("Run a session first, then this script.")
        return

    rows, people, background, post, plays, frames = load(db_path)
    if args.exclude_dev:
        rows = [r for r in rows if r["participant_id"] != "dev"]
        people = [p for p in people if p["participant_id"] != "dev"]
        background = [b for b in background if b["participant_id"] != "dev"]
        post = [b for b in post if b["participant_id"] != "dev"]
        plays = [p for p in plays if p["participant_id"] != "dev"]
        frames = [f for f in frames if f["participant"] != "dev"]

    if not rows:
        print(f"{db_path} holds no answers yet.")
        return

    print(f"Study data from {db_path}")
    print(f"{len(people)} participant(s), {len(rows)} answer(s), "
          f"{len(plays)} playback click(s)")

    report_participants(people, rows)
    report_background(background)
    report_post_study(post)
    report_ratings(rows)
    report_by_category(rows)
    report_abstention(rows)
    report_frame_rating(rows)
    report_playback(rows, plays)
    report_latency(rows)

    out_dir = os.path.dirname(db_path) or "."
    csv_path = write_csv(rows, os.path.join(out_dir, "study_data.csv"))
    rule("Files written")
    print(f"  {csv_path}")
    xlsx = write_spreadsheet(rows, people, background, post, frames,
                             os.path.join(out_dir, "study_data.xlsx"))
    if xlsx:
        print(f"  {xlsx}")
    else:
        print("  (install pandas and openpyxl for the spreadsheet export)")


if __name__ == "__main__":
    main()
