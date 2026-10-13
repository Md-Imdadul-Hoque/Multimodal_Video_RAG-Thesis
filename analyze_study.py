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
# The pilot study's own files, moved out of the main study's before
# participant P01 so the two are never mixed. Analysed with --pilot.
PILOT_DB = os.path.join("study_logs", "pilot", "study.db")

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
    # The replay writes to the main study's database, so it is only ever
    # used to rebuild that one. A missing pilot database is reported, not
    # rebuilt into the main study.
    if os.path.normpath(db_path) != os.path.normpath(DEFAULT_DB):
        return None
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
        # A database written before category feedback existed has no such
        # view until the app opens it once, so its absence means none yet.
        has_catfb = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE name='v_category_feedback'"
        ).fetchone()
        catfb = ([dict(r) for r in conn.execute(
            "SELECT * FROM v_category_feedback ORDER BY participant, position")]
            if has_catfb else [])
    finally:
        conn.close()
    return rows, people, background, post, plays, frames, catfb


# ── Small helpers ────────────────────────────────────────────────

def mean(values):
    values = [v for v in values if v is not None]
    return statistics.mean(values) if values else None


def fmt(value, nd=2):
    return "—" if value is None else f"{value:.{nd}f}"


def msd(values, nd=2):
    """Mean and standard deviation as "4.20 (0.75)", the form a table uses.

    The supervisor asked for the spread beside every mean (8 October 2026):
    a group split between people who liked the system and people who did
    not gives a middling mean, and only the spread shows the split. The
    sample standard deviation, so one value gives the mean alone.
    """
    values = [v for v in values if v is not None]
    if not values:
        return "—"
    if len(values) == 1:
        return f"{values[0]:.{nd}f}"
    return f"{statistics.mean(values):.{nd}f} ({statistics.stdev(values):.{nd}f})"


def spread(values, lo=1, hi=5):
    """How many gave each answer, as "1:0 2:1 3:4 4:9 5:6".

    The text form of the dot plots on the dashboard. Two peaks with a gap
    between them is a split group, whatever the mean says.
    """
    counts = defaultdict(int)
    for v in values:
        if v is not None:
            counts[int(v)] += 1
    return " ".join(f"{k}:{counts.get(k, 0)}" for k in range(lo, hi + 1))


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


TLX_KEYS = ["tlx_mental", "tlx_performance", "tlx_effort", "tlx_frustration"]
TRUST_KEYS = ["trust_useful", "trust_plausible", "trust_trustworthy",
              "trust_accurate"]
UEQ_PRAGMATIC = ["ueq_01", "ueq_02", "ueq_03", "ueq_04"]
UEQ_HEDONIC = ["ueq_05", "ueq_06", "ueq_07", "ueq_08"]
FINAL_KEYS = ["bi_future", "final_comments"]


def closing_scores(answers: dict):
    """(raw TLX, trust, UEQ-S pragmatic, UEQ-S hedonic, use again).

    Each is None if its items are incomplete. Raw TLX is the mean of the
    four subscales, 0 to 100, where higher is more workload on all four
    (Hart 2006). Trust is the complete UEQ+ scale Trustworthiness of
    Content (Schrepp and Thomaschewski 2019) and the two UEQ-S scores are
    the first and last four pairs (Schrepp, Hinderks and Thomaschewski
    2017): each position 1 to 7 minus four, averaged, -3 to +3. Use again
    is the one agreement statement on the last page, 1 to 5.
    """
    def mean_of(keys, shift=0):
        try:
            return mean([int(answers[k]) - shift for k in keys])
        except (KeyError, ValueError, TypeError):
            return None
    return (mean_of(TLX_KEYS), mean_of(TRUST_KEYS, shift=4),
            mean_of(UEQ_PRAGMATIC, shift=4), mean_of(UEQ_HEDONIC, shift=4),
            mean_of(["bi_future"]))


def report_post_study(post, rows=None):
    rule("Closing questionnaire")
    if not post:
        print("None recorded.")
        return
    by_person = defaultdict(dict)
    for a in post:
        by_person[a["participant_id"]][a["question_key"]] = a["answer"]

    scores = [(who, closing_scores(a)) for who, a in by_person.items()]
    print(f"{len(by_person)} participant(s) answered")
    print(f"   {'':<10}{'raw TLX':>9}{'trust':>8}{'pragm.':>8}"
          f"{'hedon.':>8}{'again':>7}")

    def cell(v, form, width):
        return f"{'—' if v is None else format(v, form):>{width}}"

    for who, (tlx, trust, prag, hed, again) in scores:
        print(f"   {who:<10}{cell(tlx, '.1f', 9)}{cell(trust, '+.2f', 8)}"
              f"{cell(prag, '+.2f', 8)}{cell(hed, '+.2f', 8)}"
              f"{cell(again, '.0f', 7)}")

    print()
    for i, (name, scale) in enumerate((
            ("Raw TLX", "0 to 100, higher is more workload"),
            ("Trust", "-3 to +3, UEQ+ Trustworthiness of Content"),
            ("Pragm.", "-3 to +3, UEQ-S pragmatic quality"),
            ("Hedon.", "-3 to +3, UEQ-S hedonic quality"),
            ("Again", "1 to 5, would like to use it in the future"))):
        vals = [sc[i] for _, sc in scores if sc[i] is not None]
        if not vals:
            continue
        sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
        print(f"   {name:<8}mean {fmt(mean(vals), 2):>6}  sd {fmt(sd, 2):>5}  "
              f"n {len(vals)}  ({scale})")

    # Each subscale and pair on its own as well, because a workload of 40
    # made of low effort and high frustration is a different finding from
    # one made of the reverse. With about twenty participants the interval
    # around each mean is wide, so these are positions, not verdicts.
    print()
    for key in TLX_KEYS + UEQ_PRAGMATIC + UEQ_HEDONIC + TRUST_KEYS:
        vals = [int(a[key]) for a in by_person.values()
                if str(a.get(key, "")).lstrip("-").isdigit()]
        if vals:
            sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
            print(f"   {key:<18}mean {fmt(mean(vals), 1):>6}  "
                  f"sd {fmt(sd, 1):>5}  n {len(vals)}")
    again = [int(a["bi_future"]) for a in by_person.values()
             if str(a.get("bi_future", "")).isdigit()]
    if again:
        print(f"   {'bi_future':<18}answers {spread(again)}")

    # The performance line runs the other way to the other three, a known
    # source of misread answers (Taylor 2026). A participant whose answers
    # were rated well but who marked success near "Not successful", or the
    # reverse, is listed, not corrected.
    own = defaultdict(list)
    for r in rows or []:
        for col in ("rating_correctness", "rating_helpfulness"):
            if r.get(col) is not None:
                own[r["participant_id"]].append(r[col])
    odd = []
    for who, a in by_person.items():
        perf = a.get("tlx_performance")
        if not str(perf or "").isdigit() or not own.get(who):
            continue
        rating, perf = mean(own[who]), int(perf)
        if (rating >= 4 and perf >= 70) or (rating <= 2 and perf <= 30):
            odd.append((who, rating, perf))
    if odd:
        print()
        print("   Possibly reversed success answers (0 is Very successful):")
        for who, rating, perf in odd:
            print(f"   [{who}] answers rated {rating:.1f} of 5, success at "
                  f"{perf} of 100")

    comments = [(who, a["final_comments"].strip())
                for who, a in by_person.items()
                if (a.get("final_comments") or "").strip()]
    if comments:
        print("\n   Final questions and observations:")
        for who, text in comments:
            print(f"   [{who}] {text}")

    old = ({a["question_key"] for a in post} - set(TLX_KEYS)
           - set(TRUST_KEYS) - set(UEQ_PRAGMATIC) - set(UEQ_HEDONIC)
           - set(FINAL_KEYS))
    if old:
        print(f"\n   {len(old)} item key(s) from an earlier version of this "
              f"page are stored but not scored.")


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
              f"n {len(values)}   answers {spread(values)}")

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
    print("  Ratings are mean (SD), 1 to 5.")
    print(f"{'Category':<22}{'n':>4}{'Corr':>13}{'Trust':>13}{'Help':>13}"
          f"{'Abst':>7}{'Play':>7}")
    for cat in sorted(groups):
        g = groups[cat]
        abst = 100 * sum(1 for r in g if r["abstained"]) / len(g)
        play = 100 * sum(1 for r in g if (r["play_count"] or 0) > 0) / len(g)
        print(f"{cat[:21]:<22}{len(g):>4}"
              f"{msd([r['rating_correctness'] for r in g]):>13}"
              f"{msd([r['rating_trust'] for r in g]):>13}"
              f"{msd([r['rating_helpfulness'] for r in g]):>13}"
              f"{abst:>6.0f}%{play:>6.0f}%")


# Worded the same in every category: the answers were right, the frames
# led to the right place, would rely on the system for this kind of video,
# and would use it to find a specific part or piece of information in a
# video. Use was added in October 2026, so earlier windows have none.
CATFB_ITEMS = [
    ("cat_correct", "Correct"),
    ("cat_find", "Find"),
    ("cat_rely", "Rely"),
    ("cat_use", "Use"),
]


def report_category_feedback(catfb, rows):
    """The questionnaire asked on leaving each category, per category.

    Next to it, the mean per answer correctness for the same participant
    and category. cat_correct is a judgement of the whole category and the
    per answer rating is a judgement of one answer at a time; how far the
    two sit apart is reported rather than assumed to be zero.
    """
    rule("Category feedback (1 to 5 agreement, asked on leaving a category)")
    if not catfb:
        print("None yet.")
        return
    groups = defaultdict(list)
    for f in catfb:
        groups[f["category"] or "unknown"].append(f)
    print("  Each statement is mean (SD), 1 to 5.")
    header = "".join(f"{label:>13}" for _, label in CATFB_ITEMS)
    print(f"{'Category':<22}{'n':>3}{header}")
    for cat in sorted(groups):
        g = groups[cat]
        cells = "".join(f"{msd([f.get(k) for f in g]):>13}"
                        for k, _ in CATFB_ITEMS)
        print(f"{cat[:21]:<22}{len(g):>3}{cells}")
    print()
    for k, label in CATFB_ITEMS:
        vals = [f.get(k) for f in catfb if f.get(k) is not None]
        if vals:
            print(f"  {label:<8}all windows {msd(vals):>12}   "
                  f"answers {spread(vals)}")
    per_answer = defaultdict(list)
    for r in rows:
        if r.get("rating_correctness") is not None:
            per_answer[(r["participant_id"], r["category"])].append(
                r["rating_correctness"])
    gaps = []
    for f in catfb:
        answers = per_answer.get((f["participant"], f["category"]))
        if answers and f.get("cat_correct") is not None:
            gaps.append(f["cat_correct"] - mean(answers))
    if gaps:
        print(f"\n  Whole category correctness minus mean per answer "
              f"correctness: {fmt(mean(gaps))} (n {len(gaps)})")

    brief = [f for f in catfb if (f.get("n_answers") or 0) < 3]
    if brief:
        print(f"\n  {len(brief)} row(s) come from a category with fewer than "
              f"three answers,\n  a warm up or a short visit. Check them "
              f"against the assignment table.")

    for key, title in (("cat_positive", "What worked well"),
                       ("cat_negative", "What did not work well")):
        said = [(f["participant"], f["category"], f[key])
                for f in catfb if (f.get(key) or "").strip()]
        if said:
            print(f"\n  {title}:")
            for who, cat, text in said:
                print(f"   [{who}, {cat}] {text}")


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
        print(f"  helpfulness when abstaining, mean (SD) : "
              f"{msd([r['rating_helpfulness'] for r in abst])}")
        print(f"  helpfulness when showing, mean (SD)    : "
              f"{msd([r['rating_helpfulness'] for r in shown])}")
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

    # Asked only when two or more frames were shown. Blank on answers rated
    # before the question existed, which are left out rather than counted
    # as No.
    judged = [r for r in rows if (r.get("n_frames") or 0) >= 2
              and r.get("rating_duplicates")]
    if judged:
        n = sum(1 for r in judged if r["rating_duplicates"] == "Yes")
        print(f"\n  Duplicates reported on {n} of {len(judged)} answers "
              f"with two or more frames ({100 * n / len(judged):.0f}%).")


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
    "rating_frames", "rating_duplicates",
    "play_count", "provider", "model", "asked_at",
]


def write_csv(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS,
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_spreadsheet(rows, people, background, post, frames, path,
                      catfb=None):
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
            if catfb:
                # Already one row per participant and category, which is the
                # long format a repeated measures analysis wants.
                pd.DataFrame(catfb).to_excel(
                    writer, sheet_name="category_feedback", index=False)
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
    ap.add_argument("--pilot", action="store_true",
                    help="analyse the pilot study (study_logs/pilot) instead "
                         "of the main study")
    ap.add_argument("--exclude-dev", action="store_true",
                    help="drop the `dev` participant before reporting")
    args = ap.parse_args()
    if args.pilot:
        args.db = PILOT_DB

    db_path = ensure_db(args.db)
    if not db_path:
        print(f"No study data found. Expected {args.db} or {DEFAULT_LOG}.")
        print("Run a session first, then this script.")
        return

    rows, people, background, post, plays, frames, catfb = load(db_path)
    if args.exclude_dev:
        catfb = [f for f in catfb if f["participant"] != "dev"]
        rows = [r for r in rows if r["participant_id"] != "dev"]
        people = [p for p in people if p["participant_id"] != "dev"]
        background = [b for b in background if b["participant_id"] != "dev"]
        post = [b for b in post if b["participant_id"] != "dev"]
        plays = [p for p in plays if p["participant_id"] != "dev"]
        frames = [f for f in frames if f["participant"] != "dev"]

    if not rows:
        print(f"{db_path} holds no answers yet.")
        return

    print(f"{'PILOT STUDY' if args.pilot else 'MAIN STUDY'} data from "
          f"{db_path}")
    print(f"{len(people)} participant(s), {len(rows)} answer(s), "
          f"{len(plays)} playback click(s)")

    report_participants(people, rows)
    report_background(background)
    report_post_study(post, rows)
    report_ratings(rows)
    report_by_category(rows)
    report_category_feedback(catfb, rows)
    report_abstention(rows)
    report_frame_rating(rows)
    report_playback(rows, plays)
    report_latency(rows)

    out_dir = os.path.dirname(db_path) or "."
    csv_path = write_csv(rows, os.path.join(out_dir, "study_data.csv"))
    rule("Files written")
    print(f"  {csv_path}")
    xlsx = write_spreadsheet(rows, people, background, post, frames,
                             os.path.join(out_dir, "study_data.xlsx"),
                             catfb=catfb)
    if xlsx:
        print(f"  {xlsx}")
    else:
        print("  (install pandas and openpyxl for the spreadsheet export)")


if __name__ == "__main__":
    main()
