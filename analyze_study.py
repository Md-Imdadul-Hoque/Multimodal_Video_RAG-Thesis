"""analyze_study.py - Turn the user study event log into tables.

Reads study_logs/study_events.jsonl, joins ratings and playback clicks onto
their answers by query_id, and prints the summaries the evaluation chapter
needs. Also writes study_logs/study_data.csv, one row per answer, which
opens directly in Excel or SPSS.

Run:  python analyze_study.py
      python analyze_study.py --log some/other/log.jsonl

No third-party dependency is required. pandas is used only if present, to
add a spreadsheet export with several sheets.
"""

import argparse
import csv
import json
import os
import statistics
from collections import defaultdict

DEFAULT_LOG = os.path.join("study_logs", "study_events.jsonl")


def load_events(path):
    """Read the log, skipping any line that is not valid JSON."""
    events, broken = [], 0
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                broken += 1
    if broken:
        print(f"note: skipped {broken} unreadable line(s)\n")
    return events


def build_rows(events):
    """One row per answer, with its rating and playback count attached."""
    answers, ratings, plays = {}, {}, defaultdict(int)

    for ev in events:
        kind = ev.get("event")
        qid = ev.get("query_id")
        if not qid:
            continue
        if kind == "answer":
            answers[qid] = ev
        elif kind == "rating":
            ratings[qid] = ev          # a later rating supersedes an earlier one
        elif kind == "play_moment":
            plays[qid] += 1

    rows = []
    for qid, a in answers.items():
        r = ratings.get(qid)
        rows.append({
            "query_id": qid,
            "participant": a.get("participant", ""),
            "condition": a.get("condition", ""),
            "category": a.get("category", ""),
            "video": a.get("video", ""),
            "question": a.get("question", ""),
            "n_frames": a.get("n_frames", 0),
            "abstained": a.get("abstained", False),
            "latency_s": a.get("latency_s", 0.0),
            "rating": r.get("rating") if r else "",
            "scale_max": r.get("scale_max") if r else "",
            "play_clicks": plays.get(qid, 0),
            "ts": a.get("ts", ""),
        })
    rows.sort(key=lambda x: (x["participant"], x["ts"]))
    return rows


def _mean(values):
    return round(statistics.mean(values), 2) if values else None


def _describe(values):
    """Mean, median and range, or None when there is nothing to describe."""
    if not values:
        return None
    return {
        "n": len(values),
        "mean": round(statistics.mean(values), 2),
        "median": round(statistics.median(values), 2),
        "min": min(values),
        "max": max(values),
    }


def report(rows):
    if not rows:
        print("No answers logged yet.")
        return

    rated = [r for r in rows if r["rating"] != ""]

    anonymous = [r for r in rows if r["participant"] in ("", "anonymous")]
    if anonymous:
        print("!" * 62)
        print(f"WARNING  {len(anonymous)} of {len(rows)} answers have no participant code")
        print("         and are stored as 'anonymous'. They cannot be attributed")
        print("         to a person. Set the code in the sidebar, or open the app")
        print("         as ?pid=P01, before the next session.")
        print("!" * 62)
        print()

    print("=" * 62)
    print("OVERALL")
    print("=" * 62)
    print(f"  answers logged      {len(rows)}")
    print(f"  answers rated       {len(rated)}  "
          f"({100 * len(rated) / len(rows):.0f}% of answers)")
    print(f"  participants        {len({r['participant'] for r in rows})}")
    stats = _describe([r["rating"] for r in rated])
    if stats:
        print(f"  rating              mean {stats['mean']}, median "
              f"{stats['median']}, range {stats['min']} to {stats['max']}")
    lat = _describe([r["latency_s"] for r in rows])
    if lat:
        print(f"  response time       mean {lat['mean']}s, median "
              f"{lat['median']}s, max {lat['max']}s")

    # ── Per category, which is what links the study to RQ1 ──
    print()
    print("=" * 62)
    print("BY VIDEO CATEGORY")
    print("=" * 62)
    print(f"  {'category':26} {'answers':>7} {'rated':>6} {'mean':>6} "
          f"{'frames':>7} {'plays':>6}")
    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["category"] or "(none)"].append(r)
    for cat in sorted(by_cat):
        rs = by_cat[cat]
        cat_rated = [x["rating"] for x in rs if x["rating"] != ""]
        print(f"  {cat[:26]:26} {len(rs):>7} {len(cat_rated):>6} "
              f"{str(_mean(cat_rated) or '-'):>6} "
              f"{_mean([x['n_frames'] for x in rs]):>7} "
              f"{sum(x['play_clicks'] for x in rs):>6}")

    # ── Abstention, the behaviour with the least evidence so far ──
    print()
    print("=" * 62)
    print("ABSTENTION")
    print("=" * 62)
    declined = [r for r in rows if r["abstained"]]
    answered = [r for r in rows if not r["abstained"]]
    print(f"  declined to show frames   {len(declined)} of {len(rows)}")
    d_rated = [r["rating"] for r in declined if r["rating"] != ""]
    a_rated = [r["rating"] for r in answered if r["rating"] != ""]
    print(f"  mean rating when declined {_mean(d_rated) or '-'}  (n={len(d_rated)})")
    print(f"  mean rating otherwise     {_mean(a_rated) or '-'}  (n={len(a_rated)})")
    print("  Compare these two with a Wilcoxon signed rank test only if the")
    print("  same participants appear in both groups. Otherwise report")
    print("  descriptively, since the sample is small.")

    # ── Playback, evidence for the temporal grounding claim ──
    print()
    print("=" * 62)
    print("MOMENT PLAYBACK")
    print("=" * 62)
    used = [r for r in rows if r["play_clicks"] > 0]
    print(f"  answers where playback was used  {len(used)} of {len(rows)} "
          f"({100 * len(used) / len(rows):.0f}%)")
    print(f"  total playback clicks            {sum(r['play_clicks'] for r in rows)}")

    # ── Per participant, for the SUS table ──
    print()
    print("=" * 62)
    print("BY PARTICIPANT")
    print("=" * 62)
    print(f"  {'participant':14} {'answers':>7} {'rated':>6} {'mean':>6} {'plays':>6}")
    by_p = defaultdict(list)
    for r in rows:
        by_p[r["participant"]].append(r)
    for p in sorted(by_p):
        rs = by_p[p]
        p_rated = [x["rating"] for x in rs if x["rating"] != ""]
        print(f"  {p[:14]:14} {len(rs):>7} {len(p_rated):>6} "
              f"{str(_mean(p_rated) or '-'):>6} "
              f"{sum(x['play_clicks'] for x in rs):>6}")


def write_csv(rows, path):
    if not rows:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nwrote {path}  ({len(rows)} rows)")


def write_excel(rows, path):
    """Optional spreadsheet with a per-category sheet. Needs pandas."""
    try:
        import pandas as pd
    except ImportError:
        return
    df = pd.DataFrame(rows)
    numeric = pd.to_numeric(df["rating"], errors="coerce")
    df["rating_num"] = numeric
    try:
        with pd.ExcelWriter(path) as writer:
            df.to_excel(writer, sheet_name="answers", index=False)
            df.groupby("category").agg(
                answers=("query_id", "count"),
                mean_rating=("rating_num", "mean"),
                mean_frames=("n_frames", "mean"),
                play_clicks=("play_clicks", "sum"),
            ).to_excel(writer, sheet_name="by_category")
            df.groupby("participant").agg(
                answers=("query_id", "count"),
                mean_rating=("rating_num", "mean"),
                play_clicks=("play_clicks", "sum"),
            ).to_excel(writer, sheet_name="by_participant")
        print(f"wrote {path}")
    except Exception as exc:
        print(f"note: spreadsheet export skipped ({exc})")


def main():
    ap = argparse.ArgumentParser(description="Summarise the user study log.")
    ap.add_argument("--log", default=DEFAULT_LOG, help="path to the .jsonl log")
    args = ap.parse_args()

    if not os.path.exists(args.log):
        print(f"No log found at {args.log}.")
        print("Run a few queries in the app first; the log is created on the "
              "first answer.")
        return 1

    events = load_events(args.log)
    rows = build_rows(events)
    report(rows)
    write_csv(rows, os.path.join("study_logs", "study_data.csv"))
    write_excel(rows, os.path.join("study_logs", "study_data.xlsx"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
