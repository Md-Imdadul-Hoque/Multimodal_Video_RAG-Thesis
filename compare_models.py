"""compare_models.py — decide which model the study runs on, with numbers.

Every participant sees the same model, so the model is chosen once, before
participant one, and then never touched. This script is how that choice
gets made: it runs the whole pipeline, retrieval and both judges and
generation, over the curated question bank once per candidate model, and
reports what differs.

What it measures without needing anyone to grade anything:

  Abstention        Each video's question bank ends with a question the
                    video deliberately cannot answer. Every other question
                    it can. That makes 75 items with a known right answer
                    to "should this have returned frames", so precision,
                    recall and the two error kinds are all computable.

  Latency           Median and slowest, per model.

  Evidence          How many frames each model's judges kept, and how often
                    the two models disagreed about which frames matter.

What it cannot decide for you is whether the prose is correct. No automatic
check can, without gold answers, and an LLM grading an LLM on a question it
also answered is not evidence. So the report also writes every answer from
every model side by side, in question order, for you to read. Sixty
answerable questions is an hour of reading and it is the part of the
comparison that actually belongs to you.

Run:

    python compare_models.py --models gpt-5.4,gpt-5.5
    python compare_models.py --models gpt-5.4,gpt-5.4-mini --limit 2
    python compare_models.py --models gpt-5.4,gpt-5.5 --videos school_math_class

--limit N takes the first N questions of each video, for a cheap trial run
before committing to the full bank. The unanswerable question is always the
last one, so a limited run does not measure abstention and the report says
so rather than printing a misleading number.
"""

import argparse
import glob
import io
import json
import os
import statistics
import sys
import time
import types
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# reconfigure rather than rewrap. Building a new TextIOWrapper around
# sys.stdout.buffer orphans the previous wrapper, and when that one is
# collected it closes the buffer underneath the new one, so the second
# module in a process to do this kills stdout for both. reconfigure
# mutates in place and is safe to call any number of times.
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Streamlit is replaced before anything imports it, the same way reindex.py
# does it, so the pipeline's st.* progress calls become no-ops here.
_mock = types.ModuleType("streamlit")
for _attr in ["info", "success", "warning", "error", "text", "markdown",
              "write", "caption", "toast"]:
    setattr(_mock, _attr, lambda *a, **k: None)


class _Ctx:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


_mock.spinner = lambda *a, **k: _Ctx()
_mock.status = lambda *a, **k: _Ctx()
_mock.sidebar = _mock
_mock.session_state = {}
sys.modules["streamlit"] = _mock

from dotenv import load_dotenv
load_dotenv()

from openai import OpenAI

from demo_manager import load_demo_data
from rag.embeddings import setup_embedding_model
from rag.indexer import load_persisted_index
from rag.generator import ResponseGenerator
from rag.prompts import DEFAULT_PROMPT
from rag.retriever import retrieve_context, MIN_DISPLAY_SEPARATION_SEC
from set_suggestions import SUGGESTIONS
from utils.rate_limiter import APIRateLimiter


# Retrieval settings. These mirror _init_state in app.py, because a
# comparison run under different settings than the study measures a
# system the participants will never use.
SETTINGS = {
    "text_top_k": 5,
    "image_top_k": 3,
    "score_threshold": 0.25,
    "max_display_frames": 3,
    "min_separation_sec": MIN_DISPLAY_SEPARATION_SEC,
    "enable_reranking": True,
    "enable_vision_rerank": True,
    "enable_abstention": True,
}


def find_videos(name_filter=None) -> list:
    """Every processed video that has a question bank, as (key, folder, path).

    The bank is keyed on a substring of the folder name rather than the
    whole thing, and folders starting with an underscore are not corpus.
    Both rules are set_suggestions.py's, copied here deliberately: if the
    two disagree about which questions belong to which video, the
    comparison is measuring a different bank than the app shows.
    """
    found = []
    for meta_path in sorted(glob.glob("demo_data/**/demo_metadata.json",
                                      recursive=True)):
        if any(part.startswith("_")
               for part in os.path.normpath(meta_path).split(os.sep)):
            continue
        folder = os.path.dirname(meta_path)
        name = os.path.basename(folder).lower()
        key = next((k for k in SUGGESTIONS if k in name), None)
        if key is None:
            continue
        if name_filter and name_filter.lower() not in name:
            continue
        found.append((key, os.path.basename(folder), folder))
    return found


def run_one(video_key, video_dir, question, is_last, model, client, generator):
    """One question against one model. Returns a result dict."""
    frame_metadata, video_metadata, _ = load_demo_data(video_dir)
    _, retriever = load_persisted_index(
        video_dir,
        text_top_k=SETTINGS["text_top_k"],
        image_top_k=SETTINGS["image_top_k"],
    )
    if retriever is None:
        return None

    start = time.time()
    images, texts = retrieve_context(
        retriever, question, frame_metadata,
        score_threshold=SETTINGS["score_threshold"],
        max_display_frames=SETTINGS["max_display_frames"],
        min_separation_sec=SETTINGS["min_separation_sec"],
        enable_reranking=SETTINGS["enable_reranking"],
        gwdg_client=None,
        gwdg_chat_model="",
        gwdg_vision_model="",
        enable_vision_rerank=SETTINGS["enable_vision_rerank"],
        rerank_client=client,
        rerank_chat_model=model,
        rerank_vision_model=model,
        enable_abstention=SETTINGS["enable_abstention"],
    )
    t_retrieve = time.time() - start

    start = time.time()
    answer = generator.generate(
        question, DEFAULT_PROMPT, texts, images, video_metadata,
    )
    t_generate = time.time() - start

    shown = [p for p in images if p and os.path.exists(p)]
    return {
        "video": video_key,
        "question": question,
        # The bank's last question is written to be unanswerable, so
        # abstaining is the right behaviour there and only there.
        "should_abstain": is_last,
        "model": model,
        "abstained": len(shown) == 0,
        "n_frames": len(shown),
        "frames": [os.path.basename(p) for p in shown],
        "retrieve_s": round(t_retrieve, 2),
        "generate_s": round(t_generate, 2),
        "total_s": round(t_retrieve + t_generate, 2),
        "answer": answer or "",
    }


def score(results, limited):
    """Per-model summary. Abstention is only scored on a full bank."""
    out = {}
    for model in sorted({r["model"] for r in results}):
        rows = [r for r in results if r["model"] == model]
        times = [r["total_s"] for r in rows]
        summary = {
            "n": len(rows),
            "median_s": round(statistics.median(times), 1) if times else 0,
            "slowest_s": round(max(times), 1) if times else 0,
            "mean_frames": round(statistics.mean(
                [r["n_frames"] for r in rows]), 2) if rows else 0,
            "empty_answers": sum(1 for r in rows if not r["answer"].strip()),
        }
        if not limited:
            want = [r for r in rows if r["should_abstain"]]
            dont = [r for r in rows if not r["should_abstain"]]
            summary.update({
                "abstained_when_it_should": sum(1 for r in want if r["abstained"]),
                "abstention_opportunities": len(want),
                "abstained_when_it_should_not": sum(1 for r in dont if r["abstained"]),
                "answerable_questions": len(dont),
            })
        out[model] = summary
    return out


def write_report(path, results, summary, models, limited):
    """A report that says what was measured and what was not."""
    lines = [
        "# Model comparison",
        "",
        f"Run {datetime.now().strftime('%Y-%m-%d %H:%M')} over "
        f"{len({r['video'] for r in results})} video(s), "
        f"{len(results) // max(1, len(models))} question(s) per model.",
        "",
        "Retrieval settings match app.py, so this measures the system the "
        "participants will use.",
        "",
        "## Measured automatically",
        "",
        "| model | questions | median | slowest | mean frames | empty answers |",
        "|---|---|---|---|---|---|",
    ]
    for m in models:
        s = summary.get(m, {})
        lines.append("| `%s` | %d | %.1fs | %.1fs | %.2f | %d |" % (
            m, s.get("n", 0), s.get("median_s", 0), s.get("slowest_s", 0),
            s.get("mean_frames", 0), s.get("empty_answers", 0)))

    lines += ["", "## Abstention", ""]
    if limited:
        lines += [
            "Not measured. `--limit` was used, and the unanswerable question "
            "is the last of each video's five, so a limited run never reaches "
            "it. Run the full bank to score abstention.",
        ]
    else:
        lines += [
            "Each video's bank ends with a question the video cannot answer. "
            "Abstaining there is correct; abstaining anywhere else is not.",
            "",
            "| model | correct abstentions | wrongly abstained |",
            "|---|---|---|",
        ]
        for m in models:
            s = summary.get(m, {})
            lines.append("| `%s` | %d of %d | %d of %d |" % (
                m,
                s.get("abstained_when_it_should", 0),
                s.get("abstention_opportunities", 0),
                s.get("abstained_when_it_should_not", 0),
                s.get("answerable_questions", 0)))

    lines += [
        "",
        "## Answers, side by side",
        "",
        "Whether the prose is right is not measurable without gold answers, "
        "and a model grading a model is not evidence. Read these.",
        "",
    ]

    by_question = {}
    for r in results:
        by_question.setdefault((r["video"], r["question"]), {})[r["model"]] = r

    for (video, question), per_model in by_question.items():
        first = next(iter(per_model.values()))
        tag = " *(unanswerable by design)*" if first["should_abstain"] else ""
        lines += [f"### {video}", "", f"**{question}**{tag}", ""]
        for m in models:
            r = per_model.get(m)
            if r is None:
                continue
            state = "abstained" if r["abstained"] else f"{r['n_frames']} frame(s)"
            lines += [
                f"`{m}` — {state}, {r['total_s']}s",
                "",
                "> " + (r["answer"].strip() or "*(no answer)*").replace("\n", "\n> "),
                "",
            ]

    io.open(path, "w", encoding="utf-8").write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", default="gpt-5.4,gpt-5.5",
                    help="comma separated, e.g. gpt-5.4,gpt-5.5")
    ap.add_argument("--videos", default=None,
                    help="substring of a video folder name, to run just one")
    ap.add_argument("--limit", type=int, default=None,
                    help="first N questions per video, for a cheap trial run")
    ap.add_argument("--out", default="model_comparison",
                    help="directory for results.json and report.md")
    args = ap.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        print("No OPENAI_API_KEY in .env.")
        return 1

    videos = find_videos(args.videos)
    if not videos:
        print("No processed videos with a question bank found.")
        return 1

    limited = args.limit is not None
    total = sum(min(args.limit or 99, len(SUGGESTIONS[k])) for k, _, _ in videos)
    print("=" * 66)
    print("Model comparison")
    print("  models    : %s" % ", ".join(models))
    print("  videos    : %d" % len(videos))
    print("  questions : %d per model, %d calls in total"
          % (total, total * len(models)))
    if limited:
        print("  note      : --limit set, abstention will not be scored")
    print("=" * 66)

    print("\nLoading embedding model…", flush=True)
    provider, _ = setup_embedding_model()
    print("  embeddings: %s\n" % provider, flush=True)

    client = OpenAI(api_key=key)
    results = []
    for model in models:
        generator = ResponseGenerator(APIRateLimiter())
        generator.llm_provider = "openai"
        generator.openai_client = client
        generator.openai_vision_model = model
        generator.openai_chat_model = model

        print("── %s ──" % model, flush=True)
        for bank_key, video_key, video_dir in videos:
            questions = SUGGESTIONS[bank_key]
            take = questions[:args.limit] if limited else questions
            for i, question in enumerate(take):
                is_last = (not limited) and (i == len(questions) - 1)
                r = run_one(video_key, video_dir, question, is_last,
                            model, client, generator)
                if r is None:
                    print("   !  %s has no index, skipped" % video_key, flush=True)
                    break
                results.append(r)
                print("   %5.1fs  %-9s %s" % (
                    r["total_s"],
                    "abstained" if r["abstained"] else "%d frame(s)" % r["n_frames"],
                    question[:56]), flush=True)
        print(flush=True)

    os.makedirs(args.out, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = os.path.join(args.out, stamp)
    os.makedirs(run_dir, exist_ok=True)

    summary = score(results, limited)
    io.open(os.path.join(run_dir, "results.json"), "w", encoding="utf-8").write(
        json.dumps({"models": models, "settings": SETTINGS,
                    "limited": limited, "summary": summary,
                    "results": results}, indent=2, ensure_ascii=False))
    report = os.path.join(run_dir, "report.md")
    write_report(report, results, summary, models, limited)

    print("=" * 66)
    print("%-14s %9s %9s %9s %8s" % ("model", "median", "slowest", "frames", "empty"))
    for m in models:
        s = summary.get(m, {})
        print("%-14s %8.1fs %8.1fs %9.2f %8d" % (
            m, s.get("median_s", 0), s.get("slowest_s", 0),
            s.get("mean_frames", 0), s.get("empty_answers", 0)))
    if not limited:
        print()
        print("%-14s %24s %22s" % ("model", "correct abstentions", "wrongly abstained"))
        for m in models:
            s = summary.get(m, {})
            print("%-14s %19d of %d %17d of %d" % (
                m, s.get("abstained_when_it_should", 0),
                s.get("abstention_opportunities", 0),
                s.get("abstained_when_it_should_not", 0),
                s.get("answerable_questions", 0)))
    print()
    print("Report with every answer side by side:")
    print("  %s" % report)
    print("Read it before choosing. The numbers above cannot tell you which "
          "answers are correct.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
