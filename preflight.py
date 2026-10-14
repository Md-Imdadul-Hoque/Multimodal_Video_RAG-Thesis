"""preflight.py — run this before a study session, not five minutes before.

The checklist used to point at `study_data.py` for this, which reports how
many rows are in the study database and says nothing about whether the
system can answer a question. And the sidebar's green tick only ever meant
"a key string exists in .env", which stays green when the key is expired,
out of quota, or the network is down.

A session does not use the GPU. Extraction does. What a session needs is the
two paid APIs, a complete corpus, an empty database, and somewhere to write.
Those are what this checks, and it checks the APIs by calling them.

Run:

    python preflight.py
    python preflight.py --skip-api     # no network, corpus and disk only

Exit code is 0 when everything passed, 1 when anything failed, so it can gate
a script if you ever want it to.
"""

import argparse
import glob
import io
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# reconfigure rather than rewrap. Building a new TextIOWrapper around
# sys.stdout.buffer orphans the previous wrapper, and when that one is
# collected it closes the buffer underneath the new one, so the second
# module in a process to do this kills stdout for both. reconfigure
# mutates in place and is safe to call any number of times.
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from dotenv import load_dotenv
load_dotenv()

OK, WARN, FAIL = "PASS", "WARN", "FAIL"
_results = []


def check(name, state, detail=""):
    _results.append((name, state, detail))
    mark = {OK: "  ok  ", WARN: " warn ", FAIL: " FAIL "}[state]
    print("[%s] %-34s %s" % (mark, name, detail), flush=True)


def check_corpus():
    """Fifteen videos, each indexed, each carrying its five questions."""
    from demo_manager import scan_demo_videos
    catalog = scan_demo_videos()
    videos = [v for vs in catalog.values() for v in vs]
    if not videos:
        check("corpus", FAIL, "no videos found under demo_data/")
        return

    broken = []
    for v in videos:
        why = []
        if not v.get("has_index"):
            why.append("no index")
        if len(v.get("sample_questions") or []) != 5:
            why.append("%d questions" % len(v.get("sample_questions") or []))
        if not v.get("video_file"):
            why.append("no video file")
        if not v.get("frame_count"):
            why.append("no frames")
        if why:
            broken.append("%s (%s)" % (v["name"][:34], ", ".join(why)))

    if broken:
        check("corpus", FAIL, "%d of %d incomplete" % (len(broken), len(videos)))
        for b in broken:
            print("          %s" % b)
    else:
        check("corpus", OK, "%d videos, %d categories, all indexed with 5 questions"
              % (len(videos), len(catalog)))


def check_database():
    """The schema is present, and no earlier session is still in it."""
    import types
    if "streamlit" not in sys.modules:
        _m = types.ModuleType("streamlit")
        for a in ["info", "success", "warning", "error", "text",
                  "markdown", "write", "caption"]:
            setattr(_m, a, lambda *x, **k: None)
        _m.session_state = {}
        sys.modules["streamlit"] = _m
    from utils import study_db

    try:
        conn = study_db.connect()
    except Exception as e:
        check("database", FAIL, "cannot open: %s" % e)
        return
    try:
        if conn.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            check("database", FAIL, "integrity check failed, restore a backup")
            return
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        rows = conn.execute("SELECT count(*) FROM interactions").fetchone()[0]
        people = [r[0] for r in conn.execute(
            "SELECT DISTINCT participant_id FROM interactions")]
    finally:
        conn.close()

    if rows:
        check("database", WARN,
              "schema v%d, %d answer(s) already stored from %s"
              % (version, rows, ", ".join(p or "?" for p in people)))
        # Once the study has begun these are participants, and a reset
        # would delete every one of them. It used to be suggested here.
        print("          Expected once the study has begun: do NOT reset.")
        print("          Before participant P01, remove test codes one by")
        print("          one:  python study_data.py --delete CODE")
    else:
        check("database", OK, "schema v%d, empty and ready" % version)


def check_disk():
    free_gb = shutil.disk_usage(os.path.abspath(".")).free / 1e9
    if free_gb < 2:
        check("disk space", FAIL, "%.1f GB free" % free_gb)
    elif free_gb < 10:
        check("disk space", WARN, "%.1f GB free" % free_gb)
    else:
        check("disk space", OK, "%.1f GB free" % free_gb)


def check_embedding_api():
    """Embed one string. This is the call every question depends on first."""
    key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not key:
        check("embedding API", FAIL, "no GOOGLE_API_KEY in .env")
        return
    try:
        from rag.embeddings import setup_embedding_model
        from llama_index.core import Settings
        provider, _ = setup_embedding_model()
        start = time.time()
        vec = Settings.embed_model.get_text_embedding("preflight check")
        took = time.time() - start
        if not vec:
            check("embedding API", FAIL, "%s returned nothing" % provider)
        else:
            check("embedding API", OK, "%s answered in %.1fs, %d dimensions"
                  % (provider, took, len(vec)))
    except Exception as e:
        check("embedding API", FAIL, "%s: %s" % (type(e).__name__, str(e)[:90]))


def check_generation_api():
    """One real completion against the model the study will run on."""
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        check("generation API", FAIL, "no OPENAI_API_KEY in .env")
        return
    model = os.getenv("STUDY_MODEL", "gpt-5.4")
    try:
        from openai import OpenAI
        start = time.time()
        resp = OpenAI(api_key=key).chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Reply with the word ready."}],
            max_completion_tokens=16,
        )
        took = time.time() - start
        text = (resp.choices[0].message.content or "").strip()
        if not text:
            check("generation API", WARN, "%s answered but returned no text" % model)
        else:
            check("generation API", OK, "%s answered in %.1fs" % (model, took))
    except Exception as e:
        check("generation API", FAIL, "%s: %s" % (type(e).__name__, str(e)[:90]))


def check_backups_untouched():
    """The previous extraction is still where it belongs and is not in use."""
    backups = glob.glob("demo_data/_backups/*/demo_metadata.json")
    if not backups:
        check("previous extraction", WARN,
              "demo_data/_backups/ is missing, so compare_extraction.py "
              "cannot rebuild the before and after tables")
    else:
        check("previous extraction", OK,
              "%d videos archived, ignored by the app" % len(backups))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-api", action="store_true",
                    help="skip the two live API calls")
    args = ap.parse_args()

    print("=" * 72)
    print("Pre-session check")
    print("=" * 72)

    check_corpus()
    check_database()
    check_disk()
    check_backups_untouched()
    if args.skip_api:
        check("APIs", WARN, "skipped with --skip-api")
    else:
        check_embedding_api()
        check_generation_api()

    failed = [n for n, s, _ in _results if s == FAIL]
    warned = [n for n, s, _ in _results if s == WARN]
    print("=" * 72)
    if failed:
        print("NOT READY. Fix first: %s" % ", ".join(failed))
        return 1
    if warned:
        print("Ready, with warnings: %s" % ", ".join(warned))
        return 0
    print("Ready. Start the app and leave it on the login page.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
