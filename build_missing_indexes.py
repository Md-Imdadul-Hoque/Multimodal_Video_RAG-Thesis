"""Build the vector index only for videos that are missing one.

reindex.py rebuilds every index in the corpus, which is right when the
embedder changes and wasteful when six videos out of fifty failed to
index. It also walks demo_data/_backups/, which is the previous
extraction kept for the thesis comparison and must not be touched.

This one leaves every working index alone, skips anything under a folder
beginning with an underscore, and refuses to touch a video whose frames
are missing, since indexing images that are not there produces another
video that looks finished and is not.

Run without --apply to see what it would do.
"""
import argparse
import glob
import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# The indexer reports its failures through st.error and st.warning. A mock
# that silently drops those turns a real error into the bare word FAILED,
# which is how four videos failed for an unknown reason on the first run.
_mock = types.ModuleType("streamlit")
for _attr in ["info", "success", "text", "markdown",
              "write", "caption", "progress", "empty", "spinner"]:
    setattr(_mock, _attr, lambda *a, **k: None)
for _attr in ["error", "warning"]:
    setattr(_mock, _attr, lambda *a, **k: print("      " + " ".join(str(x) for x in a), flush=True))
_mock.sidebar = _mock
_mock.session_state = {}
sys.modules["streamlit"] = _mock

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo_data")


def survey():
    rows = []
    for mf in sorted(glob.glob(os.path.join(BASE, "*", "*", "frame_metadata.json"))):
        d = os.path.dirname(mf)
        cat = os.path.basename(os.path.dirname(d))
        if cat.startswith(("_", ".")):
            continue
        idx = os.path.join(d, "index_store")
        has_idx = os.path.isdir(idx) and bool(os.listdir(idx))
        fdir = os.path.join(d, "frames")
        n_disk = len([f for f in os.listdir(fdir)
                      if f.lower().endswith(".png")]) if os.path.isdir(fdir) else 0
        import json
        n_meta = len(json.load(open(mf, encoding="utf-8")))
        rows.append((cat, os.path.basename(d), d, has_idx, n_meta, n_disk))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    rows = survey()
    todo = [r for r in rows if not r[3] and r[5] >= r[4] > 0]
    skip_broken = [r for r in rows if r[5] < r[4]]

    print(f"{len(rows)} videos, {sum(1 for r in rows if r[3])} already indexed\n")
    if skip_broken:
        print("SKIPPED, frames missing so re-extraction is the only fix:")
        for c, n, _, _, m, d in skip_broken:
            print(f"   {c[:20]:22}{n[:42]:44}{d}/{m} frames on disk")
        print()
    print("WILL INDEX:")
    calls = 0
    for c, n, _, _, m, d in todo:
        print(f"   {c[:20]:22}{n[:42]:44}{m} frames")
        calls += m * 2
    print(f"\n{len(todo)} video(s), roughly {calls} embedding calls")

    if not args.apply:
        print("\nDry run. Pass --apply to build them.")
        return 0

    from dotenv import load_dotenv
    load_dotenv()
    from rag.embeddings import setup_embedding_model
    from rag.indexer import create_multimodal_index
    from demo_manager import load_demo_data

    provider, _ = setup_embedding_model()
    print(f"\nEmbedding provider: {provider}\n")

    # A video is hundreds of embedding calls in a burst, which exhausts the
    # per-minute budget and gets everything after it rejected until the
    # window resets. That is how the first run indexed one video and failed
    # the next four, each of which then succeeded when run on its own.
    # Waiting between videos and retrying is the whole fix.
    import time
    ok, failed = 0, []
    for i, (c, n, d, _, m, _dsk) in enumerate(todo, 1):
        print(f"[{i}/{len(todo)}] {n[:56]}  ({m} frames)", flush=True)
        fm, vm, trans = load_demo_data(d)
        for attempt in range(1, 4):
            idx, _ = create_multimodal_index(
                fm, trans, vector_store_type="chroma", persist_dir=d,
                transcription_segments=vm.get("transcription_segments", []),
            )
            if idx:
                print("    indexed", flush=True)
                ok += 1
                break
            if attempt < 3:
                wait = 60 * attempt
                print(f"    attempt {attempt} failed, waiting {wait}s",
                      flush=True)
                time.sleep(wait)
        else:
            print("    FAILED after 3 attempts", flush=True)
            failed.append(n)
        if i < len(todo):
            print("    pausing 30s so the next video starts with a fresh "
                  "rate budget", flush=True)
            time.sleep(30)
    print(f"\n{ok}/{len(todo)} indexed")
    for bad in failed:
        print(f"   still failing: {bad}")
    return 0 if ok == len(todo) else 1


if __name__ == "__main__":
    raise SystemExit(main())
