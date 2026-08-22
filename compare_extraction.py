"""compare_extraction.py - Put two extraction runs of the same video side by side.

Produces the before and after table for the evaluation chapter. Point it at
two folders holding a ``frame_metadata.json`` each and it reports what
changed: how many frames were kept, what triggered them, and how much
redundancy survived.

Run:
    python compare_extraction.py BEFORE_DIR AFTER_DIR
    python compare_extraction.py --auto        compare every backup against
                                               its current folder

``--auto`` pairs anything under ``demo_data/_backups/`` with the folder of
the same name under ``demo_data/<category>/``, which is the layout produced
by moving a folder aside before re-processing it.

The redundancy figures are the point of the exercise, so they are measured
two ways, because the two have independent causes and independent fixes:

    visually near identical   two frames a viewer would call the same
                              picture, which is an extraction fault
    temporally crowded        two frames close enough in time that showing
                              both tells the viewer nothing, whether or not
                              they look alike, which is a display fault

A run can improve one and not the other, and reporting a single redundancy
number would hide which.
"""

import argparse
import json
import os
import sys
from collections import Counter

CROWDED_SEC = 10.0     # matches MIN_DISPLAY_SEPARATION_SEC in rag/retriever.py
NEAR_DUP_BITS = 10     # matches DISPLAY_DEDUP_HAMMING


def setup_console():
    """Windows consoles default to cp1252 and cannot print the rule lines."""
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError):
        pass


def rule(title):
    print(f"\n{title}")
    print("─" * max(58, len(title)))


def load(folder):
    path = os.path.join(folder, "frame_metadata.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def trigger_counts(frames):
    """How many frames each kind of trigger was responsible for."""
    counts = Counter()
    for m in frames:
        reason = (m.get("save_reason") or "").split(" ")[0].split("+")[0]
        counts[reason or "unknown"] += 1
    return counts


def sampling_density(frames):
    """Frames kept per minute of video, and the median gap between them.

    Counting consecutive pairs closer than some threshold looks like the
    obvious redundancy measure and is in fact degenerate: the extractor
    forces a save every max_interval seconds, so essentially every
    consecutive pair is close by construction and the count is just the
    number of frames again. Density says the same thing honestly.
    """
    times = sorted(float(m.get("timestamp_sec", 0.0)) for m in frames)
    if len(times) < 2:
        return 0.0, 0.0
    span_min = (times[-1] - times[0]) / 60.0
    gaps = sorted(b - a for a, b in zip(times, times[1:]))
    median_gap = gaps[len(gaps) // 2]
    return (len(times) / span_min if span_min else 0.0), median_gap


def near_duplicate_pairs(frames, bits=NEAR_DUP_BITS):
    """Consecutive frames whose stored hashes are within ``bits``.

    Only consecutive pairs, not all pairs, because the question is whether
    the run left adjacent redundancy behind, and an all-pairs count on a few
    hundred frames says more about repeated scenery than about the rule.
    """
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from processors.frame_extractor import ImprovedFrameExtractor as X
    except Exception:
        return None
    hashes = [m.get("phash") for m in frames]
    total = 0
    for a, b in zip(hashes, hashes[1:]):
        if not a or not b:
            continue
        if X.hamming_distance(X.hex_to_phash(a), X.hex_to_phash(b)) <= bits:
            total += 1
    return total


def delta(before, after, lower_is_better=True):
    if before == after:
        return "unchanged"
    change = after - before
    pct = 100 * change / before if before else 0
    arrow = "↓" if change < 0 else "↑"
    size = abs(change)
    # Floats reach here from the density figures, where full precision is
    # binary noise rather than information.
    shown = f"{size:.1f}" if isinstance(size, float) else f"{size}"
    good = (change < 0) == lower_is_better
    return f"{arrow} {shown} ({abs(pct):.0f}%){'' if good else '  ← worse'}"


def compare(before_dir, after_dir):
    before = load(before_dir)
    after = load(after_dir)
    if before is None:
        print(f"No frame_metadata.json in {before_dir}")
        return
    if after is None:
        print(f"No frame_metadata.json in {after_dir}")
        return

    rule(os.path.basename(after_dir.rstrip("/\\")))

    rows = [("Frames kept", len(before), len(after), True)]

    nd_before, nd_after = near_duplicate_pairs(before), near_duplicate_pairs(after)
    if nd_before is not None:
        rows.append((f"Adjacent pairs within {NEAR_DUP_BITS} hash bits",
                     nd_before, nd_after, True))

    print(f"{'':<38}{'before':>8}{'after':>8}   change")
    for label, b, a, lower_better in rows:
        print(f"{label:<38}{b:>8}{a:>8}   {delta(b, a, lower_better)}")

    # Reported as a share, not a count. Keeping fewer frames necessarily
    # keeps fewer frames carrying text, so the raw count always falls and
    # reads as a loss when it is nothing of the kind. The share says
    # whether the frames that survived are still the informative ones.
    def text_share(frames):
        return 100 * sum(1 for m in frames if m.get("has_text")) / len(frames)
    tsb, tsa = text_share(before), text_share(after)
    print(f"{'Share of frames carrying text':<38}{tsb:>7.0f}%{tsa:>7.0f}%"
          f"   {tsa - tsb:+.0f} points")

    db, gb = sampling_density(before)
    da, ga = sampling_density(after)
    print(f"{'Frames kept per minute of video':<38}{db:>8.1f}{da:>8.1f}"
          f"   {delta(round(db, 1), round(da, 1))}")
    print(f"{'Median gap between frames (s)':<38}{gb:>8.2f}{ga:>8.2f}")

    # No verdict on the trigger mix. A shift from one trigger to another is
    # a change in which signal did the work, not a win or a loss, and
    # labelling it either way would be editorialising over the data.
    tb, ta = trigger_counts(before), trigger_counts(after)
    print(f"\n{'What triggered the save':<38}{'before':>8}{'after':>8}")
    for reason in sorted(set(tb) | set(ta), key=lambda r: -(tb[r] + ta[r]))[:6]:
        print(f"  {reason:<36}{tb[reason]:>8}{ta[reason]:>8}")


def auto_pairs():
    base = "demo_data"
    backups = os.path.join(base, "_backups")
    if not os.path.isdir(backups):
        return []
    found = []
    for name in sorted(os.listdir(backups)):
        before_dir = os.path.join(backups, name)
        if not os.path.isdir(before_dir):
            continue
        for category in sorted(os.listdir(base)):
            if category.startswith(("_", ".")):
                continue
            after_dir = os.path.join(base, category, name)
            if os.path.isdir(after_dir):
                found.append((before_dir, after_dir))
                break
        else:
            print(f"note: {name} has a backup but no current folder, "
                  f"so it has not been re-processed yet")
    return found


def main():
    setup_console()
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("before", nargs="?", help="folder holding the earlier run")
    ap.add_argument("after", nargs="?", help="folder holding the later run")
    ap.add_argument("--auto", action="store_true",
                    help="compare every backup against its current folder")
    args = ap.parse_args()

    if args.auto:
        pairs = auto_pairs()
        if not pairs:
            print("Nothing to compare. Move a folder into demo_data/_backups/ "
                  "and re-run prepare_demo.py first.")
            return
        for before_dir, after_dir in pairs:
            compare(before_dir, after_dir)
        print()
        return

    if not args.before or not args.after:
        ap.error("give two folders, or use --auto")
    compare(args.before, args.after)
    print()


if __name__ == "__main__":
    main()
