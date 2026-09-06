"""
rag/retriever.py - Moment-based intelligent frame retrieval.

Each candidate is a "moment": frame + OCR text + nearby spoken
transcript (built in indexer.py::_build_documents). Retrieval pipeline:

  1. Vector similarity search (cosine) over moment text + frame images
  2. Score threshold filtering
  3. Text-moment matches DRIVE ranking, image hits act as supporting
     evidence (boost matching frames; image-only hits clear a higher bar)
  4. Keyword boost + keyword penalty (exact term matching)
  5. Text LLM re-ranking on OCR + spoken-window text (fast)
  6. Vision LLM re-ranking that LOOKS at frame images (deterministic)

Why moment-based: with the previous design, an audio-driven question
could match a transcript segment but display a visually similar frame
that had nothing to do with the spoken answer. Bundling the frame, its
OCR, and its ±8s of spoken context into one document makes the
embedding represent the *moment* — so a match returns the frame that
was on screen when that content appeared, not a visual lookalike.
"""

import json
import os
import re
from typing import List, Tuple

import streamlit as st
from llama_index.core.schema import ImageNode

from rag.image_payload import image_data_url

STOP_WORDS = {
    "the", "a", "an", "is", "are", "was", "were", "what", "how",
    "why", "when", "where", "explain", "describe", "from", "this",
    "that", "with", "for", "and", "or", "in", "on", "to", "of", "it",
    "about", "did", "does", "do", "can", "could", "would", "should",
    "has", "have", "had", "been", "being", "which", "who", "whom",
    "mentioned", "mention", "discussed", "discuss", "talked", "talk",
    "said", "say", "tell", "told", "show", "shown", "showed",
    "video", "frame", "slide", "speaker", "instructor", "professor",
    "explainer", "narrator", "teacher", "presenter",
}


# ═══════════════════════════════════════════════════════════════
# Retrieval abstention (out-of-scope questions)
# ═══════════════════════════════════════════════════════════════
# Vector search is RELATIVE: it always returns the nearest moments, even
# when the question is about something the video never covers ("what is
# deep learning?" on a talk about success). Showing those frames is noise
# — the answer text correctly says "not mentioned" while frames imply
# otherwise. So we let the re-rankers, which already score relevance
# 0-10, decide whether ANY frame is worth displaying.
#
# SAFETY DESIGN — abstention must never drop a genuinely relevant frame.
# The cost of the two errors is not symmetric. Missing an abstention shows a
# participant some frames and lets them judge; a wrong abstention refuses a
# question the video answers, which reads as the system being broken and
# also corrupts the measure in the other direction. So the rule is tuned to
# keep wrong abstentions at zero and take what correct ones it can.
#
# MEASURED on the 75 question bank, 60 answerable and 15 written to be
# unanswerable, one question per row, scores from the two judges:
#
#   text judge    answerable   minimum 7, median 10, never below 7
#                 unanswerable 13 of 15 at or below 3, then 5, 6, 7
#
#   vision judge  answerable   spread across the whole range, 1 to 10,
#                              with nine answerable questions at 3 or less
#                 unanswerable 0 to 9
#
# The text judge separates the two classes almost perfectly. The vision
# judge does not separate them at all: it gave 1 to "why does he say
# comparing yourself to a French child", which the video answers at length,
# and 9 to "how many calories are in one serving", which the video never
# mentions. Nothing about this decision can be inferred from it.
#
# That is why unanimity is gone. Requiring every judge to agree was meant to
# protect a purely visual question, low on text and high on vision, from
# being refused. No such question exists in the bank, every answerable one
# scores 7 or more on text, and in exchange the rule was letting four
# unanswerable questions through because vision happened to score them high.
#
#   every judge <= 3   the old rule       10 of 15 correct, 0 of 60 wrong
#   text <= 4          this rule          12 of 15 correct, 0 of 60 wrong
#   text <= 5                             13 of 15 correct, 0 of 60 wrong
#   text <= 6                             14 of 15 correct, 0 of 60 wrong
#
# Those are the captured scores replayed offline. Running the bank again
# for real with text <= 4 gave 13 of 15 and 0 of 60, one better than the
# replay predicted, which is the same wobble described below pointing the
# other way. Treat any single figure here as plus or minus one.
#
# Four, not five, and the reason is worth keeping. Five was tried first,
# because the answerable minimum is seven and two points looked like enough
# margin. Re-running the bank refused "which four astronauts appear in the
# name cards", which the video answers and which had scored 7 on text
# minutes earlier. The same question, the same model, the same seed, at
# least two points apart on two runs.
#
# So the judges are noisier than a two point margin absorbs, and the margin
# matters more than the extra question a higher threshold catches. Four
# leaves three points, and it is the only threshold that sits in an empty
# band: no question in the bank, answerable or not, scored 4 on text, so a
# small wobble does not cross it. It catches exactly as many as three does
# while sitting in the gap rather than on top of the unanswerable cluster.
#
# This is fitted to this bank and participants will phrase questions
# differently, so the margin is the point rather than the score. If a
# genuine question is ever refused during a session, this is the number to
# lower, and it is one line.
ABSTAIN_MAX_TEXT_RELEVANCE = 4


def _should_abstain(relevance_report: dict) -> bool:
    """True when the text judge found nothing in the video worth showing.

    Only the text judge decides, and only when it actually ran. No
    judgement means no abstention, so re-ranking being switched off or an
    LLM call failing leaves behaviour exactly as it was before the gate
    existed.
    """
    score = relevance_report.get("text")
    if score is None:
        return False
    return score <= ABSTAIN_MAX_TEXT_RELEVANCE


def _extract_keywords(text: str) -> list:
    """Extract meaningful keywords from text."""
    return [
        w.strip(".,!?\"'()[]{}:;")
        for w in text.lower().split()
        if len(w) > 2 and w.strip(".,!?\"'()[]{}:;") not in STOP_WORDS
    ]


# Fixed seed for every judging call. Sampling is what makes the same
# question return different frames on two runs, which would mean two study
# participants asking the same thing see different evidence. A seed is only
# best effort on the provider's side, so it is the first of three defences:
# this, the relative keep band in _keep_by_relative_score, and the
# per-session cache in _rerank_cache_get.
RERANK_SEED = 20261102

# Parameter sets tried in order, most controlled first.
#
# GWDG and gpt-4o accept temperature and max_tokens. OpenAI GPT-5.x and the
# o-series reject both and require max_completion_tokens, which is why the
# earlier version's temperature=0.1 was being silently discarded on retry
# and every judging call was running at the default temperature of 1.0, the
# loosest setting available. Dropping one parameter at a time keeps whatever
# control the provider does support instead of giving all of it up at once.
_COMPLETION_ATTEMPTS = [
    {"temperature": 0.0, "max_tokens": None, "seed": RERANK_SEED},
    {"temperature": 0.0, "max_tokens": None},
    {"max_completion_tokens": None, "seed": RERANK_SEED},
    {"max_completion_tokens": None},
]

_PARAM_ERROR_HINTS = (
    "max_tokens", "temperature", "max_completion_tokens", "seed",
    "unsupported", "unrecognized", "not supported",
)


def _safe_chat_completion(client, model, messages, max_out: int = 512) -> str:
    """Call chat.completions across GWDG and OpenAI, adapting to param quirks.

    Returns the response text (content, or reasoning_content if content is
    empty), or "" on failure.
    """
    if client is None:
        return ""

    resp = None
    last_error = None
    for attempt in _COMPLETION_ATTEMPTS:
        kwargs = {k: (max_out if v is None else v) for k, v in attempt.items()}
        try:
            resp = client.chat.completions.create(
                model=model, messages=messages, **kwargs,
            )
            break
        except Exception as e:
            last_error = e
            if not any(hint in str(e).lower() for hint in _PARAM_ERROR_HINTS):
                raise
    if resp is None:
        raise last_error

    msg = resp.choices[0].message
    return (getattr(msg, "content", None)
            or getattr(msg, "reasoning_content", "") or "").strip()


# ── Per-session memo for judging results ─────────────────────────

def _rerank_cache() -> dict:
    """Memo shared by both judges for the length of one session.

    Keyed on the judge, the model, the question and the exact candidate
    list, so any change to retrieval settings produces different candidates,
    a different key, and no chance of serving a stale result while tuning.

    Its purpose is not speed, although it does remove a call that measured
    19 to 32 seconds. It is the only one of the three defences that actually
    guarantees the property the study needs: a seed is best effort on the
    provider's side and a relative band only narrows the window in which a
    wobble matters, whereas a memo means asking the same question twice in
    one session cannot produce different evidence.

    Returns a throwaway dict outside Streamlit, so importing this module in
    a test or a script never touches session state.
    """
    try:
        return st.session_state.setdefault("_rerank_cache", {})
    except Exception:
        return {}


def _cache_key(judge: str, model: str, query: str, candidates: list) -> tuple:
    """Identity of one judging call.

    The candidate frame numbers go in, in order, because two questions that
    happen to retrieve the same frames still deserve their own judgement,
    and the same question over a re-tuned candidate list is a different call
    rather than a cache hit.
    """
    numbers = tuple(
        c[0] if isinstance(c, (tuple, list)) else c for c in candidates
    )
    return (judge, model or "", (query or "").strip().lower(), numbers)


# ── How many frames a judge's scores should keep ─────────────────
RERANK_KEEP_FLOOR = 5   # below this a frame is not evidence at all
RERANK_KEEP_GAP = 2     # keep everything within this of the best score


def _keep_by_relative_score(ranked: list, score_of) -> list:
    """Keep frames scoring close to the best, not those above a fixed bar.

    The rule this replaces was two absolute tiers: keep everything scoring 7
    or more, and if nothing did, fall back to everything scoring 5 or more.
    That puts a cliff exactly where judges are least consistent. One frame
    drifting from 7 to 6 between two runs of the same question empties the
    strict tier and hands over to the fallback, which can widen a single
    frame into three. That is the mechanism behind the same question
    returning two frames once and three the next time.

    Judging relevance is comparative, so the rule is comparative too. The
    band moves with the scores instead of sitting at a fixed point they
    drift across, and a wobble now has to change the GAP between two frames
    to change the outcome, rather than merely nudging one score across a
    line. Returns an empty list when nothing clears the floor, which leaves
    the caller free to fall back and the abstention gate free to fire.
    """
    if not ranked:
        return []
    best = max(score_of(item) for item in ranked)
    if best < RERANK_KEEP_FLOOR:
        return []
    cutoff = max(RERANK_KEEP_FLOOR, best - RERANK_KEEP_GAP)
    return [item for item in ranked if score_of(item) >= cutoff]


def retrieve_context(
    retriever_engine,
    query_str: str,
    frame_metadata: list,
    score_threshold: float = 0.25,
    max_display_frames: int = 5,
    enable_reranking: bool = True,
    gwdg_client=None,
    gwdg_chat_model: str = "llama-3.3-70b-instruct",
    gwdg_vision_model: str = "qwen3.6-35b-a3b",
    enable_vision_rerank: bool = True,
    rerank_client=None,
    rerank_chat_model: str = None,
    rerank_vision_model: str = None,
    enable_abstention: bool = True,
    min_separation_sec: float = None,
) -> Tuple[List[str], List[str]]:
    """Moment-based retrieval (Phase 2).

    Scoring policy:
      - TEXT moment hits drive ranking. Each match contributes its base
        similarity + keyword score for that frame_number.
      - IMAGE hits act as SUPPORTING evidence. They can boost an existing
        text-moment match for the same frame_number (× IMAGE_BOOST_WEIGHT)
        but they cannot win a slot on their own unless their score clears
        a higher bar (score_threshold + IMAGE_STANDALONE_MARGIN).

    This is the architectural fix for the news-headline-vs-iceberg case:
    a query that matches the spoken audio surfaces the frame that was on
    screen at that moment, not a visually similar but semantically
    unrelated frame.
    """
    if not retriever_engine:
        return [], []

    # Tunable weights for the text/image fusion. Kept here (not in config)
    # because they're tightly coupled to the moment-based logic in this file.
    IMAGE_BOOST_WEIGHT = 0.3       # how much an image hit boosts an existing text match
    IMAGE_STANDALONE_MARGIN = 0.10  # extra threshold an image-only hit must clear

    try:
        results = retriever_engine.retrieve(query_str)
        query_keywords = _extract_keywords(query_str)

        text_scored: dict = {}   # frame_number -> {score, text, path, source}
        image_scored: dict = {}  # frame_number -> {score, path}
        texts: list = []

        for node in results:
            score = node.score if hasattr(node, "score") and node.score is not None else 0.0
            if score < score_threshold:
                continue

            md = node.node.metadata if hasattr(node, "node") else {}
            fn = md.get("frame_number", -1)
            fp = md.get("file_path", "")

            if isinstance(node.node, ImageNode):
                # ── Image hit: store as supporting evidence ──
                if fn >= 0 and fp:
                    if fn not in image_scored or score > image_scored[fn]["score"]:
                        image_scored[fn] = {"score": score, "path": fp}
            else:
                # ── Text moment hit: primary signal ──
                text = node.text
                texts.append(text)

                # Resolve frame_number from metadata, or fall back to
                # parsing "Frame N" from the moment text (defensive).
                if fn < 0:
                    match = re.search(r"Frame (\d+)", text)
                    if match:
                        fn = int(match.group(1))

                if fn >= 0:
                    adjusted = score + _calculate_keyword_score(query_keywords, text)
                    if adjusted >= score_threshold:
                        # Resolve missing path from frame_metadata
                        if not fp:
                            for m in frame_metadata:
                                if m["frame_number"] == fn:
                                    fp = m["file_path"]
                                    break
                        existing = text_scored.get(fn)
                        if existing is None or adjusted > existing["score"]:
                            text_scored[fn] = {
                                "score": adjusted,
                                "text": text,
                                "path": fp,
                                "source": "moment",
                            }

        # ── Fuse text moments with image evidence ─────────────
        scored_frames: dict = {}

        # 1) Start with all text moments (these are the primary results)
        for fn, info in text_scored.items():
            scored_frames[fn] = dict(info)
            # Boost with image evidence if same frame had a visual hit
            if fn in image_scored:
                scored_frames[fn]["score"] += image_scored[fn]["score"] * IMAGE_BOOST_WEIGHT
                scored_frames[fn]["source"] = "moment+image"

        # 2) Image-only hits: only include if they clear the higher bar.
        # This keeps purely-visual queries working (e.g. "show a frame
        # with an iceberg") without letting image noise override text
        # answers (the BBC headline failure mode).
        higher_bar = score_threshold + IMAGE_STANDALONE_MARGIN
        for fn, info in image_scored.items():
            if fn in scored_frames:
                continue  # already fused above
            if info["score"] >= higher_bar:
                scored_frames[fn] = {
                    "score": info["score"] * 0.7,  # discount standalone image
                    "text": "",
                    "path": info["path"],
                    "source": "image_only",
                }

        # Resolve any missing file paths from frame_metadata
        for meta in frame_metadata:
            fn = meta["frame_number"]
            if fn in scored_frames and not scored_frames[fn]["path"]:
                scored_frames[fn]["path"] = meta["file_path"]

        # Sort by fused score
        sorted_frames = sorted(
            scored_frames.items(), key=lambda x: x[1]["score"], reverse=True,
        )

        # Choose which backend runs the rerank steps. When a rerank_client
        # is supplied (e.g. OpenAI), reranking runs there — far faster than
        # the free GWDG vision model and a stronger judge. Otherwise fall
        # back to the GWDG client/models (original behaviour).
        rr_client = rerank_client or gwdg_client
        rr_chat = rerank_chat_model or gwdg_chat_model
        rr_vision = rerank_vision_model or gwdg_vision_model

        # Relevance scores the re-rankers assign, used only by the
        # abstention gate below (see _should_abstain).
        relevance_report: dict = {}

        # Layer 4: Text LLM re-ranking (fast, looks only at OCR/audio text)
        if enable_reranking and sorted_frames and rr_client:
            sorted_frames = _rerank_frames_with_llm(
                query_str,
                sorted_frames[:max_display_frames * 3],
                frame_metadata,
                rr_client,
                rr_chat,
                relevance_report=relevance_report,
            )

        # Layer 5: Vision LLM re-ranking (slower, looks at the frame images)
        # Still useful in the moment-based world: when two moments have
        # similar text context but different visual subjects, vision can
        # break the tie correctly.
        if enable_vision_rerank and sorted_frames and rr_client and rr_vision:
            sorted_frames = _rerank_frames_with_vision(
                query_str,
                sorted_frames[:max_display_frames * 2],
                frame_metadata,
                rr_client,
                rr_vision,
                relevance_report=relevance_report,
            )

        # ── Abstention gate: show NO frames for out-of-scope questions ──
        # The moment texts are still returned, so the answer stays grounded
        # and can correctly state that the video does not cover the topic.
        if enable_abstention and _should_abstain(relevance_report):
            return [], texts

        # Top-N selection with visual de-duplication: even a perfect
        # extractor can leave near-identical frames in the store, so the
        # final pick greedily skips candidates that LOOK like an already
        # selected frame (pHash Hamming distance <= DISPLAY_DEDUP_HAMMING).
        # Resolved here rather than in the signature: the constant is
        # defined further down, with the selection logic it belongs to.
        top = _select_diverse_frames(
            sorted_frames, frame_metadata, max_display_frames,
            min_separation_sec=(MIN_DISPLAY_SEPARATION_SEC
                                if min_separation_sec is None
                                else min_separation_sec),
        )
        images = [f[1]["path"] for f in top if f[1]["path"] and os.path.exists(f[1]["path"])]

        return images, texts

    except Exception as e:
        st.error(f"Retrieval error: {e}")
        import traceback
        st.error(traceback.format_exc())
        return [], []


# ═══════════════════════════════════════════════════════════════
# Diversity selection (final display step)
# ═══════════════════════════════════════════════════════════════
# Two-tier visual duplicate test, mirroring extraction (Phase 3b):
#   Tier 1: pHash Hamming distance <= DISPLAY_DEDUP_HAMMING → duplicate.
#   Tier 2: foreground motion flips 18-30 of 64 pHash bits, so up to
#     DISPLAY_GRAY_HAMMING a frame still counts as a duplicate when its
#     colour histogram correlates >= DISPLAY_GRAY_HIST_CORREL AND the
#     OCR text agrees (motion changes neither; a different slide with
#     the same palette differs in text and is kept).
# Deliberately looser than extraction: at display time a false merge
# just promotes the next-best distinct frame, which is what we want.
DISPLAY_DEDUP_HAMMING = 10
DISPLAY_GRAY_HAMMING = 28
DISPLAY_GRAY_HIST_CORREL = 0.98

# Minimum gap between the moments of two frames shown together.
#
# The visual test above cannot catch every kind of redundancy. Measured on
# the Artemis re-entry sequence, three frames returned for one question sat
# at 361.4 s, 362.0 s and 362.3 s and were genuinely different pictures:
# colour histogram correlations of 0.04 and 0.09, where a true near
# duplicate measures around 0.90. The screen goes capsule, plasma flash,
# capsule inside one second, so no duplicate threshold can merge them
# without also merging real scene changes.
#
# They are still wrong to show together. A viewer reading three frames
# stamped 0:06:01 and 0:06:02 learns nothing from the second and third, and
# it was the complaint raised in review: two frames at 30 s and 32 s make no
# sense as separate evidence.
#
# So redundancy has two independent causes and needs two independent fixes.
# Visual redundancy belongs to extraction. Temporal redundancy belongs here,
# at display, and is simply a minimum separation. There is deliberately no
# fallback that relaxes the rule when it leaves only one frame: one distinct
# moment is a better answer than three views of the same second.
MIN_DISPLAY_SEPARATION_SEC = 10.0


def _word_overlap(text_a: str, text_b: str) -> float:
    """Jaccard word overlap between two OCR strings (0.0 - 1.0)."""
    def _tokens(s: str) -> set:
        return {
            w.strip(".,!?:;\"'()[]{}").lower()
            for w in s.split()
            if len(w.strip(".,!?:;\"'()[]{}")) > 2
        }
    a, b = _tokens(text_a or ""), _tokens(text_b or "")
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class _FrameVisuals:
    """Lazily loaded per-frame visual signature (pHash, histogram, OCR).

    pHash comes from the hex string persisted in frame_metadata (new
    extractions) or is computed from the image file (old indexed data);
    the compact histogram always needs the file. Everything is cached so
    each candidate frame is read at most once per query.
    """

    def __init__(self, frame_metadata: list):
        self._meta = {m["frame_number"]: m for m in frame_metadata}
        self._cache: dict = {}

    def get(self, fn: int, info: dict):
        """Return (phash, hist, ocr_text); phash/hist may be None."""
        if fn in self._cache:
            return self._cache[fn]

        from processors.frame_extractor import ImprovedFrameExtractor
        import cv2

        meta = self._meta.get(fn, {})
        ocr_text = meta.get("ocr_text", "") if meta.get("has_text") else ""

        phash, hist = None, None
        hex_hash = meta.get("phash", "")
        if hex_hash:
            try:
                phash = ImprovedFrameExtractor.hex_to_phash(hex_hash)
            except ValueError:
                phash = None

        path = info.get("path") or meta.get("file_path", "")
        if path and os.path.exists(path):
            img = cv2.imread(path)
            if img is not None:
                hist = ImprovedFrameExtractor.compact_histogram(img)
                if phash is None:
                    phash = ImprovedFrameExtractor.compute_phash(img)

        self._cache[fn] = (phash, hist, ocr_text)
        return self._cache[fn]


def _is_visual_duplicate(cand, selected_visuals) -> bool:
    """True if the candidate looks like any already-selected frame."""
    from processors.frame_extractor import ImprovedFrameExtractor

    phash, hist, ocr_text = cand
    if phash is None:
        return False  # nothing to compare with → keep the frame

    for s_phash, s_hist, s_text in selected_visuals:
        if s_phash is None:
            continue
        dist = ImprovedFrameExtractor.hamming_distance(phash, s_phash)
        if dist <= DISPLAY_DEDUP_HAMMING:
            return True
        if (
            dist <= DISPLAY_GRAY_HAMMING
            and hist is not None and s_hist is not None
            and ImprovedFrameExtractor.histogram_difference(hist, s_hist)
            >= DISPLAY_GRAY_HIST_CORREL
        ):
            texts_agree = (
                (not ocr_text and not s_text)
                or (bool(ocr_text) and bool(s_text)
                    and _word_overlap(ocr_text, s_text) >= 0.6)
            )
            if texts_agree:
                return True
    return False


def _moment_start(meta: dict) -> float:
    """First on-screen second of a frame's content (spans, else timestamp).

    Matches what the interface displays under a frame, so the separation
    rule below is measured on the same number the viewer reads.
    """
    spans = meta.get("spans") or []
    if spans:
        return float(spans[0][0])
    return float(meta.get("timestamp_sec", 0.0))


def _select_diverse_frames(
    sorted_frames: list,
    frame_metadata: list,
    max_display_frames: int,
    min_separation_sec: float = MIN_DISPLAY_SEPARATION_SEC,
) -> list:
    """Greedy top-N pick, skipping candidates that add nothing new.

    A candidate is dropped when it either LOOKS like an already-selected
    frame or SITS TOO CLOSE IN TIME to one. Fewer, genuinely different
    moments beat the same moment shown three times, and the two tests catch
    different faults: the visual test catches a static slide sampled twice,
    the temporal test catches a fast-cut sequence where every frame really
    is different but they all describe the same instant.
    """
    by_number = {m.get("frame_number"): m for m in frame_metadata}
    visuals = _FrameVisuals(frame_metadata)
    selected: list = []
    selected_visuals: list = []
    selected_paths: set = set()
    selected_starts: list = []

    for fn, info in sorted_frames:
        if len(selected) >= max_display_frames:
            break
        path = info.get("path", "")
        if path and path in selected_paths:
            continue  # exact same file already picked

        meta = by_number.get(fn)
        start = _moment_start(meta) if meta else None
        if start is not None and any(
            abs(start - s) < min_separation_sec for s in selected_starts
        ):
            continue

        cand = visuals.get(fn, info)
        if _is_visual_duplicate(cand, selected_visuals):
            continue

        selected.append((fn, info))
        selected_visuals.append(cand)
        if start is not None:
            selected_starts.append(start)
        if path:
            selected_paths.add(path)

    return selected


def _calculate_keyword_score(query_keywords: list, text: str) -> float:
    """
    Combined keyword boost AND penalty.
    
    - Boost: query keywords found in text -> positive
    - Penalty: text contains a DIFFERENT topic heading -> negative
    
    Example: Query="desktop computer"
      Frame with "DESKTOP COMPUTERS" -> boost +0.7
      Frame with "TABLET COMPUTERS"  -> penalty -0.5
    """
    if not query_keywords or not text:
        return 0.0

    text_lower = text.lower()

    # ── Positive boost: keyword matches ──────────────────
    matches = sum(1 for w in query_keywords if w in text_lower)
    match_ratio = matches / len(query_keywords)
    boost = match_ratio * 0.3

    # Exact phrase bonus
    phrase = " ".join(query_keywords)
    if phrase in text_lower:
        boost += 0.4
    elif phrase.replace("-", " ") in text_lower or phrase.replace(" ", "-") in text_lower:
        boost += 0.25

    # ── Negative penalty: wrong topic detection ──────────
    penalty = 0.0

    # Detect ALL CAPS headings (like "DESKTOP COMPUTERS", "TABLET COMPUTERS")
    for line in text.split('\n'):
        stripped = line.strip()
        # Check for ALL CAPS headings (3+ chars)
        if stripped and len(stripped) > 3 and stripped == stripped.upper() and any(c.isalpha() for c in stripped):
            heading_words = _extract_keywords(stripped)
            if heading_words:
                query_set = set(query_keywords)
                heading_set = set(heading_words)
                
                # Words in heading that are NOT in the query
                extra_words = heading_set - query_set
                # Words in heading that ARE in the query
                overlap_words = heading_set & query_set
                
                if extra_words and not overlap_words:
                    # Heading is entirely about a different topic
                    penalty -= 0.5
                elif extra_words and overlap_words:
                    # Partial match - check if the distinguishing word is different
                    # e.g. "TABLET computers" vs query "desktop computers"
                    # "computers" overlaps but "tablet" vs "desktop" differs
                    diff_ratio = len(extra_words) / max(len(heading_set), 1)
                    if diff_ratio >= 0.3:
                        penalty -= 0.3

    # Also check for bold/title patterns in text
    bold_matches = re.findall(r'\*\*(.+?)\*\*', text)
    for bold_text in bold_matches:
        bold_words = _extract_keywords(bold_text)
        if bold_words:
            query_set = set(query_keywords)
            bold_set = set(bold_words)
            extra = bold_set - query_set
            overlap = bold_set & query_set
            if extra and not overlap:
                penalty -= 0.4

    return boost + penalty


def _rerank_frames_with_llm(
    query: str,
    candidate_frames: list,
    frame_metadata: list,
    gwdg_client,
    gwdg_chat_model: str,
    relevance_report: dict = None,
) -> list:
    """Strict LLM re-ranking that distinguishes similar but different topics.

    When relevance_report is given, records the highest relevance score the
    judge assigned under key "text" (None if it never produced scores), so
    the caller can decide whether ANY frame is worth showing.
    """
    if gwdg_client is None:
        return candidate_frames

    cache = _rerank_cache()
    key = _cache_key("text", gwdg_chat_model, query, candidate_frames)
    if key in cache:
        kept, best = cache[key]
        # The report is replayed too, otherwise a cached call would leave
        # the abstention gate with no score and it would never fire.
        if relevance_report is not None and best is not None:
            relevance_report["text"] = best
        return kept

    try:
        summaries = []
        for fn, info in candidate_frames:
            ocr = info.get("text", "").strip()
            if not ocr:
                for meta in frame_metadata:
                    if meta["frame_number"] == fn:
                        ocr = meta.get("ocr_text", "")
                        break
            summaries.append(f"Frame {fn}: {ocr[:400] if ocr else '(no text detected)'}")

        prompt = (
            f'The user asked: "{query}"\n\n'
            "Below are candidate video frames with their detected text.\n"
            "Rate STRICTLY how relevant each frame is to the SPECIFIC question.\n\n"
            "CRITICAL RULES:\n"
            "- Score 8-10: Frame DIRECTLY shows the EXACT topic the user asked about\n"
            "- Score 4-7: Frame is related but not specifically about the exact topic\n"
            "- Score 0-3: Frame is about a DIFFERENT subtopic in the same general area\n\n"
            "EXAMPLES of strict scoring:\n"
            "- Question: 'desktop computers' → Frame showing 'DESKTOP COMPUTERS' → Score 10\n"
            "- Question: 'desktop computers' → Frame showing 'TABLET COMPUTERS' → Score 1\n"
            "- Question: 'desktop computers' → Frame showing 'LAPTOP COMPUTERS' → Score 2\n"
            "- Question: 'ingredients' → Frame showing cooking steps (no ingredients) → Score 3\n\n"
            "The key rule: if the frame's main heading/topic is DIFFERENT from the query,\n"
            "score it LOW even if it's in the same general category.\n\n"
            "Return ONLY a JSON array: [{\"frame\": NUMBER, \"relevance\": SCORE}, ...]\n\n"
            f"Candidates:\n{chr(10).join(summaries)}\n\nJSON output:"
        )

        resp_text = _safe_chat_completion(
            gwdg_client,
            gwdg_chat_model,
            [{"role": "user", "content": prompt}],
            max_out=512,
        )
        text = resp_text

        json_match = re.search(r"\[.*\]", text, re.DOTALL)
        if json_match:
            rankings = json.loads(json_match.group())
            rel_map = {item["frame"]: item["relevance"] for item in rankings}

            # Report the best score seen so the caller can gate on it.
            # Only scores for frames actually in this candidate list count.
            if relevance_report is not None:
                scored_here = [
                    rel_map[fn] for fn, _ in candidate_frames if fn in rel_map
                ]
                if scored_here:
                    relevance_report["text"] = max(scored_here)

            reranked = sorted(
                candidate_frames, key=lambda x: rel_map.get(x[0], 0), reverse=True,
            )

            kept = _keep_by_relative_score(
                reranked, lambda f: rel_map.get(f[0], 0),
            )
            # An empty band is a real judgement, not a failure: nothing
            # cleared the floor, so the candidates pass through unfiltered
            # and the abstention gate decides. It is cached like any other
            # judgement, otherwise a question the video cannot answer would
            # be the one case that stayed slow and unrepeatable.
            result = kept or candidate_frames
            cache[key] = (result, (relevance_report or {}).get("text"))
            return result

        # Reached only when the judge returned nothing parseable, which is
        # transient, so it is deliberately not cached.
        return candidate_frames

    except Exception as e:
        st.warning(f"Re-ranking skipped: {e}")
        return candidate_frames


# ═══════════════════════════════════════════════════════════════
# Vision LLM re-ranking (Layer 5)
# Sends actual frame IMAGES to a vision model to judge relevance.
# This is the layer the previous code was missing.
# ═══════════════════════════════════════════════════════════════


def _rerank_frames_with_vision(
    query: str,
    candidate_frames: list,
    frame_metadata: list,
    gwdg_client,
    gwdg_vision_model: str,
    max_frames: int = 8,
    relevance_report: dict = None,
) -> list:
    """
    Vision-based re-ranking.
    Sends each candidate frame image (up to max_frames) to a vision LLM
    and asks it to score visual relevance to the user's question.

    When relevance_report is given, records the highest relevance the judge
    assigned under key "vision" (None if it never produced scores).
    """
    if gwdg_client is None or not gwdg_vision_model:
        return candidate_frames

    cache = _rerank_cache()
    key = _cache_key("vision", gwdg_vision_model, query, candidate_frames)
    if key in cache:
        kept, best = cache[key]
        if relevance_report is not None and best is not None:
            relevance_report["vision"] = best
        return kept

    try:
        # Limit how many images we send (cost / latency control)
        candidates_subset = candidate_frames[:max_frames]

        # Build a single multimodal message with ALL candidate images
        # so the model can judge them comparatively.
        content: list = [{
            "type": "text",
            "text": (
                f'The user asked: "{query}"\n\n'
                f"Below are {len(candidates_subset)} candidate video frames, "
                "in order. Look at each image and rate how visually relevant it is "
                "to the user's question. Use a 0-10 scale.\n\n"
                "STRICT RULES:\n"
                "- Score 8-10 only if the image VISUALLY shows the exact thing the user asked about.\n"
                "- Score 4-7 if it is partially related but not the main subject.\n"
                "- Score 0-3 if the image shows a DIFFERENT subject, even if the topic is similar.\n"
                "  Example: query 'desktop computers' + image showing a tablet -> score 0-3.\n\n"
                "Return ONLY a JSON array in the same order as the images shown:\n"
                '[{"frame_index": 0, "relevance": SCORE}, '
                '{"frame_index": 1, "relevance": SCORE}, ...]\n\n'
                "Images follow:"
            ),
        }]

        valid_indices: list = []
        for i, (fn, info) in enumerate(candidates_subset):
            img_path = info.get("path") or ""
            if not img_path:
                # try frame_metadata fallback
                for meta in frame_metadata:
                    if meta["frame_number"] == fn:
                        img_path = meta.get("file_path", "")
                        break
            if img_path and os.path.exists(img_path):
                url = image_data_url(img_path)
                if url:
                    content.append({
                        "type": "image_url",
                        "image_url": {"url": url},
                    })
                    valid_indices.append(i)

        if not valid_indices:
            return candidate_frames

        # Vision rerank wants deterministic judgement → low temp regardless
        # of the model's recommended creative defaults
        # Increase max_tokens for reasoning-style models like Qwen 3.6
        text = _safe_chat_completion(
            gwdg_client,
            gwdg_vision_model,
            [{"role": "user", "content": content}],
            max_out=1024,
        )

        json_match = re.search(r"\[.*\]", text, re.DOTALL)
        if not json_match:
            return candidate_frames

        rankings = json.loads(json_match.group())
        # Map response index -> relevance
        idx_to_rel = {item.get("frame_index"): item.get("relevance", 0)
                      for item in rankings}

        # Report the best VISUAL relevance. Only real model scores count —
        # the neutral default used below for unrated frames must not look
        # like evidence of relevance.
        if relevance_report is not None:
            real_scores = [
                v for k, v in idx_to_rel.items()
                if isinstance(v, (int, float)) and k is not None
            ]
            if real_scores:
                relevance_report["vision"] = max(real_scores)

        # Score each candidate; un-rated frames keep their position by getting
        # a small neutral score so the text-rerank order is preserved as fallback.
        scored: list = []
        for i, frame in enumerate(candidates_subset):
            rel = idx_to_rel.get(i, 4)  # neutral default
            scored.append((rel, frame))

        # Sort by vision relevance (high first), then keep the band close to
        # the best score rather than everything above a fixed bar.
        scored.sort(key=lambda x: x[0], reverse=True)
        # An empty band means vision judged everything irrelevant, which is
        # a judgement worth caching: the candidates pass through and the
        # abstention gate decides what to do with them.
        kept = _keep_by_relative_score(scored, lambda pair: pair[0])
        frames = [frame for _, frame in kept] if kept else candidate_frames
        cache[key] = (frames, (relevance_report or {}).get("vision"))
        return frames

    except Exception as e:
        st.warning(f"Vision re-ranking skipped: {e}")
        return candidate_frames
