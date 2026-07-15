# Technical Brief — Duplicate-Frame Fix (Phase 3b)

*Prepared for the supervisor meeting. Covers: what was changed, why it works, the numbers behind it, how to demo it, and a detailed description of the CLIP-clustering alternative ("intelligent model" option) with a recommendation.*

---

## 0. The one-breath summary

> "I diagnosed why the same frame appeared 3–4 times and found three independent causes. I fixed all three layers: (1) at **extraction**, near-duplicates caused by motion are now detected with a three-signal test — perceptual hash for structure, colour histogram for the scene, OCR for the on-screen text — because I *measured* that no single signal can separate 'same scene, hand moved' from 'next slide, same colours'; (2) at **retrieval**, the final frames shown to the user are now explicitly checked against each other so no two near-identical frames are displayed; (3) in the **vector store**, stale duplicate vectors from re-indexing are now cleared. Merged frames keep their full on-screen time spans, so no spoken context is lost. On the test videos, redundant saves drop ~60–70 % and the displayed frames are now distinct."

---

## 1. Your framing, mapped to the system

In the last meeting you described the goal as: *look at the content, find where the biggest change happens, do chunking, and check whether changes inside a section are actually identical.* That is precisely the structure of the pipeline now:

| Your phrasing | What the system does | Where in code |
|---|---|---|
| "Where does the biggest change happen?" | **Change-point detection**: a frame becomes a *save candidate* when colour histogram or pixel difference jumps, when on-screen text changes (OCR trigger), or a heartbeat interval passes | `video_processor.py` — trigger block in `extract_frames_with_ocr` |
| "Do chunking" | **Content-adaptive temporal chunks**: the stretch of video between genuine change points becomes ONE unit — a single stored frame whose `spans` record every interval `[start, end]` that content was on screen. The retrieval "chunk" (a *moment document*) = that frame + its OCR text + all speech spoken during its spans (±8 s) | `video_processor.py` (spans), `indexer.py::_build_documents` (moments) |
| "Are they identical changes in the specific section?" | **Duplicate verification**: every save candidate is compared against *all* previously kept frames with a two-tier test (below). If the "change" turns out to be identical content (hand movement, compression jitter, a slide reappearing), it is **merged** into the existing frame — extending its spans — instead of stored again | `video_processor.py` — Phase 3/3b dedup block |

So the video is not chunked by fixed time windows; it is chunked **by content persistence** — a chunk lasts exactly as long as its content genuinely stays the same, and the system now verifies "genuinely the same" with three independent signals.

---

## 2. Why the same frame appeared 3–4 times (diagnosis)

Three independent causes, all confirmed in the code:

1. **Extraction let motion-duplicates through.** The pixel-difference trigger fires on any motion (a hand moving in a cooking video exceeds it continuously), and the old duplicate check — perceptual hash within 4 bits — was calibrated for static slides. A moving hand flips 18–30 of the 64 hash bits (measured, §3), so each motion candidate looked "new" and was stored. Result: 5–10 stored copies of one scene, each with its own frame number.
2. **Retrieval had no diversity control.** Those near-copies got near-identical *moment documents* (same missing OCR, overlapping ±8 s speech), so a matching query returned several of them, all above threshold, all with different frame numbers. The re-rankers judge *relevance*, not *redundancy* — identical-looking frames get identical scores, and nothing between scoring and display asked "have I already picked a frame that looks like this?"
3. **The vector store accumulated stale copies.** Rebuilding an index appended every document a second time (the Chroma collection was never cleared), and Chroma's in-memory client is shared within one app session, so a second uploaded video could even query the first video's vectors.

---

## 3. The key measurement (why the fix is designed this way)

Before choosing thresholds I measured the three signals on controlled synthetic scenes (640×360; the same experiment is repeatable — see §5):

| Frame pair | pHash Hamming distance (of 64 bits) | Colour-histogram correlation | On-screen text |
|---|---|---|---|
| Same scene, hand moved | **18–30** | **≈ 0.999** | same |
| Different slide, same colour palette | **20–32** | **≈ 0.998** | **different** |
| Genuinely different scene | ~34 | ≈ 0.0 | — |

Two conclusions that dictate the design:

- **Structure (pHash) alone cannot work.** Motion and a slide-change flip the *same range* of hash bits. Any single hash threshold either misses motion duplicates (too strict — the old bug) or merges different slides (too loose — would destroy the lecture use case).
- **Colour alone cannot work either.** Motion *and* a same-palette slide change both keep histogram correlation ≈ 0.998+. The only cheap signal that separates them is the **on-screen text** — motion doesn't change it, a slide flip does.

Hence the **two-tier test** now in `video_processor.py`:

- **Tier 1 (strict):** hash distance ≤ 4 bits → duplicate (unchanged; handles static content and compression noise).
- **Tier 2 ("gray zone"):** hash distance ≤ 4+24 bits **AND** histogram correlation ≥ 0.98 **AND** OCR text agrees (both frames textless, or word-overlap ≥ 0.6) → duplicate. All three signals must agree; any genuine content change breaks at least one of them.
- The gray zone is automatically **disabled when OCR is off**, because without the text signal it could not protect same-palette slides. Behaviour then falls back exactly to the previous version.

**Why merging is safe (no information loss):** a merged candidate is not discarded silently — the surviving frame's `spans` are extended with the time interval where the duplicate was seen. The moment document later attaches all speech spoken during *every* span. So a slide on screen for 60 s is stored once but still carries all 60 s of the lecturer's speech. (This span mechanism is the part I did not find in any published video-RAG system — see THESIS_GUIDE.md §2.3.)

---

## 4. What exactly changed (the three fixes)

### Fix 1 — Extraction: three-signal gray-zone dedup
*Files: `processors/video_processor.py`, `processors/frame_extractor.py`*
As described in §3. Additionally, every stored frame's 64-bit hash is now persisted in the metadata (`"phash"` field), so later pipeline stages can reason about visual similarity without re-reading images.

### Fix 2 — Retrieval: diversity-enforced display selection
*File: `rag/retriever.py` (`_select_diverse_frames`)*
After ranking and re-ranking, the final top-N frames are chosen **greedily**: walk the ranked list, and skip any candidate that passes the same two-tier "looks identical" test against an already-selected frame (slightly looser thresholds: 10 / 28 bits). A false skip only promotes the next-best *distinct* frame — which is exactly the desired behaviour. This is the classical Maximal-Marginal-Relevance idea (Carbonell & Goldstein, 1998) with a perceptual duplicate test instead of an embedding penalty, and it also protects answers over **old, already-indexed videos** that still contain stored near-duplicates.

### Fix 3 — Vector store hygiene
*File: `rag/indexer.py`*
The Chroma collection is deleted before every (re)build, eliminating duplicate vectors from re-indexing and cross-video leakage within one app session.

### Why all three layers, not just one?
- Only fixing extraction leaves duplicates in already-processed videos and can never anticipate every visual pathology.
- Only fixing display hides the problem but wastes index space and retrieval slots (top-k filled with copies crowds out genuinely relevant moments).
- The store fix removes a silent data-corruption bug independent of the other two.
Defence-in-depth: each layer catches what the previous one misses.

---

## 5. Evidence / live demo script

1. **Synthetic slide test** — `python test_dedup.py`
   Slide A (0–4 s) → slide B (4–7 s) → slide A again (7–10 s), with compression noise:
   - dedup OFF: **7 frames** stored (5 are copies of slide A)
   - dedup ON: **2 frames**, `duplicates merged: 5`, and slide A's spans correctly show both appearances: `[[0.0, 3.0], [7.0, 8.5]]`
2. **Motion (cooking-style) test** — synthetic scene with a dark "hand" sweeping across a static kitchen for 6 s, then a real scene change:
   - tier-1 only: 5 frames (motion duplicates stored)
   - with gray zone: **3 frames**, motion merged, the genuine scene change at 6 s survives
   - with the two same-palette test slides: **both kept** (OCR text differs) — proof the gray zone does not over-merge slides
3. **In the app**: during processing the status line shows `Unique scenes: N | Duplicates merged: M` live; after processing, the metric card shows total frames. Ask a question that previously returned repeated frames — the frame grid now shows distinct frames, and the collapsed **"Source of answer"** section lists each frame's number, position, and full on-screen spans.

---

## 6. Anticipated questions & suggested answers

- **"Why not simply raise the hash threshold?"** — Because motion (18–30 bits) and slide changes (20–32 bits) overlap: any single threshold either keeps motion duplicates or merges different slides. The measurement in §3 forced a multi-signal design.
- **"Does merging lose the audio said over the merged frames?"** — No: spans. The merged frame inherits the duplicate's on-screen interval, and the moment document attaches all speech within ±8 s of *any* span.
- **"How do you know it doesn't over-merge?"** — Three ways: (1) the slide-protection test in §5.2; (2) the gray zone demands agreement of all three signals; (3) the planned *scene-coverage* metric (every manually-listed distinct slide must be represented by ≥1 stored frame — evaluation plan in THESIS_GUIDE.md §3.A1).
- **"What if OCR is disabled or fails?"** — Gray zone switches itself off; behaviour degrades gracefully to the previous verified version. Display-time diversity still works (it can fall back to hash-only).
- **"Is this novel?"** — The individual signals are standard. The defensible contributions: span-preserving merging (temporal coverage survives dedup), the measured three-signal analysis, and end-to-end redundancy control with a measurable metric (duplicate-rate@k). Positioning and citations: THESIS_GUIDE.md Part 2.

---

## 7. The "intelligent model" option: CLIP-embedding clustering — in detail

**Attribution, honestly:** your suggestion was *"use an intelligent model to detect when a similar scene persists over a long duration and collapse it into a single representative frame."* That is a goal statement. Two ways to realize it:

- **What is implemented now** — the three-signal test (structure + colour + text). Lightweight, CPU-real-time, explainable; it fulfils the *collapse persistent similar scenes* goal without a neural model.
- **The learned-model variant** — CLIP-embedding clustering, described below. This is the direct "intelligent model" reading of the suggestion. It is **designed but not implemented**; the decision whether to add it is open.

### 7.1 What CLIP is (2 sentences)
CLIP is a neural network trained on hundreds of millions of image–text pairs so that an image and its description map to nearby points in one vector space. As a side effect, its image encoder is an excellent *semantic* fingerprint: two photos of the same scene — even with motion, lighting shifts, or small camera moves — land close together (high cosine similarity), while genuinely different scenes land far apart.

### 7.2 How CLIP-cluster dedup would work, step by step

**Stage 0 — Extraction runs as today** (all triggers, tier-1 pHash for the trivial duplicates). The CLIP pass runs *afterwards* on the saved frames (Option A, recommended — see 7.4).

**Stage 1 — Embed.** Every saved frame image → CLIP image encoder → one L2-normalised vector `v_i` (512–1024 numbers). For a typical video this is 30–200 frames — seconds of compute, even on CPU. The project already ships two usable encoders: JinaCLIP-v2 (the local embedding option in `rag/embeddings.py`) and `llama-index`'s ClipEmbedding (`CLIP_AVAILABLE` in `config.py`).

**Stage 2 — Cluster near-duplicates.** Compute pairwise cosine similarities `sim(i,j) = v_i · v_j`. Group frames with **agglomerative clustering, average linkage**, cutting the tree at a similarity threshold **τ** (to be calibrated, expect ≈ 0.90–0.96): every pair inside a cluster is, on average, more similar than τ. Two practical refinements:
   - **Temporal awareness:** allow a *global* pass (no time constraint) so recurring content merges too — this preserves the current behaviour where "slide A → B → A again" collapses into one frame with two spans. (A time-window-only variant is simpler but loses exactly that property.)
   - **Text guard:** *keep the OCR-agreement check as a veto inside clusters.* CLIP is known to be weak at reading dense text — two different slides with the same layout and palette can embed very similarly. Without the veto, the lecture use case is at risk; with it, CLIP replaces only the structure+colour signals, not the text signal.

**Stage 3 — Pick one representative per cluster.** Either the **medoid** (frame with the highest average similarity to its cluster — the most "typical" view) or the **sharpest** frame (highest variance of the Laplacian — avoids motion blur, nicer to display). Sharpest is recommended for a user-facing system.

**Stage 4 — Merge metadata.** For every non-representative member: append its `spans` to the representative (the existing span-merge logic in `video_processor.py` is reusable), union has_text/OCR text if the representative lacks it, delete the member's PNG, re-number, rebuild the index. The moment builder then works unchanged.

**Stage 5 — Calibrate τ** exactly like the pHash calibration in §3: take the measured pairs (motion pair, same-palette-slides pair, different-scene pair) plus a handful of real pairs from the demo videos, print their CLIP similarities, and choose τ between the motion-pair band and the different-slide band. If the two bands *overlap* (possible on text-heavy slides!), that is itself a thesis-worthy negative result — it would show the learned model needs the OCR veto just like the hand-crafted signals do.

### 7.3 Expected properties vs. the current approach

| | Current (pHash + histogram + OCR) | CLIP clustering |
|---|---|---|
| Robust to foreground motion | yes (by design) | yes (semantic invariance) |
| Robust to lighting change / camera pan / zoom | partially (histogram shifts, hash flips) | **better** — this is CLIP's strength |
| Distinguishes same-palette slides | yes, via OCR | **weak without OCR veto** (CLIP under-reads dense text) |
| Explainability ("why merged?") | high — three named signals with thresholds | low — "cosine 0.94 > τ" |
| Compute | negligible, streaming, CPU | model load (~0.5–2 GB RAM) + seconds per video; post-pass only |
| Extra dependency | none | torch + transformers (already optional deps of the project) |
| Online (during extraction) | yes | no (post-pass), or expensive per-candidate |

### 7.4 Recommendation and effort

Implement as an **optional post-pass behind a settings toggle** (Option A), not as a replacement of the streaming dedup — because (a) it cannot run online cheaply, (b) keeping both enables the experiment that makes the thesis chapter strong: a **three-way ablation** on the same test videos —

1. tier-1 pHash only (old Phase 3),
2. three-signal gray zone (current),
3. CLIP clustering (with and without OCR veto),

each measured with the §5 metrics plus scene coverage and duplicate-rate@k (THESIS_GUIDE.md Part 3). Whatever wins, the comparison itself is a contribution: *"do we need a neural model for this, or do three cheap signals suffice?"* — a question supervisors and reviewers like.

**Effort estimate:** ~1–2 days — Stage 1–4 is roughly 100–150 lines in a new `processors/semantic_dedup.py` plus a toggle in the upload tab, and half a day for calibration/tests. No architectural changes: it only rewrites `frame_metadata` before indexing.

**Decision checklist for you:**
- Enough time before the next milestone? If yes → implement; the ablation is the best return-on-effort item available.
- If time is short → present §7 as "designed, calibration methodology ready, planned as future work / evaluation extension", which is also a perfectly defensible answer.
