"""
app.py — Streamlit UI entry point for the Multimodal RAG Video Analyzer.

Phase 7 redesign — Lab design (Direction B from the mockup round):
  - Teal accent palette, stone neutrals (Hugging Face Spaces aesthetic)
  - Three tabs: Watch & Ask | Upload new video | Settings
  - Watch & Ask:
      ① video catalog (category filter + 3-up card grid with thumbnails)
      ② selected video pane: HTML5 player (45%) + ASK interface (55%)
         Ask interface shows 4 prominent suggested-question buttons that
         auto-fill the textarea below on click (single rerun, ~100ms).
      ③ chat-style answer card with frame grid + thumbs feedback
  - Sidebar is intentionally slim (status chips, loaded video, session counter)

All backend function calls and session-state names are preserved.
"""

import base64
import hashlib
import html
import io
import json
import os
import re
import tempfile
import time
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components
from PIL import Image

from config import (
    GWDG_AVAILABLE, GEMINI_AVAILABLE, MISTRAL_AVAILABLE, OCR_ENGINE, OpenAIClient,
)
from utils.rate_limiter import APIRateLimiter
from utils import study_db, study_logger
from processors.video_processor import VideoProcessor
from rag.embeddings import setup_embedding_model
from rag.prompts import DEFAULT_PROMPT
from rag.indexer import (
    create_multimodal_index, detect_available_vector_stores, load_persisted_index,
)
from rag.retriever import retrieve_context, MIN_DISPLAY_SEPARATION_SEC
from rag.generator import ResponseGenerator
from demo_manager import scan_demo_videos, load_demo_data, format_duration


def _format_answer_html(text: str) -> str:
    """Escape the model answer for the HTML chat bubble, rendering the
    small markdown subset the prompt allows (bold). Heading markers that
    slip through despite the prompt are downgraded to bold lines instead
    of showing as literal ## characters."""
    safe = (text.replace("&", "&amp;")
                .replace("<", "&lt;").replace(">", "&gt;"))
    safe = re.sub(r"^\s{0,3}#{1,6}\s+(.+)$", r"<strong>\1</strong>",
                  safe, flags=re.MULTILINE)
    safe = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", safe)

    # Bullets and numbered items become real lists. Without this an answer
    # listing four astronaut names rendered as four lines each opening with
    # a literal "- ", which reads as raw text the interface failed to
    # handle rather than as a list.
    out, buf = [], []
    kind = None

    def flush():
        if buf:
            tag = "ol" if kind == "ol" else "ul"
            items = "".join(f"<li>{x}</li>" for x in buf)
            out.append(f'<{tag} class="answer-list">{items}</{tag}>')
            buf.clear()

    for line in safe.split("\n"):
        bullet = re.match(r"^\s{0,4}[-*•]\s+(.+)$", line)
        number = re.match(r"^\s{0,4}\d{1,2}[.)]\s+(.+)$", line)
        if bullet or number:
            want = "ol" if number else "ul"
            if kind and want != kind:
                flush()
            kind = want
            buf.append((bullet or number).group(1).strip())
        else:
            flush()
            kind = None
            out.append(line)
    flush()

    # A blank line between paragraphs becomes a break, but a blank line
    # beside a list would add a stray gap above or below it.
    html, prev_list = [], False
    for chunk in out:
        is_list = chunk.startswith("<ul") or chunk.startswith("<ol")
        if is_list:
            html.append(chunk)
        elif not chunk.strip():
            if not prev_list:
                html.append("<br/>")
        else:
            html.append(chunk + "<br/>")
        prev_list = is_list
    return "".join(html)


def _fmt_ts(seconds: float) -> str:
    """Format seconds as h:mm:ss for the Source-of-answer section."""
    s = int(seconds)
    return f"{s // 3600}:{(s % 3600) // 60:02d}:{s % 60:02d}"


# ── Automatic navigation between sections ────────────────────────
# Every action should carry the user to the part of the page it affects,
# instead of leaving them to scroll for the result. A request is recorded
# during the run that triggers it and emitted once at the end of the page,
# by which time the target section has actually been rendered.
#
# Sections are located by their visible text rather than by an element id,
# because Streamlit strips id attributes from markdown. The step labels are
# stable, so this is the reliable handle.
SCROLL_TARGETS = {
    "watch": "Watch & ask",
    "answer": "Answer",
}


def _request_scroll(target: str):
    """Ask for the page to scroll to a section once this run finishes."""
    st.session_state.scroll_target = target
    st.session_state.scroll_nonce = st.session_state.get("scroll_nonce", 0) + 1


def _request_play(seconds: float):
    """Ask the player to jump to a second and start playing."""
    st.session_state.play_seek_sec = max(0.0, float(seconds))
    st.session_state.scroll_nonce = st.session_state.get("scroll_nonce", 0) + 1


def _emit_page_actions():
    """Emit the scroll and playback script, if either was requested.

    Both are done by driving the page that already exists rather than by
    rebuilding parts of it. In particular the video element is never
    replaced. Rebuilding it was the original approach and it stopped working
    as soon as the viewer paused, because a browser will not let a freshly
    created video element start itself. Seeking and playing the element the
    viewer has already used is allowed, so playback stays reliable however
    many moments are opened in a row.

    The nonce is written into the markup so the component counts as new on
    every request. Without it Streamlit would reuse the previous iframe and
    the script would not run again.
    """
    target = st.session_state.get("scroll_target")
    seek = st.session_state.get("play_seek_sec")
    if not target and seek is None:
        return
    nonce = st.session_state.get("scroll_nonce", 0)
    label = SCROLL_TARGETS.get(target, "")

    if target == "player":
        finder = 'doc.querySelector(\'[data-testid="stVideo"]\')'
    elif target == "ask":
        # The section, not the box inside it. Landing on the question box
        # put it directly under the masthead and left the video and the
        # suggested questions above the top of the window, so someone who
        # had just pressed "Ask the next question" faced an empty field
        # with no video and nothing to pick from. Landing on the heading
        # brings the whole step back: the player, the three suggestions
        # and the box, in that order. The box still takes the cursor,
        # further down the page, which the focus call below does.
        #
        # Matched on the heading's text because the upload tab carries a
        # section head of its own, and for the facilitator both are in
        # the DOM at once.
        finder = ("[...doc.querySelectorAll('.section-head')]"
                  ".find(el => el.textContent.includes('Watch and ask'))")
    elif target == "playing":
        # The card that now holds the video, by its own widget key.
        playing_key = (st.session_state.get("inline_play") or {}).get("key", "")
        finder = (f"doc.querySelector('[class*=\"st-key-{playing_key}\"]')"
                  if playing_key else "null")
    elif target == "rate":
        finder = "doc.querySelector('.rate-prompt')"
    elif target == "top":
        # No element to find: the container itself goes to zero. Used
        # when the page changes stage, because Streamlit keeps the scroll
        # offset across reruns and a participant who pressed Finish at the
        # bottom of a long page otherwise meets the next page halfway down.
        finder = "null"
    else:
        finder = (
            "[...doc.querySelectorAll('.step-label')]"
            f".find(el => el.textContent.includes({label!r}))"
        )

    # Two details, both found by testing rather than by reading docs.
    #
    # The script runs as soon as the component iframe loads, which can be
    # before Streamlit has painted the parts it works on, so it retries until
    # they exist instead of firing once.
    #
    # scrollIntoView does nothing when called from inside the component
    # iframe, even though DOM access to the parent works. The scroll offset
    # of Streamlit's main container is therefore set directly, which is
    # deterministic and needs no animation.
    want_scroll = "true" if target else "false"
    seek_js = "null" if seek is None else f"{float(seek):.2f}"
    # Going to the question box stops whatever video is still playing,
    # the main player included, so the next question starts in silence.
    pause_js = ("doc.querySelectorAll('video').forEach(function (v) "
                "{ if (!v.paused) { v.pause(); } });"
                if target == "ask" else "")
    components.html(
        f"""
        <script>
          (function () {{
            // request {nonce}
            const doc = window.parent.document;
            const wantScroll = {want_scroll};
            const seekTo = {seek_js};
            {pause_js}
            let tries = 0;
            function go() {{
              tries += 1;
              let pending = false;

              if (wantScroll) {{
                const main = doc.querySelector('[data-testid="stMain"]');
                const target = {finder};
                if ({"true" if target == "top" else "false"}) {{
                  if (main) {{ main.scrollTop = 0; }} else {{ pending = true; }}
                }} else if (main && target) {{
                  // The masthead is sticky at the top of this same
                  // scroll container, so bringing a section to the
                  // container's top edge parks it behind the band. That
                  // is what cut the top off the video every time a
                  // moment was played. Its height is measured rather
                  // than hardcoded, because the title is sized with a
                  // clamp and the band grows and shrinks with the
                  // window, and because the intake pages have no band
                  // at all.
                  const place = function () {{
                    const band = doc.querySelector('.lab-header');
                    const clear = (band ? band.getBoundingClientRect().height : 0) + 12;
                    const t = target.getBoundingClientRect().top;
                    const m = main.getBoundingClientRect().top;
                    main.scrollTop += (t - m) - clear;
                  }};
                  if ({"false" if target == "playing" else "true"}) {{
                    place();
                  }} else {{
                    // Into view if it is not, and not one pixel further.
                    // Somebody who clicked a frame is watching that frame,
                    // so the page should uncover it and then hold still;
                    // re-centring it would move the answer they are
                    // checking it against for no reason.
                    const band = doc.querySelector('.lab-header');
                    const clear = (band ? band.getBoundingClientRect().height : 0) + 12;
                    const mr = main.getBoundingClientRect();
                    const r = target.getBoundingClientRect();
                    const topEdge = mr.top + clear;
                    const bottomEdge = mr.bottom - 16;
                    if (r.top < topEdge) {{
                      main.scrollTop += r.top - topEdge;
                    }} else if (r.bottom > bottomEdge) {{
                      // Never so far that the top slides under the band:
                      // a card taller than the space left is shown from
                      // its top, which is where the picture is.
                      main.scrollTop += Math.min(r.bottom - bottomEdge,
                                                 r.top - topEdge);
                    }}
                  }}

                  // An answer is taller than the space under the band, so
                  // putting its heading at the top leaves the frame cut in
                  // half and the play button below the fold, which is the
                  // one control the answer exists to offer. Measured at
                  // 1830x760: heading to play button is 716 pixels and
                  // only 616 are free.
                  //
                  // So the page goes as far as it needs to bring the play
                  // button into view, and no further than the first line
                  // of the answer, which must not slide under the band. A
                  // short answer needs neither and stays where it was; a
                  // long one stops at its own first line and the rest is
                  // read by scrolling, which is unavoidable.
                  if ({"true" if target == "answer" else "false"}) {{
                    // The top of the answer card, so the page never
                    // stops halfway through anything. Clamping to the
                    // prose instead bought 25 pixels, and paid for them
                    // by slicing the row above it in half against the
                    // band, which looked broken every time an answer was
                    // long enough to need the clamp. That row is gone
                    // from a participant's screen now, so the prose is
                    // the top of the card anyway.
                    const bubble = doc.querySelector('.answer-bubble')
                                || doc.querySelector('.abstain');
                    const plays = [...doc.querySelectorAll(
                      '[class*="st-key-play_"] button')].filter(
                      function (b) {{
                        return b.getBoundingClientRect().height > 0;
                      }});
                    if (bubble && plays.length) {{
                      const band = doc.querySelector('.lab-header');
                      const clear = (band ? band.getBoundingClientRect().height : 0) + 12;
                      const m = main.getBoundingClientRect().top;
                      const y = function (el, edge) {{
                        return el.getBoundingClientRect()[edge] - m
                             + main.scrollTop;
                      }};
                      const start = main.scrollTop;
                      const limit = y(bubble, "top") - clear;
                      const lowest = plays.reduce(function (a, b) {{
                        return y(b, "bottom") > y(a, "bottom") ? b : a;
                      }});
                      const want = y(lowest, "bottom")
                                 - main.clientHeight + 16;
                      main.scrollTop = Math.max(
                        start, Math.min(want, limit));
                    }}
                  }}
                  if ({"true" if target in ("ask", "rate") else "false"}) {{
                    // A dialog that has just closed puts the page's scroll
                    // offset back, and hands focus back to the page, after
                    // this has run, undoing both. So the target is placed
                    // again a few times over the next second. Harmless
                    // where nothing else moves it, which is the amber
                    // prompt reached by a refused question rather than by
                    // a window.
                    const wantFocus = {"true" if target == "ask" else "false"};
                    const box = doc.querySelector(
                      '[class*="st-key-watch_query_input"] textarea');
                    [0, 250, 500, 900].forEach(function (ms) {{
                      setTimeout(function () {{
                        place();
                        if (wantFocus && box) {{
                          try {{ box.focus({{preventScroll: true}}); }} catch (e) {{}}
                        }}
                      }}, ms);
                    }});
                  }}
                }} else {{
                  pending = true;
                }}
              }}

              if (seekTo !== null) {{
                const video = doc.querySelector('video');
                if (video) {{
                  video.currentTime = seekTo;
                  const started = video.play();
                  if (started) {{ started.catch(function () {{}}); }}
                }} else {{
                  pending = true;
                }}
              }}

              if (pending && tries < 25) {{ setTimeout(go, 100); }}
            }}
            setTimeout(go, 120);
          }})();
        </script>
        """,
        height=0,
    )
    st.session_state.scroll_target = None
    st.session_state.play_seek_sec = None


# ── "Play this moment" — temporal grounding of an answer ─────────
# A retrieved frame is the visual index card of a video SEGMENT (its
# on-screen span). Jumping the player there is what makes answers useful
# for videos with little on-screen text (documentary, interview, cooking),
# where the moving segment carries the answer rather than the still frame.
MOMENT_LEAD_IN_SEC = 1.5  # start slightly early so the sentence isn't cut

# ── Per-answer rating widget ─────────────────────────────────────
# "stars" gives a 1 to 5 scale in one click, which supports a mean rating
# per video category in the study analysis. Switch to "thumbs" for a
# binary measure; the log records scale_max either way, so analysis
# adapts without changing the stored data.
RATING_SCALE_MAX = 5

# Three constructs, not one overall score. An answer can be correct and
# still unhelpful, and a participant can find an answer helpful while not
# trusting it. A single star collapses exactly the distinction the study is
# asking about, so each is asked separately on the same five point scale.
#
# Correctness is asked as "as far as you can tell" on purpose. Participants
# are not experts on every video, and what is being measured is perceived
# correctness, which is the thing that governs whether they would act on the
# answer. Ground truth correctness is measured separately against the
# question bank, not by asking the participant.
# The fourth rating, and the only one about the evidence rather than the
# answer. Named states rather than a 1 to 5 scale, because "partly" is a
# kind of answer and not a midpoint, and averaging it would invent a scale
# nobody was offered.
#
# Ordered from wrong to right, the same direction the three scales run, so
# a participant reading across the row is not asked to reverse halfway.
#
# Asked only when frames were shown. An abstention has no frame to judge,
# and putting the question anyway would collect a "No" that reads in the
# analysis as retrieval having failed.
FRAME_RATING_KEY = "frames_right"
FRAME_RATING_QUESTION = "Is the frame correctly retrieved?"
FRAME_RATING_OPTIONS = ["No", "Partly correct", "Yes"]
FRAME_RATING_HELP = ("Does the frame shown actually match what you asked "
                     "about?")
# The same question when two or three frames are shown, so the wording
# matches what is on screen.
FRAME_RATING_QUESTION_MANY = "Are the frames correctly retrieved?"
FRAME_RATING_HELP_MANY = ("Do the frames shown actually match what you "
                          "asked about?")

# Asked under the frame question, and only when two or more frames were
# shown, since one frame cannot duplicate itself. The supervisor asked for
# it (8 October 2026) because the system still sometimes shows the same
# slide or scene twice; it is the participants' check on the duplicate
# removal before display.
#
# A question of its own rather than a fourth option to the one above. Two
# frames can show exactly the right moment twice, and one combined
# question would make the participant choose between saying the frames
# were right and saying they repeated. Yes or no rather than a tick box,
# because an empty box cannot tell "no duplicates" from "did not look".
DUPLICATE_RATING_QUESTION = "Are any of the frames duplicates?"
DUPLICATE_RATING_OPTIONS = ["No", "Yes"]
DUPLICATE_RATING_HELP = ("Two or more frames show the same thing, for "
                         "example the same slide or scene twice.")

RATING_ITEMS = [
    ("correctness",
     "How correct is this answer, as far as you can tell?",
     "1 = not at all correct, 5 = completely correct"),
    ("trust",
     "How much do you trust this answer?",
     "1 = not at all, 5 = completely"),
    ("helpfulness",
     "How helpful is it for what you asked?",
     "1 = not helpful, 5 = very helpful"),
]


def _seek_player_to(start_sec: float, label: str,
                    frame_number=None, source: str = "frame_grid"):
    """Jump the player to a moment, scroll to it, and record the click.

    The existing video element is seeked and told to play. It is deliberately
    not rebuilt, because a rebuilt element cannot start itself once the
    viewer has paused, which made every jump after the first one silent.

    The click is also logged, which is how the study measures whether
    participants actually use playback rather than only reporting that they
    would.
    """
    st.session_state.play_label = label
    # From the start of the sentence that leads into the moment.
    _request_play(_lead_in_start(float(start_sec)))
    # The player is above the answer, so move the view there to watch it.
    _request_scroll("player")
    study_logger.log_play_moment(
        session_id=st.session_state.study_session_id,
        query_id=st.session_state.get("last_query_id", ""),
        participant=st.session_state.get("study_participant", "").strip() or "anonymous",
        frame_number=frame_number,
        start_s=start_sec,
        source=source,
    )
    st.rerun()


def _play_inline(frame_key: str, start_sec: float, frame_number=None):
    """Play the video inside a frame's own card, from that moment.

    The supervisor watched a participant click a frame, get carried to the
    player at the top of the page, and lose the answer they were checking
    against. So the video plays where the frame was. The click is logged
    exactly as before, which is how the study measures whether people use
    playback rather than only saying they would. The main player and
    _seek_player_to stay for the source panel.

    The page still does not jump, but it does make room: a card that is
    half under the masthead because of where somebody happened to have
    scrolled is nudged until all of it shows. A card already in view is
    left exactly where it is.
    """
    st.session_state.inline_play = {
        "key": frame_key,
        # From the start of the sentence that leads into the moment.
        "start": _lead_in_start(float(start_sec)),
    }
    _request_scroll("playing")
    study_logger.log_play_moment(
        session_id=st.session_state.study_session_id,
        query_id=st.session_state.get("last_query_id", ""),
        participant=st.session_state.get("study_participant", "").strip() or "anonymous",
        frame_number=frame_number,
        start_s=start_sec,
        source="frame_grid",
    )
    st.rerun()


def _moment_start(meta: dict) -> float:
    """First on-screen second of a frame's content (spans, else timestamp)."""
    spans = meta.get("spans") or []
    if spans:
        return float(spans[0][0])
    return float(meta.get("timestamp_sec", 0.0))


# Never reach further back than the speech window the indexer attaches to a
# frame (AUDIO_WINDOW_SEC in rag/indexer.py). A sentence that began even
# earlier belongs to the content before this one.
MOMENT_MAX_LEAD_SEC = 8.0


@st.cache_data(show_spinner=False, max_entries=16)
def _speech_segments(folder: str) -> list:
    """(start, end) of every spoken segment of a processed video, or []."""
    try:
        with open(os.path.join(folder, "transcription_segments.json"),
                  encoding="utf-8") as fh:
            segs = json.load(fh)
        return [(float(s["start"]), float(s["end"])) for s in segs
                if (s.get("text") or "").strip()]
    except (OSError, ValueError, KeyError, TypeError):
        return []


def _lead_in_start(shown_at: float) -> float:
    """Where playing a moment begins, given the second its content appears.

    A fixed lead-in of 1.5 s still cut sentences in half. On a lecture slide
    that appears at 2:16.8, the sentence introducing it starts at 2:12.4,
    and playback from 2:15 opened with "...till now, to begin with". So it
    now starts where the sentence being spoken at that second starts, never
    more than MOMENT_MAX_LEAD_SEC early, and still MOMENT_LEAD_IN_SEC early
    when nobody is speaking or the video has no transcript.
    """
    start = shown_at - MOMENT_LEAD_IN_SEC
    folder = os.path.dirname(st.session_state.get("demo_video_file") or "")
    for seg_start, seg_end in (_speech_segments(folder) if folder else []):
        if seg_start <= shown_at < seg_end:
            start = min(start, seg_start)
            break
    return max(0.0, shown_at - MOMENT_MAX_LEAD_SEC, start)


# What a participant sees, which is deliberately not the thesis title.
# The thesis is "What's in That Frame" because frames are what the system
# retrieves and what the research is about. A participant is not thinking
# about frames; they are exploring a video and asking it things, so the
# study interface names the thing they are looking at. The supervisor
# suggested the change after the first demo.
APP_TITLE = "What's in That Video"
APP_TITLE_HTML = "What&#39;s in That Video"
AUTHOR = "Md Imdadul Hoque"

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🎥",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ═══════════════════════════════════════════════════════════════
# Colour tokens (kept in one place so they're easy to tune)
# ═══════════════════════════════════════════════════════════════
# One blue family, top to bottom. The previous palette ran three
# unrelated systems at once, a teal and indigo page wash, a blue grey
# masthead band of its own, and eight category pastels spread
# deliberately around the wheel, so nothing dominated and nothing read
# as chosen. Everything below is the same hue at different lightness,
# which leaves the video frames as the only saturated thing on screen.
#
# Names say what a colour is for rather than what it is, because the
# last set was called TEAL and STONE and had stopped being either.

# Surfaces, lightest to most recessed.
SURFACE = "#FFFFFF"        # cards, panels, anything that holds content
SURFACE_SOFT = "#F7FAFD"   # input fields at rest, quiet insets
PAGE_BG = "#F4F7FB"        # the ground the cards sit on
SURFACE_SUNK = "#E9F0F8"   # tab tracks and other recessed rails

# Hairlines.
LINE = "#BFD2E8"           # decorative: card edges, dividers, separators
# The edge of something you are meant to find and click. WCAG 1.4.11 asks
# for 3:1 against what surrounds it, and the old hairline managed 1.4:1,
# so an input field on a white card was a rectangle of very slightly
# different white. This clears 3:1 on every surface in the palette:
# 3.64 on white, 3.48 on the soft input fill, 3.39 on the page.
#
# Card edges are deliberately left out of that rule. A card is identified
# by its fill and its shadow against the page, not by its border, and
# taking every border to 3:1 would put a hard outline around everything
# on the page for no gain in being able to use it.
LINE_CONTROL = "#6389B4"   # inputs, selects, option pills, plain buttons
LINE_STRONG = "#5B7FA9"    # hover and emphasis, a step past a resting edge

# Text. Each of these clears 4.5:1 on SURFACE and on SURFACE_SOFT.
INK = "#0C2440"            # headings and primary text
INK_BODY = "#2C4B6E"       # body copy, labels
# Captions sit on white, on the page, and on the sunk tab rail, and the
# previous value cleared 4.5:1 on the first of those only. This clears it
# on all three: 5.47 on white, 5.09 on the page, 4.76 on the rail.
INK_MUTED = "#526B8C"      # captions, metadata, helper text, placeholders

# Brand. The masthead and the sign in hero are the two dark bands, and
# they are the same two colours so the participant sees one identity
# from the login screen through to the study itself.
BRAND = "#1E3A5F"
BRAND_DEEP = "#12314F"
ON_BRAND = "#FFFFFF"        # text on either dark band
ON_BRAND_MUTED = "#AFC6DE"  # secondary text on either dark band

# Interactive. One accent, used for exactly one thing, the control the
# participant is meant to touch next.
ACCENT = "#2563EB"         # primary buttons, active tab, focus ring
ACCENT_DARK = "#1D4ED8"    # hover and pressed
ACCENT_LINE = "#B9D3F2"    # accent border at rest
ACCENT_TINT = "#E7F0FC"    # accent fill behind text or an icon

# Status colours: the only departures from the blue family, named so the
# departures are deliberate. Green was hardcoded in three places as two
# slightly different values, and amber and red lived only in the sidebar
# chips. Each has a text, a fill and an edge, like the accent does.
SUCCESS = "#065F46"
SUCCESS_TINT = "#E3F7EC"
SUCCESS_LINE = "#A8DEC4"
WARN = "#92400E"
WARN_TINT = "#FEF3C7"
WARN_LINE = "#FDE68A"
ERROR = "#991B1B"
ERROR_TINT = "#FEE2E2"
ERROR_LINE = "#FECACA"

# Per-category accent colours used for video card thumbnails when no
# actual thumbnail is available, and for category badges.
# Fallback prompts so every video offers a useful starting point, even when
# no curated questions were authored for it. Keyed by category; each set is
# written to exercise a different retrieval path (on-screen text, speech,
# visual content, and temporal grounding).
DEFAULT_QUESTIONS = {
    # Keys are matched as a substring of the category name, first match
    # wins. There used to be a "News" key here as well, and because "news"
    # is inside "Documentary and News" and came earlier in this list, the
    # documentary set below was never served. Nothing here may be a
    # substring of another category's name.
    "Lessons and lectures": [
        "What is the main topic of this lesson?",
        "What key terms are defined on the slides or the board?",
        "What steps does the teacher write out or explain?",
        "What conclusion does the lesson reach?",
    ],
    "Sports": [
        "Which moment is ranked number one?",
        "Which players or teams are named on screen?",
        "In which year and competition did this moment happen?",
        "What makes this moment remarkable, according to the narrator?",
    ],
    "Product review": [
        "Which model is being reviewed?",
        "What does the reviewer say it costs?",
        "Which specifications are shown on screen?",
        "What does the reviewer say is its biggest drawback?",
    ],
    "Talks": [
        "What is the speaker's main argument?",
        "What examples does the speaker give?",
        "What text or title appears on the slides?",
        "Where does the speaker state the key idea?",
    ],
    "How-to": [
        "What is being made or fixed in this video?",
        "Which materials, tools or ingredients are listed?",
        "What are the main steps, in order?",
        "Where does the presenter explain the tricky part?",
    ],
    "Documentary and News": [
        "What is this documentary about?",
        "What key facts or figures are mentioned?",
        "What evidence is shown on screen?",
        "Where is the main claim explained?",
    ],
    "Vlog": [
        "Where is the presenter in this video?",
        "What does the presenter say they are doing?",
        "Which places, products or people are named?",
        "What does the presenter recommend?",
    ],
}

# Used when the category has no entry (e.g. a freshly uploaded video).
GENERIC_QUESTIONS = [
    "What is this video about?",
    "Summarise the main points.",
    "What text appears on screen?",
    "Where is the main topic introduced?",
]


# How many suggestions to show. Each indexed video carries five in its
# demo_metadata.json, four the video answers and one it does not, so that
# the abstention behaviour can be reached in a single click.
MAX_SUGGESTIONS = 3


def _suggested_questions(category: str, curated: list) -> list:
    """Curated questions if the video has them, else category defaults.

    Curated sets are written per video by set_suggestions.py, drawn from the
    evaluation question bank. The category defaults below are only reached by
    a freshly uploaded video, which has no curated set yet.

    Three of the five, and not simply the first three. A curated set is
    written as four the video answers and one it cannot, in that order,
    and the last one is the only place a participant can reach a refusal
    without being given the question to type. Taking the first three
    would drop it. Two from the front and the last one keeps the shape of
    the set at a smaller size.
    """
    if curated:
        if len(curated) > MAX_SUGGESTIONS:
            return curated[:MAX_SUGGESTIONS - 1] + [curated[-1]]
        return curated[:MAX_SUGGESTIONS]
    # The fallbacks are generic category questions with no unanswerable
    # entry to protect, so they are simply trimmed.
    for key, questions in DEFAULT_QUESTIONS.items():
        if key.lower() in (category or "").lower():
            return questions[:MAX_SUGGESTIONS]
    return GENERIC_QUESTIONS[:MAX_SUGGESTIONS]


# ── Category identity ────────────────────────────────────────────
# One colour per genre, used on the card badge, the library filter and
# the jump bar so a category looks the same everywhere it appears.
#
# Keyed on a substring rather than on the exact folder name, because the
# corpus folders are named inconsistently. "Cooking Video" and
# "howto_cooking" are the same genre, and an exact-match table silently
# fell through to grey for half of them.
#
# One hue, eight lightnesses. Eight pastels spread around the wheel gave
# every genre its own colour, which worked as a legend and failed as a
# page, because the filter row then held more saturation than the video
# thumbnails underneath it. The ladder runs light to dark in the order
# the categories are listed, so the row reads as a deliberate sequence
# rather than as random tints, and the icon does the identifying that
# hue used to do.
#
# Keyed on a substring rather than on the exact folder name, because the
# corpus folders are named inconsistently. "Cooking Video" and
# "howto_cooking" are the same genre, and an exact-match table silently
# fell through to grey for half of them.
#
# Every fg clears 4.5:1 on its own bg.
def _icon(name: str, cls: str = "") -> str:
    """One Material Symbol as inline HTML.

    Streamlit ships the Material Symbols Rounded face for its own
    ``:material/name:`` shorthand, and the font is reachable from any
    element on the page that names it. So the one icon family that labels
    the tabs and buttons can also sit inside markup the shorthand does not
    reach: the category chips, the evidence header, the empty state. The
    span is aria-hidden because the word beside it is the label.
    """
    extra = f" {cls}" if cls else ""
    return f'<span class="mi{extra}" aria-hidden="true">{name}</span>'


# Seven genres, and the ladder runs broadly in the order of how much text
# they put on screen. Lessons and lectures is far ahead of everything else,
# printed slides and handwriting together. Sports is placed second on a
# guess and has not been measured: its countdowns put a number, a name and
# a club on screen for every item, but that should be checked once the
# videos are indexed and the order moved if the guess was wrong.
CATEGORY_COLOURS = [
    ("lecture",    {"bg": "#EDF3FA", "fg": "#12314F", "line": "#CFE0F2",
                     "icon": "school", "label": "Lessons"}),
    ("sports",     {"bg": "#E1ECF8", "fg": "#12314F", "line": "#C6DCF1",
                     "icon": "sports_soccer", "label": "Sports"}),
    ("product",    {"bg": "#C2D8EE", "fg": "#0C2440", "line": "#A4C3E4",
                     "icon": "reviews", "label": "Product review"}),
    ("talks",      {"bg": "#B2CDE9", "fg": "#0C2440", "line": "#93B9E1",
                     "icon": "mic", "label": "Talks"}),
    ("how-to",     {"bg": "#A1C2E3", "fg": "#0C2440", "line": "#82AFDA",
                     "icon": "handyman", "label": "How-to"}),
    # News and documentary were merged into one category. The needle has
    # to be the whole merged name: "news" and "documentary" are each a
    # substring of it, so a shorter needle would match here by accident
    # from wherever it sat in this list.
    ("documentary and news",
                   {"bg": "#90B7DE", "fg": "#0C2440", "line": "#71A4D5",
                     "icon": "newspaper", "label": "Documentary"}),
    ("vlog",       {"bg": "#80AED9", "fg": "#0C2440", "line": "#629ACF",
                     "icon": "videocam", "label": "Vlog"}),
]

CATEGORY_FALLBACK = {"bg": SURFACE_SOFT, "fg": INK_BODY,
                      "line": LINE, "icon": "videocam", "label": "Video"}


def category_style(name: str) -> dict:
    """Colour, icon and short label for a category, however it is spelled."""
    key = (name or "").lower()
    for needle, style in CATEGORY_COLOURS:
        if needle in key:
            return style
    return CATEGORY_FALLBACK


# The order genres appear in, everywhere they appear. Not alphabetical
# and not the order the folders happen to sit in on disk. It runs from
# the most text-heavy genre to the least, which is the axis RQ1 asks
# about, so a participant working left to right meets the categories in
# the order the thesis discusses them.
CATEGORY_ORDER = ["lecture", "sports", "product", "talks",
                  "how-to", "documentary and news", "vlog"]


def category_rank(name: str) -> int:
    """Position of a category in the fixed running order."""
    key = (name or "").lower()
    for i, needle in enumerate(CATEGORY_ORDER):
        if needle in key:
            return i
    return len(CATEGORY_ORDER)


def category_slug(name: str) -> str:
    """Stable, CSS-safe id for a category, used in Streamlit widget keys."""
    return re.sub(r"[^a-z0-9]+", "", (name or "").lower())[:24] or "other"



# ═══════════════════════════════════════════════════════════════
# Custom CSS — injected once at startup
# ═══════════════════════════════════════════════════════════════
def _build_css() -> str:
    return f"""
<style>
/* ═══ Design tokens ═════════════════════════════════════════ */
/* Every size, radius and shadow below comes from one of these.
   Before this existed the stylesheet carried eleven font sizes
   including 12.5 against 13 and 15 against 15.5, pairs nobody can
   tell apart, so the hierarchy read as noise rather than as levels. */
:root {{
    /* Type scale. Five steps. The two heroes size themselves with
       clamp() so they can breathe with the window, and the three larger
       fixed steps once declared for them were never referenced. */
    --fs-xs:   11px;   /* eyebrows, badges, letterspaced labels */
    --fs-sm:   13px;   /* captions, metadata, helper text */
    --fs-base: 15px;   /* body */
    --fs-md:   19px;   /* card titles, panel titles */
    --fs-lg:   24px;   /* section headings */

    /* Three radii. Small for controls, medium for cards, pill for
       chips. Twelve distinct values were declared before this. */
    --r-sm:   6px;
    --r-md:   12px;
    --r-pill: 999px;

    /* Three elevations. Resting, raised on hover, and floating for
       the one card that sits above the page. */
    /* Navy rather than the old warm near-black. A brown shadow under a
       blue palette is the sort of thing nobody names but everybody
       reads as slightly off. */
    --e-1: 0 1px 2px rgba(12, 36, 64, .06);
    --e-2: 0 6px 16px -6px rgba(12, 36, 64, .14);
    --e-3: 0 18px 48px -28px rgba(12, 36, 64, .35);

    /* Motion. Three durations and one curve. Seven different numbers
       were in use before, none chosen against another. Quick is for
       hover and press, base for a state changing, slow for something
       entering the page. */
    --dur-quick: 120ms;
    --dur-base:  200ms;
    --dur-slow:  320ms;
    --ease: cubic-bezier(.2, .7, .3, 1);
}}

/* ─── Typography ───────────────────────────────────────────── */
html, body, [class*="css"] {{
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI",
                 Roboto, "Helvetica Neue", Arial, sans-serif;
}}

/* ─── Hide developer chrome ────────────────────────────────── */
#MainMenu {{visibility: hidden;}}
footer {{visibility: hidden;}}
header [data-testid="stToolbar"] {{visibility: hidden;}}

/* ═══ Page ground ═══════════════════════════════════════════ */
/* A tinted ground so the white cards sit ON something. Against a flat
   near-white the tiles had no edge to speak of and the page read as one
   undifferentiated sheet. The wash is anchored top-left in teal and
   bottom-right in indigo, the same pair the titles use, kept faint
   enough that frame thumbnails still read truthfully against it. */
.stApp {{
    background: {PAGE_BG};
}}
/* Streamlit's own top bar sits above everything and paints itself
   white, which showed as a hard white rectangle in the top right corner
   against the tinted ground. Everything it contains is developer chrome
   that a participant has no use for. */
[data-testid="stHeader"],
[data-testid="stToolbar"],
[data-testid="stToolbarActions"],
[data-testid="stStatusWidget"] {{
    background: transparent !important;
    box-shadow: none !important;
}}
[data-testid="stDecoration"] {{display: none !important;}}
[data-testid="stHeader"] {{height: 0 !important;}}

/* Cards lift off that ground rather than blending into it. */
[class*="st-key-vidcard_"],
.lab-tabs, div[data-testid="stTabs"] {{
    background: #FFFFFF;
}}

/* ─── Top padding tightening ───────────────────────────────── */
/* Streamlit renamed this container, so the old selector had stopped
   matching and the app was running on Streamlit's default 96px top
   padding, which is what put a strip of page ground above a masthead
   meant to sit at the top of the window. Both selectors are kept so the
   rule survives either version. No max-width here on purpose: the
   content column's width is a layout decision, not a palette one, and
   it is left as Streamlit sizes it. */
section.main > div.block-container,
[data-testid="stMainBlockContainer"] {{
    padding-top: 0 !important;
    padding-bottom: 4rem;
}}

/* ─── Masthead ─────────────────────────────────────────────── */
/* Edge to edge, flush to the top, and dark. It read as a floating tile
   before because it sat inside the 1180 pixel column with page ground
   showing above and on both sides, carried rounded corners and a border
   of its own, which is card grammar, and was tinted a fourth blue on a
   page that already had three. A masthead is not a card. It is the top
   of the page.

   Full bleed without touching layout width, because 100vw counts the
   scrollbar on Windows and overflows by seventeen pixels. A shadow
   spread paints the band past the column edges and the clip keeps that
   paint on its own row. */
.lab-header {{
    position: sticky;
    top: 0;
    z-index: 60;
    background: {BRAND};
    box-shadow: 0 0 0 100vmax {BRAND};
    clip-path: inset(0 -100vmax);
    /* Slimmer than it was (about 145 pixels, now about 100): the mark
       sits beside the name rather than above it. It stays one fixed
       height, for the reason given further down. */
    padding: 18px 0 16px;
    margin-bottom: 16px;
    text-align: center;
}}
/* The session clock: one small label, in the header band while the videos
   are explored and floating in the top corner on the other pages. */
.session-timer {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 5px 12px;
    border-radius: var(--r-pill);
    font-size: var(--fs-sm);
    line-height: 1;
    cursor: default;
}}
.session-timer b {{font-weight: 700;}}
/* At the right of the band, quiet on the brand colour. */
.lab-header .session-timer {{
    position: absolute;
    right: 0;
    top: 50%;
    transform: translateY(-50%);
    background: rgba(255, 255, 255, .12);
    color: {ON_BRAND};
}}
/* Fixed in the top right corner, where Streamlit's own toolbar is hidden,
   on the pages before and after the videos. */
.session-clock-float {{
    position: fixed;
    top: 14px;
    right: 20px;
    z-index: 70;
}}
.session-clock-float .session-timer {{
    background: #FFFFFF;
    color: {INK};
    border: 1px solid {LINE};
    box-shadow: var(--e-1);
}}
/* On a narrow screen it would sit on the title, so it moves under it. */
@media (max-width: 760px) {{
    .lab-header .session-timer {{
        position: static;
        transform: none;
        margin-top: 8px;
    }}
}}
.lab-header .lab-titlerow {{
    display: inline-flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 6px;
}}
/* Plain block, not a column flex. As a flex column the children shrink
   to fit rather than filling the row, so the title wrapped one or two
   words at a time and the masthead grew to 614 pixels. Centring is the
   header's text-align, which needs no flex at all. */
.lab-brand {{display: block;}}

/* Sticky only works within the element's own parent box, and Streamlit
   wraps every markdown block in four nested divs about ninety pixels
   tall, so the header stuck for ninety pixels then left with its
   wrapper. Dissolving those boxes makes it a direct child of the tall
   vertical block. Scoped with :has() so no other markdown is touched. */
[data-testid="stElementContainer"]:has(.lab-header),
[data-testid="stMarkdown"]:has(.lab-header),
[data-testid="stMarkdown"]:has(.lab-header) > div,
[data-testid="stMarkdownContainer"]:has(.lab-header) {{
    display: contents;
}}

.lab-header .lab-logo {{transition: transform var(--dur-base) var(--ease);}}
.lab-header:hover .lab-logo {{transform: rotate(-4deg) scale(1.04);}}
.lab-header .lab-logo {{
    /* A wordmark, so it sizes to its letters instead of being locked to
       a 38px square. Inline-flex rather than flex because the masthead
       centres its children with text-align, which has nothing to centre
       when the child is a full width block. */
    display: inline-flex;
    height: 32px;
    padding: 0 12px;
    margin: 0;
    border-radius: var(--r-sm);
    background: {ACCENT};
    color: {ON_BRAND};
    align-items: center;
    justify-content: center;
    font-size: var(--fs-sm);
    font-weight: 800;
    letter-spacing: .09em;
}}
.lab-header h1.lab-title {{
    /* Streamlit pads h1 inside markdown by about 1.25rem top and 1rem
       bottom, which added 36px of dead space to a masthead that should
       be one line tall. */
    padding: 0 !important;
    font-size: clamp(24px, 2.5vw, 31px);
    font-weight: 800;
    letter-spacing: -.028em;
    line-height: 1.1;
    margin: 0;
    color: {ON_BRAND};
}}
.lab-header .lab-subtitle {{
    font-size: var(--fs-sm);
    font-weight: 500;
    color: {ON_BRAND_MUTED};
    margin: 0;
}}
.lab-header .lab-byline {{
    font-weight: 400;
    opacity: .72;
}}
/* One height, always, and it is the height this band has always had.
   
   It briefly shrank once the page had scrolled, and it could not be made
   to sit still. The band is inside the scrolling container, so taking 78
   pixels out of it takes 78 pixels off the scroll position with it.
   Measured, a scrollTop of 80 became 0 the moment the class went on,
   which is below the threshold that puts the band back, which restores
   the 78 pixels, which carries the scroll past the threshold again. It
   vibrated once per notch of the wheel for as long as you scrolled, and
   a camera pointed at the screen caught both states at once.
   
   Widening the two thresholds only moves where that happens, so the
   changing height is gone rather than tuned. Nothing else about the
   masthead changed: the mark sits above the name, at the size it was.
   Reclaiming the space is worth a second look one day, but not by
   resizing something the scroll position depends on. */
.lab-header .lab-status-row {{
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
}}
.lab-header-left {{
    display: flex; align-items: center; gap: 12px;
}}
.lab-title {{
    font-size: var(--fs-base); font-weight: 500; color: {INK};
    letter-spacing: -0.01em; margin: 0;
}}
.lab-subtitle {{
    font-size: var(--fs-xs); color: {INK_MUTED}; margin: 2px 0 0 0;
}}
.lab-status-row {{
    display: flex; gap: 6px; align-items: center;
}}
.lab-chip {{
    padding: 4px 10px;
    border-radius: var(--r-pill);
    font-size: var(--fs-xs);
    font-weight: 500;
    background: {SURFACE_SOFT};
    color: {INK_BODY};
    border: 1px solid {LINE};
}}
.lab-chip.ok {{
    background: {ACCENT_TINT};
    color: {ACCENT};
    border-color: {ACCENT_LINE};
}}
.lab-chip.warn {{
    background: {WARN_TINT};
    color: {WARN};
    border-color: {WARN_LINE};
}}
.lab-chip.err {{
    background: {ERROR_TINT};
    color: {ERROR};
    border-color: {ERROR_LINE};
}}

/* ─── Icons ────────────────────────────────────────────────── */
/* Emoji were the icons before: a book, a clapperboard, a frying pan.
   They render in whatever face the operating system has, always in
   full colour, at a size that ignores the text beside them, and they
   were the one element on the page outside the palette. These are
   ligatures in the icon face Streamlit already loads, so they take the
   colour and roughly the size of the text they sit in. */
.mi {{
    font-family: "Material Symbols Rounded";
    font-weight: normal;
    font-style: normal;
    font-size: 1.2em;
    line-height: 1;
    letter-spacing: normal;
    text-transform: none;
    display: inline-block;
    white-space: nowrap;
    direction: ltr;
    vertical-align: -0.2em;
    font-feature-settings: "liga";
    -webkit-font-smoothing: antialiased;
    font-variation-settings: "FILL" 0, "wght" 400, "GRAD" 0, "opsz" 24;
}}

/* ─── Step labels ──────────────────────────────────────────── */
.step-label {{
    font-size: var(--fs-sm);
    font-weight: 600;
    color: {INK};
    margin: 22px 0 10px 0;
    padding-bottom: 6px;
    border-bottom: 1px solid {LINE};
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    letter-spacing: 0.01em;
}}
.step-label .step-meta {{
    font-size: var(--fs-xs);
    color: {INK_MUTED};
    font-weight: 400;
    letter-spacing: 0;
}}

/* ─── Native Streamlit tabs → segmented control look ────────── */
.stTabs [data-baseweb="tab-list"] {{
    background: {SURFACE_SUNK};
    padding: 3px;
    border-radius: var(--r-sm);
    gap: 2px;
    border-bottom: none !important;
}}
.stTabs [data-baseweb="tab"] {{
    height: 32px !important;
    padding: 0 14px !important;
    background: transparent !important;
    border-radius: var(--r-sm) !important;
    color: {INK_MUTED} !important;
    font-size: var(--fs-sm) !important;
    font-weight: 500 !important;
}}
.stTabs [data-baseweb="tab"][aria-selected="true"] {{
    /* The accent's one job on this page is to say where you are and
       what to press next, so the selected tab carries it rather than
       being another white rectangle on a white rail. */
    background: {ACCENT} !important;
    color: {ON_BRAND} !important;
    box-shadow: none;
}}
.stTabs [data-baseweb="tab-highlight"] {{display: none !important;}}
.stTabs [data-baseweb="tab-border"] {{display: none !important;}}

/* ─── Radio (used as category filter pills) ────────────────── */
div[role="radiogroup"] {{
    gap: 6px !important;
    /* Streamlit lays a horizontal radio out in a row and lets it overflow.
       Five options like "A few times a month" run past the card at 1280px,
       so the row wraps the way the multi-select pills already do. On a
       vertical radio the container is a column and this changes nothing. */
    flex-wrap: wrap !important;
}}
div[role="radiogroup"] label {{
    background: #FFFFFF !important;
    border: 1px solid {LINE_CONTROL} !important;
    border-radius: var(--r-pill) !important;
    padding: 4px 12px !important;
    margin: 0 !important;
    font-size: var(--fs-sm) !important;
    color: {INK_BODY} !important;
    cursor: pointer !important;
    transition: background var(--dur-quick) var(--ease),
                border-color var(--dur-quick) var(--ease),
                color var(--dur-quick) var(--ease),
                transform var(--dur-quick) var(--ease);
}}
div[role="radiogroup"] label:has(input:checked) {{
    background: {ACCENT} !important;
    color: #FFFFFF !important;
    border-color: {ACCENT} !important;
}}
div[role="radiogroup"] label > div:first-child {{
    display: none !important;  /* hide the radio dot itself */
}}

/* ─── Library ──────────────────────────────────────────────── */
/* One row per category in the All view: the name and count on the left,
   See all on the right, the first cards underneath. */
[class*="st-key-shelf_"] {{
    justify-content: space-between;
    margin: 14px 0 2px;
    padding-bottom: 6px;
    border-bottom: 1px solid {LINE};
}}
.shelf-title {{
    font-size: 16px;
    font-weight: 700;
    color: {INK};
    display: flex;
    align-items: center;
    gap: 6px;
}}
.shelf-count {{
    font-size: var(--fs-sm);
    font-weight: 500;
    color: {INK_MUTED};
    margin-left: 4px;
}}
.st-key-library_tools {{
    align-items: flex-start;
    margin-bottom: 4px;
}}
.st-key-finish_bar {{
    background: {SUCCESS_TINT};
    border: 1px solid {SUCCESS_LINE};
    border-radius: var(--r-md);
    padding: 10px 14px;
    margin: 4px 0 12px;
    justify-content: space-between;
}}
.finish-text {{
    font-size: var(--fs-base);
    color: {INK};
    flex: 1 1 320px;
}}
.finish-text .mi {{
    color: {SUCCESS};
    vertical-align: -4px;
    margin-right: 4px;
}}
.st-key-resume_bar {{
    background: {ACCENT_TINT};
    border: 1px solid {ACCENT_LINE};
    border-radius: var(--r-md);
    padding: 8px 12px;
    margin: 4px 0 10px;
    justify-content: space-between;
}}
.resume-text {{
    font-size: var(--fs-sm);
    color: {INK};
}}
.library-note {{
    font-size: var(--fs-sm);
    color: {INK_MUTED};
    margin: 8px 0 6px;
}}
/* Cards: title clamped to two lines so a row lines up, and a smaller
   button than the page's main actions, since there are many of them. */
.card-title {{
    font-size: 13px;
    font-weight: 600;
    color: {INK};
    line-height: 1.3;
    margin-top: 6px;
    /* Streamlit pulls a markdown block up by 16px at its foot; without
       this the next line overlapped the title's second line. */
    margin-bottom: 16px;
    min-height: 2.6em;
    display: -webkit-box;
    -webkit-line-clamp: 2;
    -webkit-box-orient: vertical;
    overflow: hidden;
}}
.card-meta {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 6px;
    margin-top: 6px;
}}
.card-badge {{
    border: 1px solid;
    padding: 1px 8px;
    border-radius: var(--r-pill);
    font-size: var(--fs-xs);
    font-weight: 600;
    white-space: nowrap;
}}
.card-status {{
    font-size: 11px;
    font-weight: 600;
    white-space: nowrap;
}}
[class*="st-key-vidcard_"] {{
    gap: 6px !important;
}}
[class*="st-key-facts_"] {{
    justify-content: space-between;
    margin-top: -4px;
}}
[class*="st-key-vidcard_"] .stButton > button {{
    min-height: 34px;
    padding-top: 4px;
    padding-bottom: 4px;
}}

/* ─── Buttons ──────────────────────────────────────────────── */
/* Secondary (default) buttons styled as cards */
.stButton > button[kind="secondary"] {{
    background: #FFFFFF;
    color: {INK};
    border: 1px solid {LINE_CONTROL};
    border-radius: var(--r-sm);
    padding: 8px 14px;
    min-height: 40px;
    font-size: var(--fs-sm);
    font-weight: 500;
    transition: background var(--dur-quick) var(--ease),
                border-color var(--dur-quick) var(--ease),
                color var(--dur-quick) var(--ease),
                box-shadow var(--dur-quick) var(--ease),
                transform var(--dur-quick) var(--ease);
    text-align: center;
    justify-content: center;
    line-height: 1.4;
}}
/* List-like buttons stay left aligned. A suggested question and a
   sibling video are entries in a list, and a list is read down its left
   edge. Every other secondary button is an action and centres its label,
   which "Finish session" and "Clear" were not doing before.

   The label has to be caught on Streamlit's own wrapper, not on the
   button. Streamlit puts every button label in a div of its own that is
   "display: flex; justify-content: center; width: 100%", so the label is
   a flex item centred inside a full width box, and text-align on the
   button never reaches it. Any label narrower than its button has always
   sat in the middle regardless of what the button asked for. It shows on
   a wide screen, where a question 377px wide sat in a 596px button with
   110px of nothing on either side. */
[class*="st-key-sug_btn_"] .stButton > button,
[class*="st-key-sib_"] .stButton > button {{
    text-align: left;
    justify-content: flex-start;
    font-weight: 400;
}}
[class*="st-key-sug_btn_"] .stButton > button > div,
[class*="st-key-sib_"] .stButton > button > div {{
    justify-content: flex-start;
}}
.stButton > button[kind="secondary"]:hover {{
    background: {ACCENT_TINT};
    border-color: {ACCENT_LINE};
    color: {INK};
}}
.stButton > button[kind="secondary"]:focus:not(:active) {{
    border-color: {ACCENT};
    box-shadow: 0 0 0 2px {ACCENT_LINE};
}}

.stButton > button[kind="secondary"]:active {{
    transform: translateY(1px) scale(.985);
}}

/* Primary buttons (Get answer, Process, etc.) — solid teal CTA */
.stButton > button[kind="primary"] {{
    background: {ACCENT};
    color: #FFFFFF;
    border: none;
    border-radius: var(--r-sm);
    padding: 9px 16px;
    min-height: 40px;
    font-size: var(--fs-sm);
    font-weight: 600;
    transition: background var(--dur-quick) var(--ease),
                box-shadow var(--dur-quick) var(--ease),
                transform var(--dur-quick) var(--ease);
}}
.stButton > button[kind="primary"]:hover {{
    background: {ACCENT_DARK};
    box-shadow: 0 1px 3px rgba(37, 99, 235, .25);
}}
.stButton > button[kind="primary"]:active {{
    transform: translateY(1px) scale(.985);
}}
.stButton > button[kind="primary"]:disabled {{
    background: {LINE};
    color: {INK_MUTED};
    box-shadow: none;
}}

/* ─── Moment-playback buttons (evidence → video segment) ────── */
/* Streamlit exposes each keyed widget as .st-key-<key>, so the
   playback actions can be styled distinctly from generic buttons. */
[class*="st-key-play_"] .stButton > button,
[class*="st-key-srcplay_"] .stButton > button,
div[class*="st-key-play_"] button,
div[class*="st-key-srcplay_"] button {{
    background: {ACCENT_TINT} !important;
    color: {ACCENT} !important;
    border: 1px solid {ACCENT} !important;
    font-weight: 500 !important;
    text-align: center !important;
    justify-content: center !important;
}}
[class*="st-key-play_"] .stButton > button:hover,
[class*="st-key-srcplay_"] .stButton > button:hover,
div[class*="st-key-play_"] button:hover,
div[class*="st-key-srcplay_"] button:hover {{
    background: {ACCENT} !important;
    color: #FFFFFF !important;
    border-color: {ACCENT} !important;
}}

/* ─── A pressed button looks pressed ───────────────────────── */
/* .mrag-busy is added on pointerdown by _install_click_feedback and
   travels with the element until Streamlit replaces it, which is the
   length of the work the click started. Loading a video takes seconds
   and answering takes longer, and with no change at all in that window a
   participant reasonably presses the button again.

   Deliberately not a spinner. A colour change is read without being
   looked at, and the status panel underneath already narrates what is
   happening once the view has moved to it. */
.stButton > button.mrag-busy,
.stFormSubmitButton > button.mrag-busy {{
    transform: translateY(1px);
    transition: none;
}}
/* The blue call to action goes darker, so it still reads as the active
   thing rather than as a disabled one. */
.stButton > button[kind="primary"].mrag-busy {{
    background: {ACCENT_DARK} !important;
    box-shadow: inset 0 2px 6px rgba(12, 36, 64, .32) !important;
}}
/* And a small ring turning beside the label, because darker alone was
   read as "disabled" by one participant, and because the answer takes
   long enough for a person to wonder whether anything is happening. */
.stButton > button[kind="primary"].mrag-busy::after {{
    content: "";
    display: inline-block;
    width: 12px; height: 12px;
    margin-left: 10px;
    border: 2px solid rgba(255, 255, 255, .4);
    border-top-color: #FFFFFF;
    border-radius: 50%;
    vertical-align: -2px;
    animation: spin .7s linear infinite;
}}
@keyframes spin {{to {{transform: rotate(360deg);}}}}
/* Everything else, the video cards included, fills with the accent tint
   and takes the accent border, which is a clear change from white. */
.stButton > button[kind="secondary"].mrag-busy {{
    background: {ACCENT_TINT} !important;
    border-color: {ACCENT} !important;
    color: {ACCENT} !important;
}}
/* Outlining the whole card as well was tried and removed. The :has()
   selector matches, the rule carries !important, and Chrome still does
   not repaint the card's border from a class added to a button inside
   it. Load this video is a primary button, so it darkens like the rest,
   which is the part that was actually needed. */

/* The browser's way of telling Python the question box was touched. It
   is a real button and it is never seen. */
[class*="st-key-rate_nag_trigger"] {{display: none !important;}}

/* ─── The line that asks for a rating ──────────────────────── */
/* Weight and the accent blue, with no fill behind it. It is an
   instruction rather than a caption, and at caption grey it was read as
   another label, so it is lifted by colour alone. A filled pill here
   read as a button and invited a click that does nothing. */
.rate-prompt {{
    display: block;
    font-size: var(--fs-sm);
    font-weight: 600;
    color: {ACCENT};
    margin-bottom: 10px;
}}
/* Once saved it stops instructing and starts confirming, so it drops to
   the same green the rest of the app uses for a completed thing. */
.rate-prompt.done {{
    color: {SUCCESS};
}}
/* Shown only after somebody has tried to ask the next question without
   rating this one. It is the same line in the same place, so nothing
   moves, and a ring opens and fades once to catch the eye of a person
   who has just been scrolled here from somewhere else. */
.rate-prompt.nag {{
    color: {WARN};
    background: {WARN_TINT};
    border: 1px solid {WARN_LINE};
    border-radius: var(--r-sm);
    padding: 7px 12px;
    animation: nagRing 900ms var(--ease) 1;
}}
@keyframes nagRing {{
    from {{box-shadow: 0 0 0 0 {WARN_LINE};}}
    to   {{box-shadow: 0 0 0 14px rgba(253, 230, 138, 0);}}
}}

/* Streamlit puts a 16 pixel gap between every block, and a frame card
   has two of them: picture to badges to button. The badges are a zero
   height overlay, so that is 32 pixels of nothing between the frame and
   the one control it offers, on a card that was already taller than the
   screen had room for. */
[class*="st-key-evframe_"] {{
    gap: 6px;
}}

/* A retrieved frame is clickable across the whole picture, so it says so
   on hover rather than only the button underneath looking live. */
[class*="st-key-evframe_"] [data-testid="stImage"] {{
    cursor: pointer;
    transition: opacity var(--dur-quick) var(--ease);
}}
[class*="st-key-evframe_"] [data-testid="stImage"]:hover {{
    opacity: .88;
}}

/* ─── The four rating questions, one row ──────────────── */
/* Scoped to the widget keys rather than to the form, because there is no
   form any more: the scales save themselves.

   The questions are different lengths and wrap at different points, so
   every label is pinned to the tallest. Without it the option rows step
   down like a staircase instead of sitting on one line. The anchor
   captions underneath are free to wrap, being below the pills. */
[class*="st-key-rate_"] [data-testid="stWidgetLabel"] {{
    min-height: 3.4em;
    display: flex;
    align-items: flex-end;
}}
[class*="st-key-rate_"] [data-testid="stWidgetLabel"] p {{
    line-height: 1.35;
}}
[class*="st-key-rate_"] div[role="radiogroup"] {{
    margin-top: 4px;
    gap: 5px;
    /* !important because the general pill rule wraps every radio row
       with !important, which is what dropped "5" onto a line of its own
       under 1 to 4 on a laptop with the sidebar open. */
    flex-wrap: nowrap !important;
}}
/* Four questions in a quarter of the width each, so the pills lose the
   padding they could afford at a third. Without nowrap above and the
   tighter padding here, five numbers break onto a second line on a
   laptop and the row stops being a row. */
[class*="st-key-rate_"] div[role="radiogroup"] label {{
    padding-left: 9px !important;
    padding-right: 9px !important;
    min-width: 0;
    flex: 0 0 auto;
}}
/* Once submitted the scales are locked, and Streamlit greys a disabled
   option's text, which left the chosen number faint on its blue fill.
   The choice is what the participant needs to read, so it stays white. */
[class*="st-key-rate_"] div[role="radiogroup"] label:has(input:checked) p {{
    color: #FFFFFF !important;
}}
/* Below about a laptop width the longest question takes a third line
   while the others take two, which drops one set of options half a line
   below the rest. Pinning to three lines there costs nothing, because
   the space is used; pinning to three lines everywhere would leave a
   band of white above every label on the monitor the study runs on. */
@media (max-width: 1450px) {{
    [class*="st-key-rate_"] [data-testid="stWidgetLabel"] {{
        min-height: 4.7em;
    }}
}}

/* ─── The question box ─────────────────────────────────────── */
/* The one control on the page a participant is actually asked to use,
   and it was the same height as a settings field. Given room it reads as
   an invitation to write a sentence rather than a slot to fill in, which
   is what the study needs, because how people phrase a question
   unprompted is part of what RQ3 asks.

   Keyed on the widget rather than on stTextArea, so nothing else on the
   page changes height. The key carries a nonce that Clear increments, so
   the match is on the prefix. */
[class*="st-key-watch_query_input"] textarea {{
    min-height: 88px;
    padding: 14px !important;
    font-size: var(--fs-base) !important;
    line-height: 1.5;
    resize: vertical;
}}
/* Streamlit gives the box a white border on a white fill, which passed
   while it was small and sat under its own label. Taller, an edgeless
   white rectangle on a near-white card reads as blank space with a
   placeholder floating in it. */
[class*="st-key-watch_query_input"] [data-baseweb="textarea"],
[class*="st-key-watch_query_input"] [data-baseweb="base-input"] {{
    background: {SURFACE} !important;
    border: 1px solid {LINE_CONTROL} !important;
    border-radius: var(--r-sm) !important;
    transition: border-color var(--dur-quick) var(--ease),
                box-shadow var(--dur-quick) var(--ease);
}}
[class*="st-key-watch_query_input"] [data-baseweb="textarea"]:hover {{
    border-color: {LINE_STRONG} !important;
}}
[class*="st-key-watch_query_input"] [data-baseweb="textarea"]:focus-within {{
    border-color: {ACCENT} !important;
    box-shadow: 0 0 0 3px {ACCENT_TINT} !important;
}}
/* Streamlit's own hint under a text area says Ctrl+Enter, which is still
   true but is not the instruction this box gives. The placeholder names
   both keys, so a second, different answer underneath only competes. */
[class*="st-key-watch_query_input"] [data-testid="InputInstructions"] {{
    display: none !important;
}}

/* ─── Dropdowns are dropdowns, not text fields ─────────────── */
/* Streamlit builds every selectbox on a BaseWeb combobox, which means a
   real text input sits inside it so the list can be filtered by typing.
   The input is two pixels wide, so nothing about it reads as a field
   except the one thing that does: a full height blinking caret parked
   against the placeholder. On a login form that is asking a participant
   to type something, next to a label that offers a list.

   The caret goes and the input stays. Clicking still opens the list, the
   arrow still says what the control is, and someone navigating by
   keyboard can still type to filter, which is worth keeping. Only the
   thing that lied about the control being typable is removed. */
[data-testid="stSelectbox"] [data-baseweb="select"] input,
[data-testid="stMultiSelect"] [data-baseweb="select"] input {{
    caret-color: transparent !important;
    /* And no focus ring on it either. The input is two pixels wide, so a
       two pixel outline around it draws a short vertical bar in exactly
       the place a caret would be, which is the last thing that still
       looked like a cursor after the caret itself was hidden. Focus is
       still shown, on the field the participant can actually see: the
       parent gets the accent border through :focus-within. */
    outline: none !important;
}}
/* The placeholder sits beside a caret-sized gap, so it reads as
   deliberate rather than as text that has been pushed aside. */
[data-testid="stSelectbox"] [data-baseweb="select"] [aria-hidden="true"] {{
    user-select: none;
}}

/* ─── Every other field, and placeholders ──────────────────── */
/* The question box and the sign in card carry their own rules. This
   catches the rest: the closing questionnaire's two open answers, the
   age field, the dropdowns. Without it a field was a white rectangle on
   a white card with a 1.4:1 edge. */
[data-testid="stTextInput"] [data-baseweb="base-input"],
[data-testid="stNumberInput"] [data-baseweb="base-input"],
[data-testid="stTextArea"] [data-baseweb="textarea"],
[data-testid="stSelectbox"] [data-baseweb="select"] > div:first-child {{
    border: 1px solid {LINE_CONTROL} !important;
    border-radius: var(--r-sm) !important;
    transition: border-color var(--dur-quick) var(--ease),
                box-shadow var(--dur-quick) var(--ease);
}}
[data-testid="stTextInput"] [data-baseweb="base-input"]:hover,
[data-testid="stNumberInput"] [data-baseweb="base-input"]:hover,
[data-testid="stTextArea"] [data-baseweb="textarea"]:hover,
[data-testid="stSelectbox"] [data-baseweb="select"] > div:first-child:hover {{
    border-color: {LINE_STRONG} !important;
}}
/* A placeholder is an instruction, so it has to be readable. The token
   meant for it was declared and never referenced, which left these
   falling through to Streamlit's own grey at about 2.6:1. */
input::placeholder,
textarea::placeholder {{
    color: {INK_MUTED} !important;
    opacity: 1 !important;
}}

/* ─── Containers (borders look softer) ─────────────────────── */
[data-testid="stVerticalBlockBorderWrapper"] {{
    border-color: {LINE} !important;
    border-radius: var(--r-md) !important;
}}

/* ─── Answer card ──────────────────────────────────────────── */
.answer-bubble {{
    display: flex; gap: 10px; align-items: flex-start;
}}
.answer-avatar {{
    /* The mark reads MRAG, so it is a wordmark rather than a circle with
       one letter in it. Both marks in this exchange are pinned to the same
       width, because the question and the answer sit in a column each and
       a wider mark on one of them would step their text out of line. */
    width: 46px; height: 24px;
    background: {ACCENT_TINT};
    border-radius: var(--r-pill);
    display: flex; align-items: center; justify-content: center;
    color: {ACCENT};
    font-weight: 700;
    font-size: var(--fs-xs);
    letter-spacing: .07em;
    flex-shrink: 0;
    margin-top: 2px;
}}
.answer-content {{ flex: 1; }}
.answer-meta-row {{
    display: flex; gap: 8px; align-items: center;
    margin-bottom: 6px;
}}
.answer-label {{
    font-size: var(--fs-xs); color: {INK_MUTED};
}}
.answer-tag {{
    background: {SURFACE_SUNK};
    color: {INK_BODY};
    padding: 1px 7px;
    border-radius: var(--r-sm);
    font-size: var(--fs-xs);
}}
.answer-text {{
    font-size: var(--fs-base);
    color: {INK};
    line-height: 1.6;
}}
.user-bubble {{
    display: flex; gap: 10px; align-items: flex-start;
    margin-bottom: 14px;
    padding-bottom: 14px;
    border-bottom: 1px solid {LINE};
}}
.user-avatar {{
    /* Same width as the model's mark opposite it, see .answer-avatar. */
    width: 46px; height: 24px;
    background: {SURFACE_SUNK};
    border-radius: var(--r-pill);
    display: flex; align-items: center; justify-content: center;
    font-size: var(--fs-sm);
    flex-shrink: 0;
    margin-top: 2px;
}}
.user-content {{ flex: 1; }}
.user-text {{
    font-size: var(--fs-sm);
    color: {INK};
}}

/* ─── Frame caption pill ───────────────────────────────────── */
.frame-caption {{
    display: inline-block;
    background: {ACCENT_TINT};
    color: {ACCENT};
    padding: 2px 8px;
    border-radius: var(--r-sm);
    font-size: var(--fs-xs);
    font-weight: 500;
    margin-top: 6px;
    margin-bottom: 4px;
    letter-spacing: 0.01em;
}}

/* ─── Retrieved frames + video player surfaces ─────────────── */
/* The evidence frames are the core output of the system, so they get
   a defined surface rather than sitting bare on the page. */
[data-testid="stImage"] img {{
    border-radius: var(--r-sm);
    border: 1px solid {LINE};
    transition: box-shadow var(--dur-quick) var(--ease),
                border-color var(--dur-quick) var(--ease);
}}
[data-testid="stImage"] img:hover {{
    border-color: {ACCENT_LINE};
    box-shadow: var(--e-2);
}}
[data-testid="stVideo"] video {{
    border-radius: var(--r-md);
    background: #000000;
}}

/* ─── Suggested question hint ──────────────────────────────── */
.suggest-hint {{
    display: flex; align-items: center; gap: 6px;
    margin-bottom: 4px;
}}
.suggest-hint-icon {{
    font-size: var(--fs-base);
}}
.suggest-hint-label {{
    font-size: var(--fs-xs);
    font-weight: 600;
    color: {INK_BODY};
    text-transform: uppercase;
    letter-spacing: 0.04em;
}}
.suggest-hint-desc {{
    font-size: var(--fs-xs);
    color: {INK_MUTED};
    line-height: 1.45;
    margin: 0 0 8px 0;
}}

/* ─── The video's name, under the video ────────────────────── */
.video-title-block {{
    margin: 14px 0 0;
}}
h3.video-title {{
    /* The name first and the genre under it. The genre is a label on the
       name, so it reads as one when it follows, and led as a badge it was
       announcing itself ahead of the thing it describes.

       Sized to the video it sits under rather than to the chips below it.
       At 19px against a player some 780 pixels wide it read as a caption
       on the metadata rather than as the title of what you are watching.
       This is the same step as the section heading above, which is the
       only other thing on the page competing to name where you are.

       Streamlit pads headings inside markdown, so the padding is zeroed
       or a gap opens between the video and its own title. */
    padding: 0 !important;
    margin: 0 0 7px !important;
    font-size: var(--fs-lg);
    font-weight: 700;
    letter-spacing: -.02em;
    line-height: 1.25;
    color: {INK};
}}
.video-title-cat {{
    display: inline-block;
    font-size: var(--fs-xs);
    font-weight: 600;
    padding: 3px 10px;
    border-radius: var(--r-pill);
    border: 1px solid transparent;
}}

/* ─── Video metadata chips strip ───────────────────────────── */
.video-meta-strip {{
    display: flex; gap: 6px; flex-wrap: wrap;
    margin-top: 8px;
}}
.video-meta-chip {{
    background: {SURFACE_SUNK};
    color: {INK_BODY};
    padding: 3px 9px;
    border-radius: var(--r-sm);
    font-size: var(--fs-xs);
}}

/* ─── Sidebar look ─────────────────────────────────────────── */
section[data-testid="stSidebar"] {{
    background: #FFFFFF;
    border-right: 1px solid {LINE};
}}
section[data-testid="stSidebar"] hr {{
    margin: 0.6rem 0;
}}
section[data-testid="stSidebar"] .lab-chip {{
    margin: 3px 0;
    display: inline-flex;
    align-items: center;
    gap: 5px;
}}

/* ═══ Video cards ═══════════════════════════════════════════ */
/* The running time sits on the thumbnail. Streamlit gives st.image no
   slot for an overlay, so the card is positioned and the chip is placed
   against it, with the markdown that carries it collapsed to zero height
   so it does not push the badge row down. */
.card-duration {{
    position: absolute;
    right: 10px;
    font-size: var(--fs-xs);
    font-weight: 600;
    font-variant-numeric: tabular-nums;
    color: #FFFFFF;
    background: rgba(20, 18, 17, .78);
    border-radius: var(--r-pill);
    padding: 3px 9px;
    transform: translateY(-34px);
    pointer-events: none;
    z-index: 2;
}}
[class*="st-key-vidcard_"] [data-testid="stMarkdown"]:has(.card-duration) {{
    height: 0;
    overflow: visible;
}}
[class*="st-key-vidcard_"] [data-testid="stElementContainer"]:has(.card-duration) {{
    position: static;
}}
[class*="st-key-vidcard_"] {{position: relative;}}

/* Thumbnails are frames pulled straight from the videos, so they
   arrive in whatever shape the source was shot in. Measured across
   the fifteen cards that meant three aspect ratios, 1.77, 1.89 and
   1.33, heights of 174, 185 and 246 pixels, and card heights that
   varied by 73 pixels down a row. Forcing one ratio and cropping to
   fill is what makes the grid read as a grid. */
[class*="st-key-vidcard_"] [data-testid="stImage"] img {{
    aspect-ratio: 16 / 9;
    object-fit: cover;
    width: 100%;
    border-radius: var(--r-sm);
    display: block;
}}

/* The card itself. It is a target, so it should behave like one. */
[class*="st-key-vidcard_"] {{
    border-radius: var(--r-md) !important;
    box-shadow: 0 1px 2px rgba(12,36,64,.05), 0 8px 20px -14px rgba(12,36,64,.30);
    transition: box-shadow var(--dur-base) var(--ease),
                transform var(--dur-base) var(--ease),
                border-color var(--dur-base) var(--ease);
}}
[class*="st-key-vidcard_"]:hover {{
    box-shadow: var(--e-2);
    transform: translateY(-2px);
    border-color: {ACCENT_LINE} !important;
}}

/* ═══ Evidence strip ════════════════════════════════════════ */
.evidence-head {{
    display: flex;
    align-items: baseline;
    gap: 10px;
    margin: 18px 0 10px;
    padding-bottom: 8px;
    border-bottom: 1px solid {LINE};
}}
.evidence-title {{
    font-size: var(--fs-xs);
    font-weight: 700;
    letter-spacing: .13em;
    text-transform: uppercase;
    color: {ACCENT};
}}
.evidence-count {{
    font-size: var(--fs-sm);
    color: {INK_MUTED};
    margin-left: auto;
}}

/* Each frame is a keyed container so the rank and timestamp can sit
   on the picture. st.image offers no slot for an overlay. */
[class*="st-key-evframe_"] {{position: relative;}}
[class*="st-key-evframe_"] {{
    max-width: 520px;
    margin: 0 auto;
}}
[class*="st-key-evframe_"] [data-testid="stImage"] img {{
    aspect-ratio: 16 / 9;
    object-fit: cover;
    width: 100%;
    border-radius: var(--r-sm);
    display: block;
    border: 1px solid {LINE};
}}
.frame-rank, .frame-stamp {{
    position: absolute;
    top: 8px;
    font-size: var(--fs-xs);
    font-weight: 600;
    line-height: 1;
    color: #FFFFFF;
    background: rgba(20, 18, 17, .74);
    border-radius: var(--r-pill);
    pointer-events: none;
}}
.frame-rank {{
    left: 8px;
    width: 20px; height: 20px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
}}
.frame-stamp {{
    right: 8px;
    padding: 4px 9px;
    font-variant-numeric: tabular-nums;
}}
/* The markdown that carries them takes no vertical space of its own,
   so the button sits directly under the picture. Its element container
   is also forced static: Streamlit sets that to position relative, which
   makes it the containing block and drops both badges below the image
   instead of onto it. */
[class*="st-key-evframe_"] [data-testid="stMarkdown"]:has(.frame-rank) {{
    height: 0;
    overflow: visible;
}}
[class*="st-key-evframe_"] [data-testid="stElementContainer"]:has(.frame-rank) {{
    position: static;
}}
[class*="st-key-evframe_"] .stButton > button {{
    margin-top: 8px;
    font-size: var(--fs-sm) !important;
    text-align: center;
}}

.answer-list {{
    margin: 6px 0 10px;
    padding-left: 22px;
}}
.answer-list li {{
    margin: 3px 0;
    line-height: 1.6;
}}
.answer-list li::marker {{color: {ACCENT};}}

/* ═══ Abstention ════════════════════════════════════════════ */
.abstain {{
    display: flex;
    gap: 14px;
    align-items: flex-start;
    margin: 16px 0 4px;
    padding: 16px 18px;
    background: {SURFACE_SOFT};
    border: 1px dashed {LINE_STRONG};
    border-radius: var(--r-md);
}}
.abstain-mark {{
    flex: 0 0 32px;
    width: 32px; height: 32px;
    border-radius: 50%;
    background: #FFFFFF;
    border: 1px solid {LINE};
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: var(--fs-md);
    color: {INK_MUTED};
}}
.abstain > div:last-child {{flex: 1 1 auto; min-width: 0;}}
.abstain-title {{
    font-size: var(--fs-base);
    font-weight: 600;
    color: {INK};
    margin-bottom: 3px;
}}
.abstain-body {{
    font-size: var(--fs-sm);
    color: {INK_MUTED};
    line-height: 1.55;
    max-width: 62ch;
}}

/* ═══ Arrival and focus ═════════════════════════════════════ */
/* An answer takes twenty to forty seconds, so when it lands it should
   look like it landed rather than blink into place. The frames rise in
   staggered by column, which also reads as their ranking order. */
@keyframes riseIn {{
    from {{opacity: 0; transform: translateY(8px);}}
    to   {{opacity: 1; transform: none;}}
}}
[class*="st-key-evframe_"] {{animation: riseIn var(--dur-slow) var(--ease) both;}}
[data-testid="stColumn"]:nth-child(2) [class*="st-key-evframe_"] {{animation-delay: 70ms;}}
[data-testid="stColumn"]:nth-child(3) [class*="st-key-evframe_"] {{animation-delay: 140ms;}}
.answer-bubble, .abstain {{animation: riseIn var(--dur-slow) var(--ease) both;}}

/* Progress panel while the answer is being worked out. */
.stages {{display: flex; flex-direction: column; gap: 7px; margin: 2px 0;}}
.stage {{
    display: flex;
    align-items: center;
    gap: 10px;
    font-size: var(--fs-sm);
    color: {INK_MUTED};
}}
.stage.now {{color: {INK}; font-weight: 600;}}
.stage.done {{color: {SUCCESS};}}
.stage .mi {{font-size: 18px; width: 18px;}}
.stage-spin, .stage-dot {{
    width: 16px;
    height: 16px;
    flex: 0 0 16px;
    margin: 0 1px;
    border-radius: 50%;
    border: 2px solid {LINE_CONTROL};
}}
.stage-spin {{
    border-color: {ACCENT_LINE};
    border-top-color: {ACCENT};
    animation: stageSpin .8s linear infinite;
}}
@keyframes stageSpin {{to {{transform: rotate(360deg);}}}}
.stage-time {{
    margin-left: 4px;
    font-variant-numeric: tabular-nums;
    color: {INK_MUTED};
}}

/* Session progress beside the step heading. */
.progress-line {{
    display: flex;
    flex-direction: column;
    align-items: flex-end;
    gap: 5px;
}}
.progress-bar {{display: flex; gap: 4px;}}
.progress-bar .seg {{
    width: 38px;
    height: 7px;
    border-radius: 4px;
    background: {LINE};
}}
.progress-bar .seg.done {{background: {SUCCESS};}}
.progress-bar .seg.now {{background: {ACCENT};}}
.progress-bar .seg.used {{background: {ACCENT_LINE};}}
.progress-text {{
    font-size: var(--fs-sm);
    color: {INK_MUTED};
    white-space: nowrap;
}}
.progress-text b {{color: {INK}; font-weight: 600;}}
.section-head.slim {{align-items: center; flex-wrap: nowrap;}}
/* The guide sentence gives way to the progress line rather than pushing
   it off the right edge, as it did at 1440 with the sidebar open. */
.section-head.slim .section-lead {{flex: 1 1 auto; min-width: 0;}}
.section-head.slim .section-guide {{white-space: normal;}}
.section-head .progress-line {{flex: 0 0 auto;}}
[data-testid="stStatusWidget"], div[data-testid="stExpander"]:has([data-testid="stStatusWidget"]) {{
    border-radius: var(--r-md) !important;
}}

/* Keyboard focus. The study may put someone in front of this who tabs
   rather than clicks, and Streamlit's default ring is easy to lose. */
button:focus-visible,
[role="radiogroup"] label:focus-within,
input:focus-visible,
summary:focus-visible {{
    outline: 2px solid {ACCENT} !important;
    outline-offset: 2px !important;
}}


/* One switch for all of it. Three separate blocks covered some of the
   motion and missed the hover, press and logo transitions; a person who
   has asked their operating system for less movement gets none of it,
   and every state change still happens, in a millisecond. */
@media (prefers-reduced-motion: reduce) {{
    *, *::before, *::after {{
        animation-duration: 1ms !important;
        animation-iteration-count: 1 !important;
        transition-duration: 1ms !important;
    }}
}}

/* ═══ While the answer is being made ═══════════════════════ */
/* The shape of what is coming, where it will appear, with a slow sheen
   across it. A spinner says "wait"; this says what to wait for and where
   to look, which is the moment participants most often scrolled off to
   find something else. */
.skel {{margin: 10px 0 4px;}}
.skel-bubble {{
    display: flex; gap: 10px; align-items: flex-start;
    background: #FFFFFF;
    border: 1px solid {LINE};
    border-radius: var(--r-md);
    padding: 14px 16px;
}}
.skel-avatar {{width: 46px; height: 24px; border-radius: var(--r-pill); flex: 0 0 46px;}}
.skel-lines {{flex: 1 1 auto; display: flex; flex-direction: column; gap: 9px; padding-top: 5px;}}
.skel-lines i {{display: block; height: 11px; border-radius: 4px;}}
.skel-frames {{display: flex; gap: 12px; margin-top: 12px;}}
.skel-frames > div {{flex: 1 1 0; aspect-ratio: 16 / 9; border-radius: var(--r-sm);}}
.skel-avatar, .skel-lines i, .skel-frames > div {{
    background: linear-gradient(90deg, {SURFACE_SUNK} 0%, {SURFACE_SOFT} 45%,
                                {SURFACE_SUNK} 90%);
    background-size: 220% 100%;
    animation: sheen 1.4s var(--ease) infinite;
}}
@keyframes sheen {{
    from {{background-position: 120% 0;}}
    to   {{background-position: -120% 0;}}
}}

/* ═══ Depth and response ════════════════════════════════════ */
/* The thumbnail grows a little inside its own frame on hover. The card
   is a link to a video, and a still that drifts is the cheapest way to
   say so without adding a play button that does not play anything. */
[class*="st-key-vidcard_"] [data-testid="stImage"] {{
    overflow: hidden;
    border-radius: var(--r-sm);
}}
[class*="st-key-vidcard_"] [data-testid="stImage"] img {{
    transition: transform var(--dur-slow) var(--ease);
}}
[class*="st-key-vidcard_"]:hover [data-testid="stImage"] img {{
    transform: scale(1.045);
}}

/* Buttons acknowledge the press. Without it a click that starts a
   thirty second answer feels like nothing happened. */
.stButton > button, .stFormSubmitButton > button {{
    transition: transform var(--dur-quick) var(--ease),
                box-shadow var(--dur-quick) var(--ease),
                border-color var(--dur-quick) var(--ease),
                background var(--dur-quick) var(--ease);
}}
.stButton > button:active, .stFormSubmitButton > button:active {{
    transform: translateY(1px) scale(.985);
}}
.stButton > button[kind="primary"], .stFormSubmitButton > button {{
    box-shadow: 0 1px 2px rgba(37, 99, 235, .22);
}}
.stButton > button[kind="primary"]:hover, .stFormSubmitButton > button:hover {{
    box-shadow: 0 6px 16px -6px rgba(37, 99, 235, .45);
}}

/* ═══ Footer ════════════════════════════════════════════════ */
.lab-footer {{
    margin: 56px 0 0;
    padding-top: 30px;
    border-top: 1px solid {LINE};
    color: {INK_MUTED};
    font-size: var(--fs-sm);
}}
.lab-footer-grid {{
    display: grid;
    grid-template-columns: 1.6fr 1fr 1fr;
    gap: 34px;
}}
@media (max-width: 760px) {{
    .lab-footer-grid {{grid-template-columns: 1fr; gap: 22px;}}
}}
.lab-footer-title {{
    font-size: var(--fs-base);
    font-weight: 700;
    letter-spacing: -.015em;
    margin-bottom: 6px;
    color: {INK};
}}
.lab-footer p {{margin: 0; max-width: 44ch; line-height: 1.6;}}
.lab-footer-head {{
    font-size: var(--fs-xs);
    font-weight: 700;
    letter-spacing: .13em;
    text-transform: uppercase;
    color: {INK_BODY};
    margin-bottom: 8px;
}}
.lab-footer ul {{list-style: none; margin: 0; padding: 0;}}
.lab-footer li {{margin: 4px 0; line-height: 1.5;}}
.lab-footer li b {{color: {INK}; font-weight: 600;}}
.lab-footer-rule {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    margin-top: 26px;
    padding: 14px 0 30px;
    border-top: 1px solid {LINE};
    font-size: var(--fs-xs);
    opacity: .9;
}}
.lab-footer-mark {{
    height: 24px;
    padding: 0 9px;
    flex: 0 0 auto;
    letter-spacing: .09em;
    border-radius: var(--r-sm);
    background: {BRAND};
    color: {ON_BRAND};
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-weight: 800;
    font-size: var(--fs-xs);
    opacity: .9;
}}

/* ─── Avoid Streamlit's empty whitespace blocks ────────────── */
.element-container:empty {{display: none;}}

/* ═══ Sign in, one tile ═════════════════════════════════════ */
/* Brand on top, form underneath, in a single container. A split panel
   had to keep both halves the same height, and Streamlit's wrappers
   swallow a stubborn fourteen pixels between a column and the div
   inside it, so the two sides never quite met however the height was
   applied. One container cannot disagree with itself. */
.st-key-signincard {{
    background: #FFFFFF;
    border: 1px solid {LINE};
    border-radius: var(--r-md);
    box-shadow: var(--e-3);
    overflow: hidden;
    margin-top: 24px;
}}

/* The hero bleeds to the card edges, so the card carries no padding of
   its own and each band pads itself. */
.signin-hero {{
    /* The same flat navy as the masthead, so a participant who signs
       in and lands on the study sees one identity rather than two. */
    background: {BRAND};
    padding: 30px 34px 26px;
}}
.signin-hero .signin-eyebrow {{
    font-size: var(--fs-xs);
    font-weight: 700;
    letter-spacing: .16em;
    text-transform: uppercase;
    color: rgba(255, 255, 255, .68);
}}
.signin-hero h1.signin-title {{
    font-size: clamp(28px, 3vw, 38px);
    font-weight: 800;
    line-height: 1.06;
    letter-spacing: -.025em;
    margin: 10px 0 8px;
    color: #FFFFFF;
}}
.signin-hero p.signin-sub {{
    color: rgba(255, 255, 255, .82);
    font-size: var(--fs-base);
    line-height: 1.55;
    max-width: 58ch;
    margin: 0;
}}
.signin-chips {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 18px;
}}
/* Direct children only. The tick inside each chip is a span as well,
   and without the child combinator it took the chip's own padding and
   border and drew as a second, smaller pill inside the circle. */
.signin-chips > span {{
    display: inline-flex;
    align-items: center;
    gap: 7px;
    font-size: var(--fs-sm);
    color: rgba(255, 255, 255, .90);
    background: rgba(255, 255, 255, .12);
    border: 1px solid rgba(255, 255, 255, .22);
    border-radius: var(--r-pill);
    padding: 5px 12px 5px 8px;
}}
.signin-chips i {{
    font-style: normal;
    width: 16px; height: 16px;
    border-radius: 50%;
    background: rgba(255, 255, 255, .22);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 10px;
}}

.signin-formhead {{padding: 22px 34px 0;}}
.st-key-signincard .st-key-signinform {{
    border: none !important;
    background: transparent !important;
    padding: 10px 34px 24px !important;
}}
.st-key-signincard [data-testid="stExpander"] {{margin: 0 34px 22px;}}

/* Fields read as places to type rather than as gaps in the card. */
/* :not([role="combobox"]) matters more than it looks. A Streamlit
   selectbox contains a real text input, four pixels wide, sitting on top
   of the placeholder so the list can be filtered by typing. Styling it
   as a field painted a four pixel white box with its own border across
   the first letter, which is what turned "Select" into "$elect" in both
   dropdowns. The visible part of a selectbox is the div below, not the
   input, so the input is left alone. */
.st-key-signincard input:not([role="combobox"]),
.st-key-signincard [data-baseweb="select"] > div:first-child {{
    background: {SURFACE_SOFT} !important;
    border: 1px solid {LINE_CONTROL} !important;
    border-radius: var(--r-sm) !important;
    transition: border-color var(--dur-quick) var(--ease),
                box-shadow var(--dur-quick) var(--ease),
                background var(--dur-quick) var(--ease);
}}
.st-key-signincard input:not([role="combobox"]):hover,
.st-key-signincard [data-baseweb="select"] > div:first-child:hover {{
    border-color: {LINE_STRONG} !important;
}}
.st-key-signincard input:not([role="combobox"]):focus,
.st-key-signincard [data-baseweb="select"] > div:first-child:focus-within {{
    background: #FFFFFF !important;
    border-color: {ACCENT} !important;
    box-shadow: 0 0 0 3px {ACCENT_TINT} !important;
}}
.st-key-signincard label p {{
    font-size: var(--fs-sm) !important;
    font-weight: 600 !important;
    color: {INK_BODY} !important;
}}
/* Consent is a decision, not another detail, so it sits apart. */
.st-key-signincard [data-testid="stCheckbox"] {{
    background: {SURFACE_SOFT};
    border: 1px solid {LINE};
    border-radius: var(--r-sm);
    padding: 11px 13px;
    margin-top: 4px;
}}
.st-key-signincard .st-key-signin_continue button {{
    border-radius: var(--r-sm) !important;
    font-weight: 600 !important;
    font-size: var(--fs-base) !important;
    padding: 11px 0 !important;
    margin-top: 12px;
}}

.signin-form {{padding: 34px 32px 26px;}}
.signin-form-title {{
    font-size: var(--fs-lg);
    font-weight: 700;
    color: {INK};
    letter-spacing: -.015em;
    margin: 0 0 4px;
}}
.signin-form-note {{
    font-size: var(--fs-sm);
    color: {INK_MUTED};
    margin: 0 0 4px;
}}

/* ═══ Privacy block on sign in ══════════════════════════════ */
/* The same soft tile as the consent box under it, so the two read as
   one thing: here is what is collected, here is where you agree. */
.privacy-box {{
    background: {SURFACE_SOFT};
    border: 1px solid {LINE};
    border-radius: var(--r-sm);
    padding: 12px 14px 6px;
    margin-top: 10px;
}}
.privacy-title {{
    font-size: var(--fs-sm);
    font-weight: 700;
    color: {INK};
    margin-bottom: 6px;
}}
.privacy-box ul {{margin: 0; padding-left: 18px;}}
.privacy-box li {{
    font-size: var(--fs-sm);
    color: {INK_BODY};
    line-height: 1.5;
    margin-bottom: 5px;
}}
/* The policy opens from a link, not a button: a third button on the
   card would compete with Continue. */
.st-key-signincard .st-key-privacy_link button {{
    padding: 2px 0 !important;
    min-height: 0 !important;
    font-size: var(--fs-sm) !important;
    font-weight: 600 !important;
    color: {ACCENT} !important;
    background: transparent !important;
    border: 0 !important;
    text-decoration: underline;
    text-underline-offset: 3px;
}}
.st-key-signincard .st-key-privacy_link {{margin: 2px 0 4px;}}

/* ═══ Closing questionnaire and goodbye ═════════════════════ */
.closing-legend {{
    font-size: var(--fs-sm);
    font-weight: 600;
    color: {ACCENT};
    margin: 6px 0 10px;
}}
/* The closing page is read by someone tired at the end of a session, so
   its text is set at body size and up rather than as small captions. */
.closing-part {{
    font-size: 18px;
    font-weight: 700;
    color: {INK};
    margin: 8px 0 4px;
}}
.closing-instr {{
    font-size: var(--fs-base);
    color: {INK_BODY};
    margin: 0 0 18px;
}}
/* A block of word pairs, held to a width at which the seven circles sit
   close together. On a wide screen they had spread about 85 pixels
   apart, and a row no longer read as one scale. */
[class*="st-key-ueqblock_"] {{
    max-width: 640px;
}}
/* Sub-heading for the two blocks of word pairs in part 2: a small accent
   label with a rule under it, so the switch between blocks is seen. */
.closing-sub {{
    font-size: var(--fs-sm);
    font-weight: 700;
    letter-spacing: .04em;
    text-transform: uppercase;
    color: {ACCENT};
    border-bottom: 1px solid {LINE};
    padding-bottom: 4px;
    margin: 4px 0 8px;
}}
.closing-q {{
    font-size: 16px;
    font-weight: 600;
    color: {INK};
    line-height: 1.4;
    margin: 6px 0 2px;
}}
.closing-hint {{
    font-size: var(--fs-sm);
    color: {INK_MUTED};
    margin: 0 0 6px;
}}
/* An agreement row is five points on a line. The line fills from the
   first point to the chosen one, so a row reads as a position on a
   scale rather than five separate buttons, and the chosen point swells
   for a beat so the click is seen to land. Fill widths are arithmetic
   on the fixed point width and gap, which is why both are pinned. */
/* UEQ-S: seven equal circles between two opposite words. No numbers are
   shown, because a number on each point turns a semantic differential into
   a rating scale. The number stays in the markup, clipped out of sight, so
   a screen reader still reads it. One line always: the seven points are
   the scale, and a wrapped row would split it. */
[class*="st-key-ueq_"] div[role="radiogroup"] {{
    flex-wrap: nowrap !important;
    width: 100% !important;
    justify-content: space-between;
    gap: 6px !important;
}}
[class*="st-key-ueq_"] div[role="radiogroup"] label {{
    position: relative;
    width: 28px;
    min-width: 28px;
    height: 28px;
    padding: 0 !important;
    border-radius: 50% !important;
    justify-content: center;
}}
[class*="st-key-ueq_"] div[role="radiogroup"] label > div:last-child {{
    position: absolute !important;
    width: 1px !important;
    height: 1px !important;
    overflow: hidden;
    clip: rect(0 0 0 0);
    clip-path: inset(50%);
    white-space: nowrap;
}}
/* NASA-TLX as a line to click: the official 21 points, 0 to 100 in steps
   of 5, drawn as one line with a small tick at each point and nothing
   chosen. A click places a round marker on the nearest point and fills
   the line up to it; another click moves it. Underneath it is the same
   radio as before, each option an equal slice of the line, so the stored
   value and the required check do not change. The middle tick is taller,
   as the paper form marks its midpoint, and the value stays in the markup
   for screen readers. Each slice draws its own piece of the line, grey or
   filled, so the two can never sit at different heights; the first and
   last slices draw only their inner half, so the line runs from the first
   point to the last. */
[class*="st-key-tlx_"] div[role="radiogroup"] {{
    position: relative;
    flex-wrap: nowrap !important;
    gap: 0 !important;
    width: 100% !important;
    height: 38px;
    align-items: stretch;
    /* Dragged, not scrolled: a sideways press moves the marker, and an
       up or down swipe still scrolls the page on a touch screen. */
    touch-action: pan-y;
    user-select: none;
}}
[class*="st-key-tlx_"] div[role="radiogroup"] label {{
    position: relative;
    flex: 1 1 0;
    min-width: 0;
    height: 38px;
    padding: 0 !important;
    border: none !important;
    border-radius: 0 !important;
    background: linear-gradient({LINE}, {LINE}) center / 100% 4px
                no-repeat !important;
    justify-content: center;
}}
[class*="st-key-tlx_"] div[role="radiogroup"] label:first-child {{
    background: linear-gradient({LINE}, {LINE}) right center / 50% 4px
                no-repeat !important;
}}
[class*="st-key-tlx_"] div[role="radiogroup"] label:last-child {{
    background: linear-gradient({LINE}, {LINE}) left center / 50% 4px
                no-repeat !important;
}}
[class*="st-key-tlx_"] div[role="radiogroup"] label::before {{
    content: "";
    position: absolute;
    left: 50%;
    top: 50%;
    width: 2px;
    height: 12px;
    margin: -6px 0 0 -1px;
    border-radius: 1px;
    background: {LINE_CONTROL};
}}
[class*="st-key-tlx_"] div[role="radiogroup"] label:nth-child(11)::before {{
    height: 20px;
    margin-top: -10px;
}}
/* The line fills from the start to the choice: whole slices before it,
   half of the first slice and half of the chosen one. */
[class*="st-key-tlx_"] div[role="radiogroup"] label:has(~ label input:checked) {{
    background: linear-gradient({ACCENT}, {ACCENT}) center / 100% 4px
                no-repeat !important;
}}
[class*="st-key-tlx_"] div[role="radiogroup"] label:first-child:has(~ label input:checked) {{
    background: linear-gradient({ACCENT}, {ACCENT}) right center / 50% 4px
                no-repeat !important;
}}
[class*="st-key-tlx_"] div[role="radiogroup"] label:has(input:checked) {{
    background: linear-gradient({ACCENT}, {ACCENT}) left center / 50% 4px
                no-repeat,
                linear-gradient({LINE}, {LINE}) right center / 50% 4px
                no-repeat !important;
}}
[class*="st-key-tlx_"] div[role="radiogroup"] label:first-child:has(input:checked) {{
    background: linear-gradient({LINE}, {LINE}) right center / 50% 4px
                no-repeat !important;
}}
[class*="st-key-tlx_"] div[role="radiogroup"] label:last-child:has(input:checked) {{
    background: linear-gradient({ACCENT}, {ACCENT}) left center / 50% 4px
                no-repeat !important;
}}
/* A click focuses the point, and the general keyboard ring would draw a
   box round one slice of the line. The ring goes on the marker instead,
   and only for the keyboard. */
[class*="st-key-tlx_"] div[role="radiogroup"] label:focus-within {{
    outline: none !important;
}}
[class*="st-key-tlx_"] div[role="radiogroup"] label:has(input:focus-visible)::after {{
    box-shadow: 0 0 0 1px {ACCENT}, 0 0 0 4px {ACCENT_LINE};
}}
/* The marker, hidden until its point is chosen. Before anything is
   chosen, a pale one shows where a click would land. */
[class*="st-key-tlx_"] div[role="radiogroup"] label::after {{
    content: "";
    position: absolute;
    left: 50%;
    top: 50%;
    z-index: 1;
    width: 22px;
    height: 22px;
    margin: -11px 0 0 -11px;
    border-radius: 50%;
    background: {ACCENT};
    border: 3px solid #FFFFFF;
    box-shadow: 0 0 0 1px {ACCENT};
    transform: scale(0);
    transition: transform var(--dur-quick) var(--ease);
}}
[class*="st-key-tlx_"] div[role="radiogroup"] label:has(input:checked)::after {{
    transform: scale(1);
}}
[class*="st-key-tlx_"] div[role="radiogroup"] label:hover:not(:has(input:checked))::after {{
    transform: scale(.7);
    background: {ACCENT_LINE};
    box-shadow: none;
}}
[class*="st-key-tlx_"] div[role="radiogroup"] label > div:last-child {{
    position: absolute !important;
    width: 1px !important;
    height: 1px !important;
    overflow: hidden;
    clip: rect(0 0 0 0);
    clip-path: inset(50%);
    white-space: nowrap;
}}
.tlx-ends {{
    display: flex;
    justify-content: space-between;
    width: 100%;
    font-size: var(--fs-sm);
    color: {INK_MUTED};
    margin: -10px 0 20px;
}}
.ueq-pole {{
    font-size: var(--fs-base);
    color: {INK_BODY};
    line-height: 1.25;
}}
.ueq-left {{ text-align: right; }}
.ueq-right {{ text-align: left; }}
[class*="st-key-likert_"] div[role="radiogroup"] {{
    position: relative;
    z-index: 0;
    gap: 14px !important;
    padding: 4px 0;
    flex-wrap: nowrap !important;  /* the fill widths below assume one line */
    /* As wide as its five points and no wider. Left to fill the widget,
       the row took the width of its question, and the track drawn across
       it ran on past the fifth point to a different length on every row. */
    width: max-content !important;
}}
[class*="st-key-likert_"] div[role="radiogroup"]::before {{
    content: "";
    position: absolute;
    left: 20px; right: 20px; top: 50%;
    height: 2px;
    background: {LINE};
    transform: translateY(-50%);
    z-index: -2;
}}
[class*="st-key-likert_"] div[role="radiogroup"] > label {{
    position: relative;
    min-width: 40px !important;
    width: 40px;
    justify-content: center;
    padding: 4px 0 !important;
}}
[class*="st-key-likert_"] div[role="radiogroup"] > label:has(input:checked) {{
    animation: likertPick var(--dur-base) var(--ease);
}}
[class*="st-key-likert_"] div[role="radiogroup"] > label:has(input:checked)::before {{
    content: "";
    position: absolute;
    right: 50%; top: 50%;
    height: 3px;
    background: {ACCENT};
    transform: translateY(-50%);
    transform-origin: right center;
    z-index: -1;
    animation: likertFill var(--dur-slow) var(--ease) both;
}}
[class*="st-key-likert_"] div[role="radiogroup"] > label:nth-child(2):has(input:checked)::before {{width: 54px;}}
[class*="st-key-likert_"] div[role="radiogroup"] > label:nth-child(3):has(input:checked)::before {{width: 108px;}}
[class*="st-key-likert_"] div[role="radiogroup"] > label:nth-child(4):has(input:checked)::before {{width: 162px;}}
[class*="st-key-likert_"] div[role="radiogroup"] > label:nth-child(5):has(input:checked)::before {{width: 216px;}}
/* The four answer ratings take the same swell as the questionnaire
   rows, so a click is seen to land the same way in both places. */
[class*="st-key-rate_"] div[role="radiogroup"] label:has(input:checked) {{
    animation: likertPick var(--dur-base) var(--ease);
}}
@keyframes likertFill {{
    from {{transform: translateY(-50%) scaleX(0);}}
    to   {{transform: translateY(-50%) scaleX(1);}}
}}
@keyframes likertPick {{
    0%   {{transform: scale(1);}}
    50%  {{transform: scale(1.14);}}
    100% {{transform: scale(1);}}
}}
.likert-ends {{
    display: flex;
    justify-content: space-between;
    max-width: 256px;
    font-size: var(--fs-xs);
    color: {INK_MUTED};
    margin: 0 0 8px;
}}
.thanks-body {{
    font-size: var(--fs-base);
    color: {INK_BODY};
    margin: 0 0 14px;
}}
/* The category a feedback window is about, named above its questions in
   the same pill the intake steps use. */
.catfb-chip {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: var(--fs-xs);
    font-weight: 700;
    letter-spacing: .1em;
    text-transform: uppercase;
    color: {ACCENT};
    background: {ACCENT_TINT};
    border-radius: var(--r-pill);
    padding: 5px 12px;
    margin-bottom: 10px;
}}
/* The line that says what the window is for, set apart from the questions
   under it so it is read first rather than skimmed past. */
.catfb-lead {{
    font-size: calc(var(--fs-base) + 1px);
    font-weight: 600;
    line-height: 1.5;
    color: {INK};
    background: {ACCENT_TINT};
    border-left: 4px solid {ACCENT};
    border-radius: 6px;
    padding: 10px 14px;
    margin: 0 0 16px;
}}
.catfb-lead b {{
    color: {ACCENT_DARK};
    font-weight: 800;
}}
.done-card {{
    text-align: center;
    background: #FFFFFF;
    border: 1px solid {LINE};
    border-radius: var(--r-md);
    box-shadow: var(--e-3);
    padding: 40px 34px 30px;
    margin: 40px 0 16px;
}}
.done-mark {{
    width: 52px; height: 52px;
    margin: 0 auto 14px;
    border-radius: 50%;
    background: {SUCCESS_TINT};
    color: {SUCCESS};
    font-size: 24px;
    font-weight: 800;
    display: flex; align-items: center; justify-content: center;
}}
.done-card h2 {{
    font-size: clamp(24px, 3vw, 30px);
    font-weight: 800;
    letter-spacing: -.025em;
    color: {INK};
    margin: 0 0 8px;
}}
.done-card p {{
    color: {INK_MUTED};
    font-size: var(--fs-base);
    line-height: 1.55;
    max-width: 46ch;
    margin: 0 auto;
}}

/* ═══ Centred page heading ══════════════════════════════════ */
/* ═══ Intake heading ════════════════════════════════════════ */
/* Used by the background questions, the one intake step that is not
   inside the sign in tile. */
.intake-head {{
    text-align: center;
    max-width: 620px;
    margin: 26px auto 20px;
}}
.intake-step {{
    display: inline-block;
    font-size: var(--fs-xs);
    font-weight: 700;
    letter-spacing: .14em;
    text-transform: uppercase;
    color: {ACCENT};
    background: {ACCENT_TINT};
    border-radius: var(--r-pill);
    padding: 5px 13px;
    margin-bottom: 12px;
}}
.intake-head h2 {{
    font-size: clamp(24px, 3vw, 32px);
    font-weight: 800;
    letter-spacing: -.025em;
    color: {INK};
    margin: 0 0 8px;
}}
.intake-head p {{
    color: {INK_MUTED};
    font-size: var(--fs-base);
    line-height: 1.55;
    margin: 0 auto;
    max-width: 52ch;
}}

/* ═══ Section header ════════════════════════════════════════ */
/* A working header, not a second hero. The page had two centred H1s
   stacked with the same sentence under each, so the title of the app
   and the title of the step were competing for the same job. The app
   is named once, at the top. Everything below is a step, and a step
   announces itself quietly on one line. */
.section-head {{
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 16px;
    flex-wrap: wrap;
    padding-bottom: 12px;
    margin: 4px 0 16px;
    border-bottom: 1px solid {LINE};
}}
.section-lead {{display: flex; align-items: flex-start; gap: 12px;}}
.section-lead .section-step {{margin-top: 3px;}}
.section-step {{
    font-size: var(--fs-xs);
    font-weight: 700;
    letter-spacing: .13em;
    text-transform: uppercase;
    color: {ACCENT};
    background: {ACCENT_TINT};
    border-radius: var(--r-pill);
    padding: 4px 11px;
    white-space: nowrap;
}}
.section-head h2 {{
    font-size: var(--fs-lg);
    font-weight: 700;
    letter-spacing: -.018em;
    color: {INK};
    margin: 0;
}}
.section-meta {{
    font-size: var(--fs-sm);
    color: {INK_MUTED};
    white-space: nowrap;
}}
/* One or two sentences saying what to do next. A step label names where
   you are; it does not tell a participant who has never seen the system
   what is expected of them. */
.section-guide {{
    font-size: var(--fs-sm);
    line-height: 1.45;
    color: {INK_MUTED};
    margin: 4px 0 0;
    white-space: nowrap;
}}
@media (max-width: 820px) {{
    .section-guide {{white-space: normal;}}
}}

/* The session view's top, kept short so the video and the question box
   fit on one screen. The category buttons stay on one row: smaller, and
   if a narrow window cannot hold all eight, the row scrolls sideways
   rather than growing a second line. The step heading is one line. */
.st-key-catbar {{
    flex-wrap: nowrap !important;
    overflow-x: auto;
    scrollbar-width: thin;
    padding-bottom: 2px;
    margin-bottom: 4px;
}}
.st-key-catbar {{
    gap: 6px !important;
}}
.st-key-catbar .stButton > button {{
    min-height: 30px !important;
    padding: 2px 9px !important;
    white-space: nowrap;
}}
.st-key-catbar .stButton > button p {{
    font-size: 12.5px !important;
    white-space: nowrap;
}}
.section-head.slim {{
    padding-bottom: 8px;
    margin: 2px 0 10px;
}}
.section-head.slim .section-lead {{align-items: center;}}
.section-head.slim .section-lead > div {{
    display: flex;
    align-items: baseline;
    flex-wrap: wrap;
    column-gap: 12px;
}}
.section-head.slim .section-lead .section-step {{margin-top: 0;}}
.section-head.slim h2 {{font-size: 18px;}}
.section-head.slim .section-guide {{margin: 0;}}

/* Centre the category filter under the centred heading.
   Keyed off the widget's own key rather than a wrapper div, because a div
   emitted with st.markdown is closed before the next widget renders and so
   never becomes its ancestor. Streamlit stamps .st-key-<key> on the
   element container, which does. */
.st-key-cat_filter div[role="radiogroup"] {{
    justify-content: flex-start;
    flex-wrap: wrap;
    gap: 4px;
}}
</style>
"""


# ═══════════════════════════════════════════════════════════════
# Session-state initialisation — preserves all backend
# ═══════════════════════════════════════════════════════════════
def _init_state():
    if "initialised" in st.session_state:
        return

    st.session_state.processor = VideoProcessor()
    st.session_state.rate_limiter = APIRateLimiter(requests_per_minute=15, min_delay=1.0)
    st.session_state.generator = ResponseGenerator(st.session_state.rate_limiter)

    provider, gwdg_client = setup_embedding_model()
    # setup_embedding_model() reports which EMBEDDING backend was configured.
    # Keep it under its own key: llm_provider is reassigned below to whichever
    # backend generates answers, which is often a different provider.
    st.session_state.embedding_provider = provider
    st.session_state.llm_provider = provider
    st.session_state.gwdg_client = gwdg_client
    st.session_state.generator.gwdg_client = gwdg_client
    st.session_state.generator.llm_provider = provider or "gwdg"

    # ── OpenAI direct (paid) — optional, for faster/reliable generation ──
    # Only the answer-generation step uses this; embeddings are unaffected.
    openai_key = os.getenv("OPENAI_API_KEY")
    st.session_state.openai_available = bool(openai_key)
    if openai_key:
        try:
            st.session_state.generator.openai_client = OpenAIClient(api_key=openai_key)
        except Exception:
            st.session_state.openai_available = False
    # Back on gpt-5.4, which is the model the study runs on.
    #
    # gpt-5.5 was tried for three sessions and measured at 14.5s per answer
    # against 7.2s here, on the same corpus and the same prompt. Nothing in
    # the ratings justified the difference: correctness, trust and
    # helpfulness all came out at least as high on gpt-5.4, the refusal
    # rate was identical at 27%, and the answers were a third shorter,
    # which suits a study where the frames are meant to be looked at rather
    # than the prose read.
    #
    # The rerank models matter more than they look. The text judge's score
    # is what the abstention gate thresholds on, and
    # ABSTAIN_MAX_TEXT_RELEVANCE was fitted to gpt-5.4's scores, where it
    # sits in an empty band. Judging with a different model moves the
    # distribution out from under the threshold, so the judge and the
    # threshold have to be changed together or not at all.
    st.session_state.openai_vision_model = "gpt-5.4"
    st.session_state.openai_chat_model = "gpt-5.4-mini"
    st.session_state.openai_rerank_text_model = "gpt-5.4"
    st.session_state.openai_rerank_vision_model = "gpt-5.4"

    # This is the fully-OpenAI text-only project: default generation AND
    # reranking to OpenAI when the key is present (overrides the embedding
    # provider name returned above).
    if st.session_state.openai_available:
        st.session_state.llm_provider = "openai"
        st.session_state.generator.llm_provider = "openai"

    st.session_state.index = None
    st.session_state.retriever = None
    st.session_state.text_top_k = 5
    st.session_state.image_top_k = 3
    st.session_state.score_threshold = 0.25
    st.session_state.max_display_frames = 3
    st.session_state.min_frame_separation_sec = MIN_DISPLAY_SEPARATION_SEC
    st.session_state.enable_reranking = True
    st.session_state.enable_abstention = True
    st.session_state.vector_store_type = "chroma"
    st.session_state.gwdg_vision_model = "internvl3.5-30b-a3b"
    st.session_state.gwdg_chat_model = "llama-3.3-70b-instruct"

    st.session_state.demo_loaded = False
    st.session_state.demo_video_name = None
    st.session_state.demo_frame_metadata = []
    st.session_state.demo_video_metadata = {}
    st.session_state.demo_video_file = ""
    st.session_state.demo_sample_questions = []
    st.session_state.demo_category = ""

    st.session_state.session_query_count = 0
    st.session_state.last_response = None
    st.session_state.last_response_time = None
    st.session_state.last_frames = []
    st.session_state.last_query = ""
    st.session_state.last_matched_texts = []
    st.session_state.selected_category = "All"
    # "library" lists the videos, "session" holds the loaded one.
    st.session_state.view = "library"
    st.session_state.query_nonce = 0

    # "Play this moment" — the second the player is asked to jump to,
    # consumed once by the emitted script, plus the caption it shows.
    st.session_state.play_seek_sec = None
    st.session_state.play_label = ""

    # ── User study logging ───────────────────────────────────────
    # Every answer, rating and playback click is appended to
    # study_logs/study_events.jsonl so the study needs no separate
    # rating sheet. See utils/study_logger.py.
    # Pending automatic scroll, consumed at the end of the page render.
    st.session_state.scroll_target = None
    st.session_state.scroll_nonce = 0

    st.session_state.study_session_id = study_logger.new_session_id()
    # The participant code can be preset from the URL, for example
    # http://localhost:8501/?pid=P07
    # This is the reliable way to run a session, because the facilitator can
    # open a per-participant link and cannot forget to set the field. The
    # sidebar input below still works and overrides it.
    _params = st.query_params
    st.session_state.study_participant = (_params.get("pid") or "").strip()
    # Every session runs the same system. The column is kept because the
    # schema and the analysis are written for more than one condition and a
    # later study may add one, but nothing selects a condition any more.
    #
    # There used to be a "no_dedup" option in the facilitator panel and a
    # ?cond= parameter, and neither did anything: no code outside this file
    # ever read the value, so choosing it recorded a different label against
    # an identical system. The study script counterbalances categories, not
    # conditions, so an option that only mislabels data had no reason to
    # exist. Reinstating it means implementing it first.
    st.session_state.study_condition = "full"
    st.session_state.last_query_id = ""
    # query_ids whose rating is already stored, so a Streamlit rerun
    # cannot write the same rating twice.
    st.session_state.rated_query_ids = set()
    # The values last written for each answer, so an unchanged rerun does
    # not rewrite the same row and a changed one does.
    st.session_state.rated_values = {}
    # Which evidence frame, if any, is currently showing the video in
    # place of its picture. Keyed by the frame's container key, which
    # carries the query number, so a new answer starts with none playing.
    st.session_state.inline_play = None

    # Category feedback. Answers counted per category and per video, the
    # categories already asked about in order, and which category the
    # feedback page is showing and where the participant goes after it.
    st.session_state.cat_answers = {}
    st.session_state.cat_videos = {}
    st.session_state.cat_feedback_done = []
    # How many answers a category had when its feedback was last given, and
    # the order in which categories were first given feedback. A category
    # is asked again on leaving it only if answers were added since.
    st.session_state.cat_feedback_at = {}
    st.session_state.cat_feedback_pos = {}
    st.session_state.cat_feedback_for = ""
    st.session_state.cat_feedback_next = None
    # The category a "one more video first" window is open for, if any.
    st.session_state.more_videos_for = ""

    # The session runs login → background → the system. A participant code
    # in the URL prefills the login field but does not skip it, because the
    # consent checkbox has to be ticked by the participant themselves.
    st.session_state.study_stage = "login"
    _request_scroll("top")

    st.session_state.initialised = True


# ═══════════════════════════════════════════════════════════════
# Study intake — login, then a short background questionnaire
# ═══════════════════════════════════════════════════════════════
# A session runs login → background → the system, and cannot start without
# passing through the first two. Attribution used to depend on the
# facilitator remembering to type a code into the sidebar, which is exactly
# the kind of step that gets skipped once and quietly costs a participant.
#
# Six background items, and the four gender options. They live in
# utils/background_questions.py, with the reasons for each, so the
# dashboard summarises exactly the questions asked here.
from utils.background_questions import (  # noqa: E402
    BACKGROUND_QUESTIONS, GENDER_OPTIONS, VIDEO_SOURCE_OPTIONS,
    VIDEO_TYPE_OPTIONS)


def _study_intake_header(step: str, caption: str,
                         title: str = "A few quick questions"):
    """Centred heading for the questionnaire pages.

    The sign in step carries its own heading inside its tile, so this is
    used on the background questions and the two closing pages.
    """
    st.markdown(
        f"""
        <div class="intake-head">
          <span class="intake-step">{step}</span>
          <h2>{title}</h2>
          <p>{caption}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


PRIVACY_POLICY_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "docs", "privacy_policy.md")


def _privacy_policy_text() -> str:
    """The policy as Markdown, from the one file that holds it.

    The same file makes the PDF the supervisor reviews, so the page a
    participant reads and the page the ethics conversation is about
    cannot drift apart.
    """
    try:
        with open(PRIVACY_POLICY_PATH, encoding="utf-8") as fh:
            return fh.read()
    except OSError:
        return ("The privacy policy file is missing. Ask the facilitator "
                "for a printed copy before continuing.")


def _scroll_dialog_to_top():
    """Open a tall dialog at its first line rather than wherever focus lands.

    Streamlit gives focus to the dialog's last control when it opens, and
    the browser scrolls that into view, so a policy longer than the window
    appeared from the middle. The dialog and anything scrollable inside it
    are set back to zero, a few times over the first half second because
    the content is still being laid out when the script first runs.
    """
    components.html(
        f"""
        <script>
          (function () {{
            // request {st.session_state.get("scroll_nonce", 0)}
            const doc = window.parent.document;
            let tries = 0;
            function go() {{
              tries += 1;
              const dialog = doc.querySelector('[role="dialog"]');
              if (!dialog) {{ if (tries < 20) setTimeout(go, 80); return; }}
              dialog.scrollTop = 0;
              dialog.querySelectorAll('*').forEach(function (el) {{
                if (el.scrollHeight > el.clientHeight + 4) {{ el.scrollTop = 0; }}
              }});
              if (tries < 8) {{ setTimeout(go, 100); }}
            }}
            setTimeout(go, 40);
          }})();
        </script>
        """,
        height=0,
    )


@st.dialog("Data security and privacy policy", width="large")
def _privacy_dialog():
    """The full policy, in a window over the sign in card."""
    st.session_state.scroll_nonce = st.session_state.get("scroll_nonce", 0) + 1
    st.markdown(_privacy_policy_text())
    if st.button("Close", width="stretch", key="privacy_close"):
        st.rerun()
    _scroll_dialog_to_top()


@st.dialog("One thing first")
def _rate_first_dialog():
    """Shown whenever the question box is reached for with a rating open.

    The hold on submitting already refuses the question and turns the
    prompt amber, but that only happens after someone has typed a whole
    question. This catches them at the moment they reach for the box,
    which is the cheapest point to interrupt.

    It was shown once per answer at first, to stop it reopening itself.
    That turned out to be the wrong cure: the reopening came from focus
    returning to the box after the window took it, and the window now
    ignores a press while one is already open, so the count was only
    hiding a fixed bug. Somebody who declines to rate and reaches for
    the box again is in exactly the state the window is for, and the
    second time is when they most need telling.
    """
    st.markdown(
        '<div class="thanks-body">Please rate the previous answer first. '
        'Your next question is ready as soon as that is done.</div>',
        unsafe_allow_html=True,
    )
    if st.button("Take me to the rating", type="primary", width="stretch",
                 key="nag_goto"):
        _request_scroll("rate")
        st.rerun()


@st.dialog("Thank you")
def _thanks_dialog():
    """Confirms a rating was recorded, and says what comes next.

    The supervisor asked for the confirmation to be something the
    participant cannot miss, and for the next step to be in it. Both
    buttons close the window; closing it by hand leaves the same
    buttons on the page underneath.

    Once the category has two videos with three questions each and more
    categories are planned, the second button is Switch to next category
    instead of Finish session, and it takes the accent, because moving
    on is then the next step.
    """
    st.markdown(
        '<div class="thanks-body">Your ratings for this answer are saved.'
        '</div>',
        unsafe_allow_html=True,
    )
    switch = _can_switch()
    c1, c2 = st.columns([1, 1] if switch else [1.4, 1])
    with c1:
        if st.button("Ask the next question →",
                     type="secondary" if switch else "primary",
                     width="stretch", key="thanks_next"):
            st.session_state.inline_play = None
            _clear_question_box()
            _request_scroll("ask")
            st.rerun()
    with c2:
        if switch:
            if st.button("Switch to next category →", type="primary",
                         width="stretch", key="thanks_switch"):
                _switch_category()
                st.rerun()
        elif st.button("Finish session", width="stretch",
                       key="thanks_finish"):
            _ask_to_finish()
            st.rerun()
    st.caption("Or close this window to look at the answer again.")


# The codes a participant can pick at sign in, one per row of the
# counterbalancing table in the study script (Part C3). That table, not
# this list, decides which three categories a participant works through,
# so the list is exactly its twenty-one rows: a code outside it would have
# no categories, and a row whose code is never picked leaves a gap in the
# balance. Each code is offered until it is used, so after twenty-one
# sessions every row has run once, whatever order people picked in.
PARTICIPANT_CODES = [f"P{n:02d}" for n in range(1, 22)]


def _render_login_page():
    """Collect who is doing this session, before anything else happens.

    One tile rather than two columns. A split panel has to keep both
    halves the same height, and Streamlit's wrappers swallow a stubborn
    fourteen pixels between a column and the div inside it, so the two
    sides never quite met. Stacking the brand over the form makes that
    impossible to get wrong, because there is only one container.
    """
    _, mid, _ = st.columns([1, 3.2, 1])
    with mid:
        with st.container(key="signincard"):
            st.markdown(
                f"""
                <div class="signin-hero">
                  <div class="signin-eyebrow">Master's thesis · University of Bremen</div>
                  <h1 class="signin-title">{APP_TITLE_HTML}</h1>
                  <p class="signin-sub">
                    Ask a video a question in your own words. Get an answer
                    back with the exact moments it came from.
                  </p>
                  <div class="signin-chips">
                    <span><i>{_icon("check")}</i> Frames are cited</span>
                    <span><i>{_icon("check")}</i> Jump to any moment</span>
                    <span><i>{_icon("check")}</i> Says when it cannot answer</span>
                  </div>
                </div>
                <div class="signin-formhead">
                  <div class="signin-form-title">Sign in to begin</div>
                  <p class="signin-form-note">
                    Your answers are stored under a participant code, never
                    under your name. Anything you would rather not share,
                    leave blank.
                  </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            # A container, not a form. The privacy policy opens from a
            # button, and a form allows no button but its own submit. The
            # fields keep their values across the rerun a click causes,
            # so nothing is lost by the change, and the login page has
            # no model loaded, so a rerun costs nothing.
            with st.container(key="signinform"):
                # Picked from a list rather than typed. Typed codes came
                # back as "User 1", "User2" and "user5" for what was meant
                # to be one scheme, and a typo silently starts a new
                # participant. A code already used is not offered again.
                # A code in the URL (?pid=P07) is the facilitator resuming
                # a broken session, so it is offered and selected even
                # when it is used.
                resume = st.session_state.get("study_participant", "")
                # Read once per visit to this page, not on every rerun. The
                # options are part of a selectbox's identity, so a list
                # that shrank under a participant, because another session
                # took a code, silently emptied their choice and asked them
                # to choose again without saying why. The check on Continue
                # below catches that case and says so instead. "Start the
                # next session" clears all state, so each new participant
                # still gets a fresh list.
                if "signin_codes" not in st.session_state:
                    used = study_db.used_participant_ids()
                    codes = [c for c in PARTICIPANT_CODES if c not in used]
                    if resume and resume not in codes:
                        codes.insert(0, resume)
                    st.session_state.signin_codes = codes
                    # What a resumed code did before the break, so the
                    # session carries on from there. None for a new code.
                    progress = (study_db.participant_progress(resume)
                                if resume and resume in used else None)
                    if progress:
                        progress["elapsed_s"] = study_logger.time_spent(
                            resume)
                    st.session_state.resume_progress = progress
                codes = st.session_state.signin_codes
                code = st.selectbox(
                    "Participant code", codes,
                    index=codes.index(resume) if resume else None,
                    placeholder="Choose any code",
                    filter_mode=None,
                    help="Pick any code from the list. Each code is used "
                         "once, so the one you pick is not offered to the "
                         "next participant.",
                ) or ""
                if not codes:
                    st.error("Every participant code has been used. Please "
                             "tell the facilitator.")
                progress = (st.session_state.get("resume_progress")
                            if code and code == resume else None)
                if progress:
                    n = sum(progress["answers"].values())
                    st.info(f"Welcome back. You carry on where you stopped: "
                            f"{n} answer{'' if n == 1 else 's'} so far, in "
                            f"{len(progress['answers'])} of "
                            f"{STUDY_CATEGORIES_PER_PARTICIPANT} categories. "
                            f"Everything you did before is kept.")
                c1, c2 = st.columns(2)
                with c1:
                    age = st.number_input("Age", min_value=16, max_value=99,
                                          value=None, step=1, placeholder="e.g. 27")
                with c2:
                    # filter_mode=None turns off the type-to-filter box that
                    # every Streamlit selectbox otherwise carries. Without it
                    # the control has a real text input inside, so it shows a
                    # caret and accepts typing, and a participant offered two
                    # choices was being invited to write something instead.
                    # The typed text was only ever a filter, never a value,
                    # but a field that looks writable and is not is worse
                    # than either.
                    gender = st.selectbox("Gender", GENDER_OPTIONS,
                                          index=None, placeholder="Select",
                                          filter_mode=None)

                # What is collected, stated before the box that agrees to
                # it, so the agreement is to something the participant
                # has just read rather than to a sentence that says
                # "recorded". The full policy is a page of its own,
                # opened in a dialog so the sign in card stays short.
                st.markdown(
                    """
                    <div class="privacy-box">
                      <div class="privacy-title">Data security and privacy</div>
                      <ul>
                        <li><b>Recorded:</b> your participant code, your
                          age and gender if you give them, your
                          questionnaire answers, and what you do in the
                          session: the questions you ask, the answers and
                          frames you see, the moments you play, your
                          ratings and how long each answer took.</li>
                        <li><b>Never recorded:</b> your name, e-mail, IP
                          address, or any audio, video or screen
                          recording of you.</li>
                        <li><b>Kept:</b> at the University of Bremen for
                          ten years, as German research rules require.
                          Always under your code, never your name, and
                          seen only by the study team.</li>
                        <li><b>Shared:</b> the text of your questions is
                          sent to OpenAI and Google so the system can
                          answer them. Nothing that identifies you goes
                          with it, so please do not type personal
                          information into the question box.</li>
                        <li><b>Your rights:</b> taking part is voluntary.
                          You can stop at any time and have everything
                          under your code deleted.</li>
                      </ul>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if st.button("Read the full privacy policy", type="tertiary",
                             key="privacy_link"):
                    _privacy_dialog()
                consent = st.checkbox(
                    "I have read the data security and privacy policy and "
                    "agree to the terms and conditions described there."
                )
                submitted = st.button("Continue", type="primary",
                                      width="stretch", key="signin_continue")

            if submitted:
                # Only the code and consent are required. Demographics are
                # optional on purpose, because a participant who would rather
                # not state an age should not be blocked from taking part.
                if not code.strip():
                    st.error("Please choose a participant code.")
                elif not consent:
                    st.error("The session cannot start without your agreement.")
                # Two people signing in at once can both be offered the
                # same free code. The second to press Continue would
                # overwrite the first's details, so the list is read
                # again here rather than trusted.
                elif (code != resume
                      and code in study_db.used_participant_ids()):
                    # The list is read again on the next rerun, without
                    # the code that was just taken.
                    st.session_state.pop("signin_codes", None)
                    st.error("That code was taken a moment ago. Please "
                             "choose another one.")
                else:
                    st.session_state.study_participant = code.strip()
                    # A resumed session keeps the age and gender given
                    # first, unless they are given again, and its clock
                    # goes on from the time already spent, not the break.
                    if progress:
                        age = age or progress["age"]
                        gender = gender or progress["gender"]
                    # The clock in the header counts from here.
                    st.session_state.session_started_at = time.time() - (
                        progress["elapsed_s"] if progress else 0)
                    ok = study_logger.log_participant(
                        session_id=st.session_state.study_session_id,
                        participant=code.strip(),
                        condition=st.session_state.get("study_condition", "full"),
                        age=int(age) if age else None,
                        gender=gender or "",
                        consent=True,
                    )
                    if not ok:
                        st.warning("Your details could not be fully saved. "
                                   "Tell the facilitator before continuing.")
                    if progress:
                        _restore_progress(progress)
                    st.session_state.study_stage = (
                        "app" if progress and progress["background"]
                        else "background")
                    _request_scroll("top")
                    st.rerun()

            with st.expander("Facilitator"):
                st.caption(
                    "Skipping the intake is for development only, and logs "
                    "the session under the code `dev`, which excludes it from "
                    "analysis and keeps the Upload and Settings tabs visible."
                )
                st.caption(
                    "To resume a session that broke off, open the app with "
                    "`?pid=P07` after the address; that code is then "
                    "offered even though it is used, and the session "
                    "carries on where it stopped: earlier answers and "
                    "category questions are kept, the background questions "
                    "are not asked again, and the clock goes on from the "
                    "time already spent. To give a code back "
                    "after a session that cannot be used, run "
                    "`python study_data.py --delete P07` and it appears in "
                    "the list again."
                )
                if st.button("Skip intake (development)", use_container_width=True):
                    st.session_state.study_participant = "dev"
                    st.session_state.session_started_at = time.time()
                    st.session_state.study_stage = "app"
                    _request_scroll("top")
                    st.rerun()


def _ask_items(items, prefix, horizontal=False):
    """Render a list of questionnaire items and return what was picked.

    Single choice items are radios. Items that take several answers are
    pills, which is the one multi-select Streamlit offers without a text
    input inside it; a multiselect carries a filter box that shows a caret
    and invites typing, the same problem the sign in dropdowns had. A
    list of picks is stored joined with "; " so the database column stays
    text and the analysis can split it back.

    With ``horizontal`` the options sit on one row. An agreement scale on
    such a row is keyed ``likert_`` so the stylesheet can draw it as five
    points on a line, with the two ends named under it instead of a hint.
    """
    picked = {}
    for key, question, options, hint, kind in items:
        likert = horizontal and kind == "one" and options == AGREE_SCALE
        widget_key = f"likert_{prefix}_{key}" if likert else f"{prefix}_{key}"
        if kind == "many":
            chosen = st.pills(question, options, selection_mode="multi",
                              key=widget_key)
            picked[key] = "; ".join(o for o in options if o in (chosen or []))
        elif kind == "text":
            picked[key] = (st.text_area(question, key=widget_key,
                                        height=110, placeholder=hint or None)
                           or "").strip()
        else:
            picked[key] = st.radio(question, options, index=None,
                                   key=widget_key, captions=None,
                                   horizontal=horizontal)
        if likert:
            st.markdown('<div class="likert-ends"><span>Strongly disagree'
                        '</span><span>Strongly agree</span></div>',
                        unsafe_allow_html=True)
        elif hint and kind != "text":
            st.caption(hint)
        st.markdown('<div style="height:2px;"></div>', unsafe_allow_html=True)
    return picked


def _render_background_page():
    """Six short questions, then straight into the system."""
    _render_floating_clock()
    _study_intake_header(
        "Step 2 of 2",
        "Six quick questions about what you watch and how. There are no "
        "right answers, and the system you are about to use is what is "
        "being tested, not you.",
    )

    _, mid, _ = st.columns([1, 3, 1])
    with mid:
        with st.form("study_background", clear_on_submit=False):
            picked = _ask_items(BACKGROUND_QUESTIONS, "bg", horizontal=True)
            submitted = st.form_submit_button("Start", type="primary",
                                              width="stretch")

        if submitted:
            missing = [q for k, q, _, _, _ in BACKGROUND_QUESTIONS
                       if not picked[k]]
            if missing:
                st.error(f"Please answer all six questions. "
                         f"{len(missing)} still open.")
            else:
                ok = study_logger.log_background(
                    session_id=st.session_state.study_session_id,
                    participant=st.session_state.study_participant,
                    answers=[(k, q, picked[k])
                             for k, q, _, _, _ in BACKGROUND_QUESTIONS],
                )
                if not ok:
                    st.warning("Your answers could not be fully saved. "
                               "Tell the facilitator before continuing.")
                st.session_state.study_stage = "app"
                _request_scroll("top")
                st.rerun()


# ═══════════════════════════════════════════════════════════════
# Closing questionnaire — after the session, before goodbye
# ═══════════════════════════════════════════════════════════════
# Two pages, as the supervisor asked on 8 October 2026: the questionnaire,
# then one more step before Thank you.
#
# Page one, part 1, workload: a Raw NASA-TLX (Hart and Staveland 1988; Hart
# 2006) with four of its six subscales. Mental demand, effort and
# frustration are the cost of using the system; performance is the
# participant's own view of whether they succeeded, which RQ3 asks.
# Physical demand is left out because the task is reading and clicking,
# and temporal demand because the tasks are self-paced; Raw TLX allows
# dropping subscales that do not apply. Each question is the subscale's
# own definition (Hart and Staveland 1988) put in plain words for this
# task, with no subscale name on screen. The end labels answer the
# question asked (Very little to Very much rather than Low to High), and
# the low workload end is always on the left, so performance runs from
# Very successful to Not successful and a higher value means more
# workload on all four. The official 21 point scale, 0 to 100 in steps of
# 5, drawn as a line the participant taps rather than as 21 dots, at the
# supervisor's request. It starts empty: a slider handle has to start
# somewhere, and an untouched one would be stored as an answer nobody
# gave. Sliders that start empty have little missing data on 21 point
# scales (Liu and Conrad 2019). It can be clicked or dragged. No number is
# shown: one was for a day, and on the performance line, whose good end is
# on the left, a value such as 20 read as "20 percent successful". The
# reversed performance scale is a known source of misread answers in the
# NASA-TLX (Taylor 2026), so the instruction states one rule for all four
# lines, that left means it went well, and the performance line repeats
# it. The dashboard flags a performance answer that contradicts the
# participant's own ratings of the answers. Raw TLX is the mean of the
# four.
#
# Page one, part 2, the user experience: the UEQ-S (Schrepp, Hinderks and
# Thomaschewski 2017), eight pairs of opposite words. The first four are
# pragmatic quality, whether the system helps get the task done; the last
# four are hedonic quality, whether it is engaging to use. The supervisor
# asked for a complete user experience instrument rather than four items;
# the author chose the short version over the 26 item UEQ to keep the end
# of the session short. The handbook reserves the UEQ-S for settings where
# the full UEQ is too long and says it gives only the two meta dimensions,
# which the thesis states as a limitation. Wording, order and polarity are
# the published English version (negative word on the left) and must not
# be edited. Each position minus four, -3 to +3; the handbook reads a
# mean above +0.8 as positive and below -0.8 as negative.
#
# Then trust in the system's information: the UEQ+ scale Trustworthiness
# of Content (Schrepp and Thomaschewski 2019), complete, with its own
# introductory sentence. The category windows ask whether participants
# would rely on the system for one kind of video; this asks about the
# system overall, which RQ3 names. The UEQ+ handbook forbids dropping
# single items from a scale, so it is all four pairs or none. Its sentence
# says "product"; it says "system" here, the word the participant has seen
# all session. Scored like the UEQ-S.
#
# Page two, one last thing: intention to use, the construct the technology
# acceptance literature (Davis 1989; Venkatesh et al. 2003) finds predicts
# actual use, as one agreement statement on the same five point scale as
# the category windows, and an optional box for a last question or
# observation, which the supervisor asked for.
#
# The first UEQ-S version of this page used the keys ueq_01 to ueq_08 and
# bi_future too, so any rows from then join these. Rows under keys from
# other earlier versions stay in post_study_answers and are not scored.
TLX_SCALE = [str(v) for v in range(0, 101, 5)]
# (key, question, explanation under it, low end, high end)
TLX_ITEMS = [
    ("tlx_mental",
     "How much did you have to think to get the information you needed?",
     "For example: deciding what to ask, reading the answers, checking "
     "the frames.",
     "Very little", "Very much"),
    ("tlx_performance",
     "How successful were you in finding what you were looking for?",
     "<b>Careful: here the left end is the good end.</b> Think of whether "
     "you got the answers you needed, and how happy you are with them.",
     "Very successful", "Not successful"),
    ("tlx_effort",
     "How much effort did it take to get those answers?",
     "Count everything: rephrasing questions, asking again, playing the "
     "moments to check.",
     "Very little", "Very much"),
    ("tlx_frustration",
     "How frustrated or annoyed did you feel while using the system?",
     "The left end means you felt relaxed and content.",
     "Not at all", "Very much"),
]

# (key, negative word, positive word), in the scale's published order,
# negative on the left as the UEQ family always shows them.
TRUST_INTRO = ("In my opinion, the information and data provided by the "
               "system are:")
TRUST_ITEMS = [
    ("trust_useful", "useless", "useful"),
    ("trust_plausible", "implausible", "plausible"),
    ("trust_trustworthy", "untrustworthy", "trustworthy"),
    ("trust_accurate", "inaccurate", "accurate"),
]
UEQ_SCALE = ["1", "2", "3", "4", "5", "6", "7"]

# (key, negative word, positive word): the UEQ-S as published, pragmatic
# quality first, then hedonic. The handbook gives no standard sentence for
# the short version, so the question above the pairs is plain.
UEQ_INTRO = "How would you describe the system?"
UEQ_ITEMS = [
    ("ueq_01", "obstructive", "supportive"),
    ("ueq_02", "complicated", "easy"),
    ("ueq_03", "inefficient", "efficient"),
    ("ueq_04", "confusing", "clear"),
    ("ueq_05", "boring", "exciting"),
    ("ueq_06", "not interesting", "interesting"),
    ("ueq_07", "conventional", "inventive"),
    ("ueq_08", "usual", "leading edge"),
]


def _install_tlx_drag():
    """Let a press-and-drag move the marker on a TLX line, as on a slider.

    The line is a radio underneath, which answers clicks only, but it looks
    like a slider and people try to drag it. A press on a line picks the
    nearest of its 21 points, and moving with the button or finger down
    keeps picking the point under the pointer, by clicking that option, so
    the stored value is whatever a click on that point would have stored.
    Inside the form a pick does not rerun the page, so the marker follows
    the pointer smoothly.

    Injected into the parent page, as the click feedback is, and replaced
    on every run rather than added again.
    """
    components.html(
        """
        <script>
          (function () {
            const doc = window.parent.document;
            const old = doc.getElementById("mrag-tlx-drag");
            if (old) { old.remove(); }
            const s = doc.createElement("script");
            s.id = "mrag-tlx-drag";
            s.textContent = `
              if (window.__mragTlxDown) {
                document.removeEventListener(
                  "pointerdown", window.__mragTlxDown, true);
                document.removeEventListener(
                  "pointermove", window.__mragTlxMove, true);
                document.removeEventListener(
                  "pointerup", window.__mragTlxUp, true);
                document.removeEventListener(
                  "pointercancel", window.__mragTlxUp, true);
              }
              window.__mragTlxGroup = null;
              window.__mragTlxPick = function (group, x) {
                let best = null, gap = Infinity;
                group.querySelectorAll("label").forEach(function (l) {
                  const r = l.getBoundingClientRect();
                  const d = Math.abs((r.left + r.right) / 2 - x);
                  if (d < gap) { gap = d; best = l; }
                });
                const input = best && best.querySelector("input");
                if (input && !input.checked) { best.click(); }
              };
              window.__mragTlxDown = function (e) {
                if (e.button !== 0) { return; }
                const group = e.target.closest &&
                  e.target.closest('[class*="st-key-tlx_"] [role="radiogroup"]');
                if (!group) { return; }
                window.__mragTlxGroup = group;
                window.__mragTlxPick(group, e.clientX);
              };
              window.__mragTlxMove = function (e) {
                const group = window.__mragTlxGroup;
                if (!group) { return; }
                if (!(e.buttons & 1)) { window.__mragTlxGroup = null; return; }
                window.__mragTlxPick(group, e.clientX);
              };
              window.__mragTlxUp = function () { window.__mragTlxGroup = null; };
              document.addEventListener("pointerdown", window.__mragTlxDown, true);
              document.addEventListener("pointermove", window.__mragTlxMove, true);
              document.addEventListener("pointerup", window.__mragTlxUp, true);
              document.addEventListener("pointercancel", window.__mragTlxUp, true);
            `;
            doc.head.appendChild(s);
          })();
        </script>
        """,
        height=0,
    )


def _ask_tlx(items):
    """One TLX question: the question, a line explaining it, then the line.

    The question is drawn as text rather than as the widget's label, so it
    can be set at a readable size; the widget keeps it as its hidden label
    for screen readers. The line is the 21 point radio, drawn by the
    stylesheet as one line with a tick per point and nothing chosen; a
    click, or a drag (see _install_tlx_drag), places a marker on the
    nearest point. The values stay in the
    markup, clipped out of sight, and the answer stored is the value, 0 to
    100.
    """
    picked = {}
    for key, question, hint, low, high in items:
        st.markdown(f'<div class="closing-q">{question}</div>'
                    f'<div class="closing-hint">{hint}</div>',
                    unsafe_allow_html=True)
        # Stretched, so the line spans the column; sized to its content
        # the drawn line has no width at all.
        picked[key] = st.radio(
            question, TLX_SCALE, index=None, horizontal=True, key=key,
            label_visibility="collapsed", width="stretch",
        )
        st.markdown(f'<div class="tlx-ends"><span>{low}</span>'
                    f'<span>{high}</span></div>', unsafe_allow_html=True)
    return picked


def _ask_ueq(items):
    """Seven circles between two opposite words, one row per pair.

    The circles carry no visible number, because the UEQ family uses a
    semantic differential and a number on each point turns it into a rating
    scale. The numbers stay in the markup as hidden text, so a screen reader
    still announces them and the answer stored is the position, 1 to 7.
    The widget key starts ueq_ for the stylesheet. The circles spread across
    the middle column, so each word sits next to its end of the row instead
    of across the page from it.
    """
    picked = {}
    # One block per scale, held to a fixed width (see .st-key-ueqblock_),
    # so on a wide screen the seven circles stay close together and each
    # row reads at a glance, instead of spreading across the whole form.
    block = st.container(key=f"ueqblock_{items[0][0]}")
    for key, left, right in items:
        # The circles take the widest column, so the seven fit even on a
        # laptop, and the two words get equal room either side of them.
        c1, c2, c3 = block.columns([1.5, 3.2, 1.5],
                                   vertical_alignment="center")
        with c1:
            st.markdown(f'<div class="ueq-pole ueq-left">{left}</div>',
                        unsafe_allow_html=True)
        with c2:
            # Stretched, so the seven circles spread across the column and
            # each word sits beside its end of the row; sized to their
            # content they bunched at the left, far from the right word.
            picked[key] = st.radio(
                f"{left} or {right}", UEQ_SCALE, index=None,
                horizontal=True, key=f"ueq_{key}",
                label_visibility="collapsed", width="stretch",
            )
        with c3:
            st.markdown(f'<div class="ueq-pole ueq-right">{right}</div>',
                        unsafe_allow_html=True)
    return picked


AGREE_SCALE = ["1", "2", "3", "4", "5"]
AGREE_HINT = "1 = strongly disagree · 5 = strongly agree"

# The last page, in the shape _ask_items takes.
FINAL_ITEMS = [
    ("bi_future", "I would like to use this system in the future.",
     AGREE_SCALE, AGREE_HINT, "one"),
    ("final_comments", "Any final questions or observations? (optional)",
     None, "For example: something you expected the system to do, or "
     "something that surprised you.", "text"),
]


def _render_closing_page():
    """The questionnaire that ends a session, before the last page.

    Everything is inside one form, so a participant working down the page
    does not trigger a rerun on every click. All sixteen are required: a
    score cannot be computed from part of its items.
    """
    _install_tlx_drag()
    _render_floating_clock()
    _study_intake_header(
        "Almost done",
        "Sixteen quick questions about the system you just used, then one "
        "last page. Answer for the system, not for yourself: it is the "
        "thing being tested.",
    )

    _, mid, _ = st.columns([1, 3, 1])
    with mid:
        with st.form("study_closing", clear_on_submit=False):
            st.markdown('<div class="closing-part">Part 1 of 3 · Finding '
                        'information with the system</div>'
                        '<div class="closing-instr">Think about the videos '
                        'you used today. <b>On every line, left means it '
                        'went well, right means it was hard.</b> Click or '
                        'drag on each line to place your answer.</div>',
                        unsafe_allow_html=True)
            picked = _ask_tlx(TLX_ITEMS)
            st.markdown(f'<div class="closing-part">Part 2 of 3 · The '
                        f'system and its answers</div>'
                        f'<div class="closing-instr"><b>Here the words show '
                        f'the direction:</b> for each pair, click the circle '
                        f'closest to the word that fits better. The middle '
                        f'circle means neither.</div>'
                        f'<div class="closing-sub">A · Using the system</div>'
                        f'<div class="closing-q">{UEQ_INTRO}</div>',
                        unsafe_allow_html=True)
            picked.update(_ask_ueq(UEQ_ITEMS))
            # Two questionnaires share this part, the UEQ-S about the system
            # as a tool and the trust scale about its answers. Each gets a
            # sub-heading, because one run of twelve word pairs read as a
            # single list, and the switch from "the system" to "its
            # information" went unnoticed.
            st.markdown(f'<div class="closing-sub" style="margin-top:22px;">'
                        f"B · The system's answers</div>"
                        f'<div class="closing-q">{TRUST_INTRO}</div>',
                        unsafe_allow_html=True)
            picked.update(_ask_ueq(TRUST_ITEMS))
            submitted = st.form_submit_button("Continue", type="primary",
                                              width="stretch")

        if submitted:
            # The question and the pair are stored as the question text, so
            # the database records exactly what the participant was shown.
            asked = ([(k, f"{q} ({lo} to {hi}, 0 to 100)")
                      for k, q, _, lo, hi in TLX_ITEMS]
                     + [(k, f"{UEQ_INTRO} {l} – {r}")
                        for k, l, r in UEQ_ITEMS]
                     + [(k, f"{TRUST_INTRO} {l} – {r}")
                        for k, l, r in TRUST_ITEMS])
            missing = [q for k, q in asked if not picked.get(k)]
            if missing:
                st.error(f"Please answer every question. {len(missing)} "
                         f"still open.")
            else:
                ok = study_logger.log_post_study(
                    session_id=st.session_state.study_session_id,
                    participant=st.session_state.study_participant,
                    answers=[(k, q, picked[k]) for k, q in asked],
                )
                if not ok:
                    # Said on the next page too, since this one is gone by
                    # the time anyone could read it here.
                    st.session_state.closing_save_failed = True
                st.session_state.study_stage = "final"
                _request_scroll("top")
                st.rerun()

        if _is_facilitator():
            with st.expander("Facilitator"):
                st.caption("Skip the questionnaire. Under `dev` nothing is "
                           "recorded either way.")
                if st.button("Skip (development)", width="stretch"):
                    st.session_state.study_stage = "final"
                    _request_scroll("top")
                    st.rerun()


def _render_final_page():
    """One last thing: intention to use, and an optional last comment.

    The step the supervisor asked for between the questionnaire and Thank
    you. The session is marked finished here, not on the page before, so
    a participant who stops after the questionnaire is not counted as
    having finished.
    """
    _render_floating_clock()
    _study_intake_header(
        "Last step",
        "One more question and, if you like, a last comment. Then you are "
        "done.",
        title="One last thing",
    )

    _, mid, _ = st.columns([1, 3, 1])
    with mid:
        if st.session_state.pop("closing_save_failed", False):
            st.warning("Your answers on the previous page could not be "
                       "fully saved. Tell the facilitator before you leave.")
        with st.form("study_final", clear_on_submit=False):
            st.markdown('<div class="closing-part">Part 3 of 3 · Looking '
                        'ahead</div>', unsafe_allow_html=True)
            picked = _ask_items(FINAL_ITEMS, "final", horizontal=True)
            submitted = st.form_submit_button("Finish", type="primary",
                                              width="stretch")

        if submitted:
            if not picked["bi_future"]:
                st.error("Please answer the first question. The comment "
                         "box is optional.")
            else:
                ok = study_logger.log_post_study(
                    session_id=st.session_state.study_session_id,
                    participant=st.session_state.study_participant,
                    answers=[
                        ("bi_future", f"{FINAL_ITEMS[0][1]} (1 strongly "
                         f"disagree to 5 strongly agree)",
                         picked["bi_future"]),
                        ("final_comments", FINAL_ITEMS[1][1],
                         picked["final_comments"]),
                    ],
                )
                study_logger.log_session_end(
                    session_id=st.session_state.study_session_id,
                    participant=st.session_state.study_participant,
                )
                st.session_state.session_finished_at = time.time()
                if not ok:
                    st.warning("Your answers could not be fully saved. "
                               "Tell the facilitator before you leave.")
                st.session_state.study_stage = "done"
                _request_scroll("top")
                st.rerun()

        if _is_facilitator():
            with st.expander("Facilitator"):
                st.caption("Skip this page. Under `dev` nothing is "
                           "recorded either way.")
                if st.button("Skip (development)", width="stretch",
                             key="skip_final"):
                    st.session_state.study_stage = "done"
                    _request_scroll("top")
                    st.rerun()


# ═══════════════════════════════════════════════════════════════
# Category feedback — asked each time a participant leaves a category
# ═══════════════════════════════════════════════════════════════
# The supervisor asked for a short questionnaire after each video category,
# so a participant judges a category while it is still fresh instead of
# only once at the end, when three categories have run together, and for
# the items to come from the research questions.
#
# Four statements and two optional boxes, in a window over the page like
# the reminder to rate. The statements are worded the same in every
# category. They were first written per category; the supervisor said one
# wording for all is fine too, and identical items make the categories
# directly comparable, which is what RQ1 needs. The category is named in
# the window's opening line, so "these videos" is never ambiguous.
#
#   cat_correct  RQ1, with RQ3 correctness. Did the answers about this
#                kind of video come out right.
#   cat_find     RQ3 finding and verifying. Did the frames shown lead to
#                the right part of the video, which is what lets an answer
#                be checked against it.
#   cat_rely     RQ3 usefulness and trust. Would they ask the system rather
#                than watch, for this kind of video. Trust measured as
#                reliance (Lee and See 2004).
#   cat_use      RQ3 usefulness for looking something up. Would they use
#                the system to find one specific part or piece of
#                information in a video. Added at the supervisor's request
#                (8 October 2026), who sees it as different from cat_rely:
#                rely is about asking instead of watching, this is about
#                going to a video for one particular thing, for example
#                coming back a week later for a detail that was forgotten.
#                The wording is the author's.
#
# The two open boxes ask for the good and the bad separately, on the
# supervisor's advice: one box for both tends to get one or the other.
#
# What is deliberately not asked here, because it is asked elsewhere: the
# per answer ratings (correctness, trust, helpfulness, right frame), and the
# closing page (workload, and trust in the system as a whole).
#
# Agreement on the same five point scale as the per answer ratings.

# The trigger needs at least this many answers in a category. One, so a
# set task category can never be skipped: a warm up or a short visit during
# free exploration is asked too, and is told apart afterwards by n_answers
# and position, which are stored with every row. Losing a task category's
# feedback cannot be repaired; an extra row can be filtered.
CAT_FEEDBACK_MIN_ANSWERS = 1

CATEGORY_FEEDBACK_STATEMENTS = [
    ("cat_correct", "The answers I got about these videos were correct."),
    ("cat_find", "The frames shown took me to the right part of the video."),
    ("cat_rely", "For videos like these, I would ask the system instead of "
                 "watching the whole video."),
    ("cat_use", "To find a specific part or information of a video, I "
                "would use this system."),
]
# (key, question, example shown in the empty box). One short example
# each, true of any kind of video, so a participant has a start without a
# list to pick from. It vanishes as soon as typing starts, and "optional"
# moved into the question so it is still said.
CATEGORY_FEEDBACK_OPEN = [
    ("cat_positive", "What worked well with these videos? (optional)",
     "For example: the frame took me straight to the right moment."),
    ("cat_negative", "What did not work well, or should be improved? "
                     "(optional)",
     "For example: an answer missed a detail that was in the video."),
]


def _category_feedback_items(category: str) -> list:
    """The questionnaire for a category, in the shape _ask_items takes.

    The same for every category; the category is named in the window.
    """
    agree = (AGREE_SCALE, AGREE_HINT, "one")
    return ([(k, text, *agree) for k, text in CATEGORY_FEEDBACK_STATEMENTS]
            + [(k, text, None, example, "text")
               for k, text, example in CATEGORY_FEEDBACK_OPEN])


def _note_category_answer():
    """Count an answer towards the category it was asked in."""
    cat = st.session_state.get("demo_category") or ""
    if not cat or cat == "Uploaded":
        return
    answers = st.session_state.setdefault("cat_answers", {})
    answers[cat] = answers.get(cat, 0) + 1
    # Answers per video, so the app knows when a category has its two
    # videos and when the one on screen has its three questions.
    videos = st.session_state.setdefault("cat_videos", {}).setdefault(cat, {})
    name = st.session_state.get("demo_video_name") or ""
    videos[name] = videos.get(name, 0) + 1


def _awaiting_feedback(category: str) -> bool:
    """True when a category has answers its feedback does not yet cover.

    That is a category never given feedback, or one the participant came
    back to and asked more questions in since. The second time, the new
    answers replace the earlier ones in the database (the event mirror
    keeps both), and the category keeps the position it was first given.
    """
    if not category or category == "Uploaded":
        return False
    answers = st.session_state.get("cat_answers", {}).get(category, 0)
    if answers < CAT_FEEDBACK_MIN_ANSWERS:
        return False
    given_at = st.session_state.get("cat_feedback_at", {}).get(category)
    return given_at is None or answers > given_at


def _ask_to_finish():
    """Ask before leaving the videos, rather than leave on one click.

    Finish session is offered after every rated answer, in the thanks
    window and under the ratings, from the first category on. One click
    used to go straight to the closing questionnaire, and there is no way
    back from it: the ratings lock on purpose, so the answers capture the
    moment rather than hindsight. A misclick there ended a session early.
    The window says what finishing means and, when fewer than the planned
    categories are done, how many are.
    """
    st.session_state.confirm_finish = True


def _close_finish_dialog():
    st.session_state.confirm_finish = False


@st.dialog("Finish the session?", on_dismiss=_close_finish_dialog)
def _finish_dialog():
    done = len(_categories_explored())
    planned = STUDY_CATEGORIES_PER_PARTICIPANT
    short = (f"You have explored {done} of {planned} categories. "
             if done < planned else "")
    st.markdown(
        f'<div class="thanks-body">{short}After this you answer a few '
        f'closing questions and cannot return to the videos.</div>',
        unsafe_allow_html=True,
    )
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Keep exploring", width="stretch", key="finish_no"):
            st.session_state.confirm_finish = False
            st.rerun()
    with c2:
        if st.button("Yes, finish", type="primary", width="stretch",
                     key="finish_yes"):
            st.session_state.confirm_finish = False
            _go_to_closing()
            st.rerun()


def _categories_explored() -> list:
    """Categories the participant has asked at least one answer in."""
    return [c for c, n in st.session_state.get("cat_answers", {}).items()
            if n >= CAT_FEEDBACK_MIN_ANSWERS]


def _open_category_feedback(category: str, next_step=None):
    """Open the feedback window for a category, then continue to next_step.

    next_step is {"video": video_info} to open a video afterwards, or
    {"library": category} to show that category's videos. With none the
    session is ending, and the closing page follows once every used
    category has its feedback. The page underneath stays as it is; the
    window is drawn over it on every run until it is answered.
    """
    st.session_state.cat_feedback_for = category
    st.session_state.cat_feedback_next = next_step


def _owed_before(target: str) -> str:
    """The category owed feedback before moving to target, or ''.

    Moving within the same category owes nothing. The category on screen
    is asked about first if more than one is owed.
    """
    owed = [c for c in st.session_state.get("cat_answers", {})
            if _awaiting_feedback(c) and c != target]
    if not owed:
        return ""
    current = st.session_state.get("demo_category") or ""
    return current if current in owed else owed[0]


def _videos_in(category: str) -> dict:
    """Answers per video in a category, for the videos asked about."""
    return st.session_state.get("cat_videos", {}).get(category) or {}


def _leaving_short(target: str) -> str:
    """The category on screen, if moving to target would leave it a video short.

    The task is two videos in each of three categories. A category with
    answers from only one video is held until it has a second, as long as
    fewer than three categories have their two; after that the
    participant explores freely. Moving within the same category, or
    leaving one with no answers, is never held. '' when the move is fine.
    """
    current = (st.session_state.get("demo_category") or ""
               if st.session_state.get("demo_loaded") else "")
    if not current or current == target:
        return ""
    if not 0 < len(_videos_in(current)) < MIN_VIDEOS_PER_CATEGORY:
        return ""
    complete = [c for c in st.session_state.get("cat_videos", {})
                if len(_videos_in(c)) >= MIN_VIDEOS_PER_CATEGORY]
    return current if len(complete) < STUDY_CATEGORIES_PER_PARTICIPANT else ""


def _can_switch() -> bool:
    """True once the category on screen has its task done, with more to come.

    The task is two videos with three questions about each, so "Switch
    to next category" is offered from the third question about the
    second video on, never after one question. In the last planned
    category Finish session is the way on instead.
    """
    cat = st.session_state.get("demo_category") or ""
    full = [v for v, asked in _videos_in(cat).items()
            if asked >= QUESTIONS_PER_VIDEO]
    return (len(full) >= MIN_VIDEOS_PER_CATEGORY
            and len(_categories_explored()) < STUDY_CATEGORIES_PER_PARTICIPANT)


def _switch_category():
    """Leave the category on screen for the library, to choose the next one.

    Through _go_to_category, so the four category questions come first,
    as for any other way of moving on.
    """
    _go_to_category("All")


def _close_more_videos():
    st.session_state.more_videos_for = ""


@st.dialog("One more video first", on_dismiss=_close_more_videos)
def _more_videos_dialog():
    """Says a category needs a second video before moving on, and how.

    Opened when a participant with answers from one video in a category
    tries another category (_leaving_short). The button takes them back
    to this category's videos; closing the window leaves them where they
    were.
    """
    cat = st.session_state.get("more_videos_for") or ""
    st.markdown(
        f'<div class="thanks-body">Please explore <b>at least one more '
        f'video</b> in <b>{html.escape(cat)}</b> before you switch. In each '
        f'category you use two videos, and ask three questions about '
        f'each.</div>',
        unsafe_allow_html=True,
    )
    if st.button(f"Choose another {cat} video", type="primary",
                 width="stretch", key="more_videos_go"):
        _close_more_videos()
        st.session_state.view = "library"
        st.session_state.selected_category = cat
        st.session_state.filter_request = cat
        _request_scroll("top")
        st.rerun()
    st.caption("Or close this window to stay where you are.")


def _go_to_category(category: str):
    """Show a category's videos, asking about the category being left first.

    This is the click that most reads as "I am moving on", a category
    button or filter, so it asks there and not only once a video from the
    new category is opened. A participant who clicked a category to look
    around and was not asked until they opened a video thought the
    feature was missing.

    A category with only one video is held first (_leaving_short). The
    library filter, if that was the click, goes back to where it was.
    """
    short = _leaving_short(category)
    if short:
        st.session_state.more_videos_for = short
        st.session_state.filter_request = st.session_state.get(
            "selected_category")
        return
    owed = _owed_before(category)
    if owed:
        _open_category_feedback(owed, {"library": category})
        return
    st.session_state.view = "library"
    st.session_state.selected_category = category
    st.session_state.filter_request = category
    _request_scroll("top")


def _go_to_closing():
    """End the session, asking for any category still owed feedback first.

    Every way out of the session comes through here, so the category a
    participant was working in when they pressed Finish is never skipped.
    The one on screen is asked first.
    """
    current = st.session_state.get("demo_category") or ""
    owed = [c for c in st.session_state.get("cat_answers", {})
            if _awaiting_feedback(c)]
    if owed:
        _open_category_feedback(current if current in owed else owed[0])
        return
    st.session_state.study_stage = "closing"
    _request_scroll("top")


def _finish_category_feedback():
    """Mark the category done and carry on to wherever the participant was going."""
    done = st.session_state.setdefault("cat_feedback_done", [])
    cat = st.session_state.get("cat_feedback_for") or ""
    if cat and cat not in done:
        done.append(cat)
    if cat:
        st.session_state.setdefault("cat_feedback_at", {})[cat] = (
            st.session_state.get("cat_answers", {}).get(cat, 0))
        positions = st.session_state.setdefault("cat_feedback_pos", {})
        positions.setdefault(cat, len(positions) + 1)
    next_step = st.session_state.get("cat_feedback_next") or {}
    st.session_state.cat_feedback_for = ""
    st.session_state.cat_feedback_next = None
    if next_step.get("video"):
        st.session_state.study_stage = "app"
        # The category just left is now done, so this load goes through.
        _load_demo_video(next_step["video"])
    elif next_step.get("library"):
        st.session_state.study_stage = "app"
        st.session_state.view = "library"
        st.session_state.selected_category = next_step["library"]
        st.session_state.filter_request = next_step["library"]
        _request_scroll("top")
    else:
        _go_to_closing()


def _restore_progress(progress: dict):
    """Carry on a resumed session from where it broke off.

    The counts that the category questions and the progress bar run on
    are rebuilt from the database (study_db.participant_progress). The
    next category is then asked about in the position it really has, a
    category already answered for is asked again only if more questions
    are asked in it, and the progress counts the categories done before
    the break. A fresh session id keeps the new answers' ids apart from
    the earlier ones.
    """
    feedback = progress["feedback"]
    order = sorted(feedback, key=lambda c: feedback[c][0])
    st.session_state.cat_answers = dict(progress["answers"])
    st.session_state.cat_videos = {c: dict(v) for c, v
                                   in progress["videos"].items()}
    st.session_state.cat_feedback_done = order
    st.session_state.cat_feedback_pos = {c: feedback[c][0] for c in order}
    st.session_state.cat_feedback_at = {c: feedback[c][1] for c in order}


@st.dialog("Before you move on", width="medium", dismissible=False)
def _category_feedback_dialog():
    """The short questionnaire about the category a participant just left.

    A window over the page, like the reminder to rate, so the participant
    stays where they were and sees it as a short stop rather than a new
    step. It cannot be closed by clicking beside it or by the corner cross,
    because the answers are needed; Continue is the only way on.
    """
    cat = st.session_state.get("cat_feedback_for") or ""
    style = category_style(cat)
    items = _category_feedback_items(cat)
    slug = category_slug(cat)
    again = cat in st.session_state.get("cat_feedback_at", {})
    lead = (f'You are leaving the <b>{html.escape(cat)}</b> videos again. '
            f'You asked more questions this time, so please answer the four '
            f'questions once more. Your new answers replace the earlier ones.'
            if again else
            f'You are leaving the <b>{html.escape(cat)}</b> videos. Four '
            f'quick questions about this video category. Please answer them.')
    st.markdown(
        f'<div class="catfb-chip">{_icon(style["icon"])} '
        f'{html.escape(cat)}</div>'
        f'<div class="catfb-lead">{lead}</div>',
        unsafe_allow_html=True,
    )
    with st.form(f"catfb_form_{slug}", clear_on_submit=False, border=False):
        picked = _ask_items(items, f"catfb_{slug}", horizontal=True)
        submitted = st.form_submit_button("Continue", type="primary",
                                          width="stretch")

    if submitted:
        missing = [q for k, q, _, _, kind in items
                   if kind != "text" and not picked.get(k)]
        if missing:
            st.error(f"Please answer the {len(missing)} question"
                     f"{'s' if len(missing) > 1 else ''} still open. The "
                     f"two boxes are optional.")
        else:
            ok = study_logger.log_category_feedback(
                session_id=st.session_state.study_session_id,
                participant=st.session_state.study_participant,
                category=cat,
                position=st.session_state.get("cat_feedback_pos", {}).get(
                    cat, len(st.session_state.get("cat_feedback_pos", {})) + 1),
                n_answers=st.session_state.get(
                    "cat_answers", {}).get(cat, 0),
                n_videos=len(st.session_state.get(
                    "cat_videos", {}).get(cat, {})),
                answers=[(k, q, picked[k]) for k, q, _, _, _ in items],
            )
            if not ok:
                st.session_state.catfb_save_failed = True
            _finish_category_feedback()
            st.rerun()

    if _is_facilitator():
        with st.expander("Facilitator"):
            st.caption("Skip this window. Under `dev` nothing is recorded "
                       "either way.")
            if st.button("Skip (development)", width="stretch",
                         key=f"catfb_skip_{slug}"):
                _finish_category_feedback()
                st.rerun()


def _render_done_page():
    """Goodbye, and a clean start for the next participant.

    The reset clears every piece of session state, so the next person gets
    a fresh session id, an empty question box and the login page, without
    the facilitator having to reload the browser and hope.
    """
    _render_floating_clock(final=True)
    _, mid, _ = st.columns([1, 2.6, 1])
    with mid:
        st.markdown(
            f"""
            <div class="done-card">
              <div class="done-mark">{_icon("check")}</div>
              <h2>Thank you</h2>
              <p>That is the end of the session. Your answers have been
                 saved under your participant code. You can leave the
                 screen as it is.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Start the next session", type="primary",
                     width="stretch", key="next_session"):
            st.session_state.clear()
            st.rerun()


# ═══════════════════════════════════════════════════════════════
# Header
# ═══════════════════════════════════════════════════════════════
def _session_clock(final: bool = False) -> str:
    """The clock's markup, or nothing before sign in.

    Time so far in whole minutes, counted from sign in: not a countdown
    and not seconds, because a running clock or a deadline would put time
    pressure on tasks meant to be self-paced, and the closing
    questionnaire leaves temporal demand out for that reason. With final
    it is stopped and reads as the total, for the Thank you page; the
    moment it stops is kept, so it reads the same however long the page
    stays open.
    """
    started = st.session_state.get("session_started_at")
    if not started:
        return ""
    if final:
        ended = st.session_state.setdefault("session_finished_at",
                                            time.time())
        mins = max(0, int(ended - started)) // 60
        return (f'<span class="session-timer" title="From sign in to the '
                f'end of the session.">{_icon("schedule")}'
                f'<span>Total time</span><b>{mins} min</b></span>')
    elapsed = max(0, int(time.time() - started))
    return (f'<span class="session-timer" data-elapsed="{elapsed}" '
            f'title="Counted from when you signed in. The session takes '
            f'about an hour, and there is no time limit on any question.">'
            f'{_icon("schedule")}<span>Time so far</span>'
            f'<b><span class="session-timer-min">{elapsed // 60}</span> min'
            f'</b></span>')


def _install_session_clock():
    """Move the clock on every few seconds, on whichever page shows it.

    Injected into the parent page like the other page scripts, and
    replaced on every run rather than added again.
    """
    components.html(
        """
        <script>
          (function () {
            const doc = window.parent.document;
            const old = doc.getElementById("mrag-session-clock");
            if (old) { old.remove(); }
            const s = doc.createElement("script");
            s.id = "mrag-session-clock";
            s.textContent = `
              // Time so far. The page is drawn with the seconds elapsed at
              // that moment; from then on the minutes are counted here, so
              // the clock moves without a rerun. The start is worked out
              // from the elapsed seconds rather than a timestamp, so a
              // browser clock that differs from the server's cannot throw
              // it off.
              if (window.__mragTimer) { clearInterval(window.__mragTimer); }
              window.__mragTick = function () {
                document.querySelectorAll(".session-timer[data-elapsed]")
                  .forEach(function (el) {
                    if (el.dataset.seen !== el.dataset.elapsed) {
                      el.dataset.seen = el.dataset.elapsed;
                      el.dataset.t0 = String(
                        Date.now() - Number(el.dataset.elapsed) * 1000);
                    }
                    const mins = Math.max(0, Math.floor(
                      (Date.now() - Number(el.dataset.t0)) / 60000));
                    const out = el.querySelector(".session-timer-min");
                    if (out && out.textContent !== String(mins)) {
                      out.textContent = String(mins);
                    }
                  });
              };
              window.__mragTick();
              window.__mragTimer = setInterval(window.__mragTick, 5000);
            `;
            doc.head.appendChild(s);
          })();
        </script>
        """,
        height=0,
    )


def _render_floating_clock(final: bool = False):
    """The clock in the top corner, on the pages without the header band.

    The sign in page has none, because the clock starts when it is left.
    The questions before and after the videos show it ticking, and the
    Thank you page shows the total, stopped.
    """
    clock = _session_clock(final)
    if not clock:
        return
    st.markdown(f'<div class="session-clock-float">{clock}</div>',
                unsafe_allow_html=True)
    if not final:
        _install_session_clock()


def _render_header():
    """The masthead.

    No status chips. Whether the backend is online and which model is
    generating are facts for whoever is running the study, not for the
    participant sitting in front of it, and both are already in Settings.

    The one thing on the right is how long the session has run, at the
    supervisor's request, so a participant can pace an hour that has no
    clock of its own. Time so far, in whole minutes, counted from sign in:
    not a countdown and not seconds, because a running clock or a deadline
    would put time pressure on tasks that are meant to be self-paced, and
    the closing questionnaire leaves temporal demand out for that reason.
    The page script moves it on every few seconds without a rerun.
    """
    st.session_state.setdefault("session_started_at", time.time())
    timer = _session_clock()
    st.markdown(
        f"""
        <div class="lab-header">
            {timer}
            <div class="lab-brand">
                <div class="lab-titlerow">
                    <span class="lab-logo">MRAG</span>
                    <h1 class="lab-title">{APP_TITLE_HTML}</h1>
                </div>
                <div class="lab-subtitle">
                    Multimodal video question answering
                    <span class="lab-byline">· Master&#39;s thesis by
                    <b>{AUTHOR}</b> · University of Bremen</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    _install_session_clock()


# ═══════════════════════════════════════════════════════════════
# Slim sidebar
# ═══════════════════════════════════════════════════════════════
def _is_facilitator() -> bool:
    """True when this session is the facilitator's own, not a participant's.

    The development skip button logs in as `dev`, and so does the pre-session
    check in the study script, so that code is the natural marker. Anything
    else is a real participant code and gets the participant's view.
    """
    return (st.session_state.get("study_participant", "").strip().lower()
            in ("", "dev"))


def _render_sidebar():
    with st.sidebar:
        # Which embedding provider is answering and which OCR engine ran
        # are facts for whoever is running the study. On a participant's
        # screen they are jargon in the first thing they read, and they
        # describe machinery the study is asking them to judge from the
        # outside. They stay under `dev`, where they are the quickest way
        # to see that the right backend is live.
        if _is_facilitator():
            st.markdown("### Status")
            gwdg_key = os.getenv("GWDG_API_KEY") or os.getenv("SAIA_API_KEY")
            gemini_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
            mistral_key = os.getenv("MISTRAL_API_KEY")
            use_local = os.getenv("USE_LOCAL_EMBEDDINGS", "false").lower() in ("true", "1", "yes")

            if gwdg_key:
                st.markdown(f'<span class="lab-chip ok">{_icon("check")} GWDG SAIA</span>', unsafe_allow_html=True)
            elif gemini_key:
                st.markdown(f'<span class="lab-chip ok">{_icon("check")} Gemini</span>', unsafe_allow_html=True)
            elif mistral_key:
                st.markdown(f'<span class="lab-chip warn">{_icon("warning")} Mistral</span>', unsafe_allow_html=True)
            else:
                st.markdown(f'<span class="lab-chip err">{_icon("close")} No API key</span>', unsafe_allow_html=True)

            if use_local:
                st.markdown(f'<span class="lab-chip ok">{_icon("check")} JinaCLIP-v2 local</span>', unsafe_allow_html=True)
            if OCR_ENGINE:
                st.markdown(f'<span class="lab-chip">{_icon("text_fields")} OCR · {OCR_ENGINE}</span>', unsafe_allow_html=True)

            st.markdown("---")

        st.markdown("### Loaded video")
        if st.session_state.demo_loaded and st.session_state.demo_video_name:
            title = st.session_state.demo_video_name
            if len(title) > 50:
                title = title[:47] + "…"
            st.markdown(f"**{title}**")
            if st.session_state.demo_category:
                sidebar_cat = category_style(st.session_state.demo_category)
                st.caption(f"Category: :material/{sidebar_cat['icon']}: "
                           f"{st.session_state.demo_category}")
            # A frame count is a fact about the index, not about the
            # video, and it invites a participant to reason about why one
            # video has nine and another four hundred.
            if _is_facilitator():
                fc = len(st.session_state.demo_frame_metadata)
                st.caption(f"{fc} frames indexed")
        else:
            st.caption("No video loaded.")
            # A participant has no tabs to name, so the pointer would
            # send them looking for something that is not there.
            st.caption("Pick one in **Watch & Ask**." if _is_facilitator()
                       else "Pick one from the list.")

        st.markdown("---")
        st.markdown("### Session")
        st.caption(f"Queries asked: **{st.session_state.session_query_count}**")
        # Kept off a participant's screen on purpose. A stopwatch beside
        # an answer they are about to rate for trust is a thumb on the
        # scale, and the same number is recorded for every answer anyway.
        if st.session_state.last_response_time and _is_facilitator():
            st.caption(f"Last response: **{st.session_state.last_response_time:.1f}s**")

        # ── User study ───────────────────────────────────────────
        # Set the participant code before a session starts. Answers and
        # ratings are logged either way, but without a code they cannot be
        # attributed, so the field is shown prominently rather than hidden
        # in Settings.
        st.markdown("---")
        st.markdown("### User study")
        # The participant and the condition are fixed at login, so they are
        # shown here rather than edited. An editable field mid-session is a
        # way to split one person's data across two codes by accident.
        who = st.session_state.get("study_participant", "").strip() or "anonymous"
        if who == "dev":
            st.caption(":material/build: Development session. Nothing you do here is "
                       "recorded, so there is nothing to delete afterwards.")
        else:
            st.caption(f"Participant **{who}** · condition "
                       f"**{st.session_state.get('study_condition', 'full')}**")
        # Row counts for the whole database, which is a progress readout
        # for the facilitator and a puzzle for a participant, who was
        # being told the study holds eighty-four answers while their own
        # counter above it read zero. The read is skipped as well as the
        # line, so a participant's sidebar does not open the database on
        # every rerun to print something they never see.
        if _is_facilitator():
            counts = study_logger.db_counts()
            st.caption(
                f"{counts['interactions']} answers · {counts['rated']} rated · "
                f"{counts['playbacks']} moments played"
            )

        # Ending goes through the closing questionnaire, which is where
        # the session is actually marked finished. A session that ends
        # without it has no closing scores, and the mark would say
        # "finished" about something that was not. It asks first, like
        # every other way out of the videos.
        if st.button("End session", width="stretch",
                     help="Opens the closing questionnaire. The session is "
                          "marked finished once it is submitted."):
            _ask_to_finish()
            st.rerun()

        if _is_facilitator():
            st.markdown("---")
            st.caption("Need to tune models or retrieval? Open the "
                       "**Settings** tab.")


# ═══════════════════════════════════════════════════════════════
# Video card grid
# ═══════════════════════════════════════════════════════════════
# Cards per row in the library. Four keeps a card wide enough for a
# readable thumbnail and a two line title on a laptop with the sidebar
# open, and halves the scrolling of the three-up grid it replaced.
LIBRARY_COLS = 4


# A video's picture in the library is its middle frame, unless the
# facilitator has chosen one, which is stored as "thumbnail_frame" in the
# video's demo_metadata.json. Picking the frame with the most on-screen text
# was tried on all 105 videos and rejected: it helped talks, where it found
# the title slide, but in sports the "text" is perimeter advertising and it
# chose wide shots of tiny players, and in vlogs it chose maps, calendars
# and web pages over people and places. Re-processing a video rewrites its
# metadata and drops the choice, which is right, because the frame numbers
# change and the middle frame takes over again.
def _is_blank(path) -> bool:
    """True for a frame that is close to one flat colour, such as a fade."""
    try:
        with Image.open(path) as im:
            small = im.convert("L").resize((64, 36))
        lo, hi = small.getextrema()
        return hi - lo < 40
    except Exception:
        return True


def _video_frames(video_path: str) -> list:
    return sorted((Path(video_path) / "frames").glob("*.png"))


def _frame_number(path) -> int:
    return int(Path(path).stem.rsplit("_", 1)[-1])


def _chosen_frame(video_path: str):
    """The frame the facilitator chose for this video, or None."""
    try:
        with open(Path(video_path) / "demo_metadata.json",
                  encoding="utf-8") as fh:
            chosen = json.load(fh).get("thumbnail_frame")
    except Exception:
        return None
    if chosen is None:
        return None
    for p in _video_frames(video_path):
        if _frame_number(p) == int(chosen):
            return p
    return None


def _thumbnail_frame(video_path: str):
    """The chosen frame, else the middle one, stepping past blank frames."""
    chosen = _chosen_frame(video_path)
    if chosen is not None:
        return chosen
    pngs = _video_frames(video_path)
    if not pngs:
        return None
    mid = len(pngs) // 2
    for i in sorted(range(len(pngs)), key=lambda i: abs(i - mid))[:15]:
        if not _is_blank(pngs[i]):
            return pngs[i]
    return pngs[mid]


def _thumbnail_stamp(video_path: str) -> tuple:
    """Changes when the frames or the chosen picture change."""
    out = []
    for name in ("frames", "demo_metadata.json"):
        try:
            out.append((Path(video_path) / name).stat().st_mtime)
        except OSError:
            out.append(0.0)
    return tuple(out)


@st.cache_data(show_spinner=False, max_entries=2048)
def _frame_jpeg(path: str, stamp, width: int = 480):
    """A small JPEG of one frame.

    The cards used to hand st.image the frame itself, a 1920 by 1080 PNG.
    Streamlit sent it at 1280 wide and the card drew it at about 290, so
    the library with every category showing downloaded 13.7 MB for 105
    pictures the size of a stamp. At 480 wide it stays sharp on a high
    density screen and weighs a few tens of kilobytes.
    """
    try:
        with Image.open(path) as im:
            im = im.convert("RGB")
            im.thumbnail((width, width))
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=80, optimize=True)
        return buf.getvalue()
    except Exception:
        return None


@st.cache_data(show_spinner=False, max_entries=1024)
def _card_thumbnail(video_path: str, stamp):
    """The library picture for a video, made once per server run."""
    frame = _thumbnail_frame(video_path)
    return _frame_jpeg(str(frame), stamp) if frame is not None else None


def _save_thumbnail_choice(video_path: str, frame_number):
    """Write the chosen frame into demo_metadata.json, or clear it."""
    meta_path = Path(video_path) / "demo_metadata.json"
    with open(meta_path, encoding="utf-8") as fh:
        meta = json.load(fh)
    if frame_number is None:
        meta.pop("thumbnail_frame", None)
    else:
        meta["thumbnail_frame"] = int(frame_number)
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, ensure_ascii=False)


def _close_thumbnail_dialog():
    st.session_state.thumb_pick_for = None


@st.dialog("Choose this video's picture", width="large",
           on_dismiss=_close_thumbnail_dialog)
def _thumbnail_dialog():
    """Twelve frames spread across the video, to pick the library picture.

    Facilitator only. The frames run from 5 to 95 per cent of the video,
    skipping blank ones, with the one in use first if it is not among
    them. The choice is saved at once and shows on the card when the
    window closes.
    """
    video = st.session_state.get("thumb_pick_for") or {}
    path = video.get("path", "")
    pngs = _video_frames(path)
    if not pngs:
        st.info("This video has no frames to choose from.")
        return
    st.markdown(f"**{html.escape(video.get('name', ''))}**")
    current = _thumbnail_frame(path)
    chosen = _chosen_frame(path)
    st.caption("In use: " + ("your choice" if chosen is not None else
                             "the middle frame (automatic)"))

    lo, hi = int(len(pngs) * 0.05), max(int(len(pngs) * 0.95) - 1, 0)
    step = max((hi - lo) / 15, 1)
    spread = sorted({pngs[min(int(lo + k * step), len(pngs) - 1)]
                     for k in range(16)})
    options = [p for p in spread if not _is_blank(p)][:12]
    if current is not None and current not in options:
        options = [current] + options[:11]

    stamp = _thumbnail_stamp(path)
    for start in range(0, len(options), 4):
        cols = st.columns(4, gap="small")
        for p, col in zip(options[start:start + 4], cols):
            with col:
                shot = _frame_jpeg(str(p), stamp, 320)
                if shot:
                    st.image(shot, width="stretch")
                in_use = current is not None and p == current
                if st.button("In use" if in_use else "Use this",
                             key=f"usethumb_{p.stem}", disabled=in_use,
                             type="secondary", width="stretch"):
                    _save_thumbnail_choice(path, _frame_number(p))
                    st.session_state.thumb_pick_for = None
                    st.rerun()

    c1, c2 = st.columns(2)
    with c1:
        if st.button("Back to automatic", width="stretch",
                     disabled=chosen is None, key="thumb_auto"):
            _save_thumbnail_choice(path, None)
            st.session_state.thumb_pick_for = None
            st.rerun()
    with c2:
        if st.button("Close", width="stretch", key="thumb_close"):
            st.session_state.thumb_pick_for = None
            st.rerun()


def _render_video_card(video: dict, container, show_category: bool = False):
    """One video in the library: picture, length, title and a button.

    The category badge appears only where cards of different categories
    sit together, in search results. On a category's own row or page it
    would repeat the heading above it on every card. "Indexed" is said only
    when it is not true, because on a finished corpus it was the same word
    on all 105 cards, and the frame and OCR counts are for the facilitator.
    """
    cat_key = video.get("category", "")
    accent = category_style(cat_key)
    is_loaded = (
        st.session_state.demo_loaded
        and st.session_state.demo_video_name == video["name"]
    )

    # A key rather than a wrapper div, because st.container(border=True)
    # renders as a plain stVerticalBlock that is indistinguishable in CSS
    # from every other vertical block on the page. Streamlit stamps
    # .st-key-<key> onto it, which gives the card rules something to bind
    # to without also catching the frames shown under an answer. Keyed on
    # the folder, which is unique, where a cut of the title is not.
    uid = hashlib.md5(video["path"].encode("utf-8")).hexdigest()[:10]
    card_key = f"vidcard_{uid}"

    with container:
        with st.container(border=True, key=card_key):
            thumb = _card_thumbnail(video["path"],
                                    _thumbnail_stamp(video["path"]))
            if thumb:
                st.image(thumb, width="stretch")
            else:
                st.markdown(
                    f"""
                    <div style="aspect-ratio: 16/9; background: {accent['bg']};
                                color: {accent['fg']}; border-radius: 6px;
                                display: flex; align-items: center; justify-content: center;
                                font-size: 12px; font-weight: 500;">
                        {_icon(accent['icon'])} {accent['label']}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # Length, laid over the thumbnail the way every video player
            # in the world puts it, so it needs no label to be understood.
            length = format_duration(video.get("duration_sec", 0))
            if length:
                st.markdown(
                    f'<span class="card-duration">{length}</span>',
                    unsafe_allow_html=True,
                )

            badge = (
                f'<span class="card-badge" style="background: {accent["bg"]};'
                f' color: {accent["fg"]}; border-color: {accent["line"]};">'
                f'{_icon(accent["icon"])} {accent["label"]}</span>'
                if show_category else "<span></span>"
            )
            # The loaded video needs no label of its own: its button reads
            # "Back to this video", and a label row would make that one
            # card taller than the rest of its row.
            if not video.get("has_index"):
                status = (f'<span class="card-status" style="color: {WARN};">'
                          f'{_icon("build")} Build needed</span>')
            else:
                status = ""
            if show_category or status:
                st.markdown(f'<div class="card-meta">{badge}{status}</div>',
                            unsafe_allow_html=True)

            # Two lines at most, with the full title on hover, so a long
            # name does not make its card taller than the rest of the row.
            title = html.escape(video["name"])
            st.markdown(f'<div class="card-title" title="{title}">{title}'
                        f'</div>', unsafe_allow_html=True)

            if _is_facilitator():
                with st.container(horizontal=True, key=f"facts_{uid}",
                                  vertical_alignment="center"):
                    # Short, so the picture button stays on the same line.
                    st.caption(f"{video.get('frame_count', 0)} frames · "
                               f"{video.get('frames_with_text', 0)} OCR")
                    if st.button(":material/wallpaper:", key=f"pic_{uid}",
                                 type="tertiary", width="content",
                                 help="Choose this video's picture"):
                        st.session_state.thumb_pick_for = {
                            "path": video["path"], "name": video["name"]}
                        st.rerun()

            if is_loaded:
                # The loaded video's card takes the participant back to it,
                # rather than sitting there as a greyed out "Active".
                if st.button(":material/undo: Back to this video",
                             key=f"back_{uid}", width="stretch"):
                    st.session_state.view = "session"
                    st.rerun()
            elif st.button("Open video", key=f"open_{uid}", type="primary",
                           width="stretch"):
                _load_demo_video(video)
                st.rerun()


def _render_video_grid(videos: list, show_category: bool = False):
    """Video cards, LIBRARY_COLS to a row."""
    if not videos:
        st.info("No videos in this category yet.")
        return
    for row_start in range(0, len(videos), LIBRARY_COLS):
        row = videos[row_start:row_start + LIBRARY_COLS]
        # A short last row keeps its cards the same width as the rest,
        # because the empty columns are created all the same.
        cols = st.columns(LIBRARY_COLS, gap="small")
        for v, c in zip(row, cols):
            _render_video_card(v, c, show_category)


# ═══════════════════════════════════════════════════════════════
# Watch & Ask: selected video pane (player + ask interface)
# ═══════════════════════════════════════════════════════════════
def _render_video_player_column():
    """Left column (45%) — HTML5 video player + metadata chips.

    When "Play this moment" was clicked under an answer frame, the player
    starts at that moment (autoplay) instead of at 0. If the browser blocks
    autoplay, the video is still seeked to the right position — the user
    only has to press play.
    """
    video_file = st.session_state.get("demo_video_file", "")
    if video_file and os.path.exists(video_file):
        # Rendered plainly and never rebuilt. Jumping to a moment seeks this
        # element instead of replacing it, which is what keeps playback
        # working after the viewer has paused.
        st.video(_video_source(video_file))
        if st.session_state.get("play_label"):
            jump_col, reset_col = st.columns([3, 1])
            with jump_col:
                st.markdown(
                    f'<div class="frame-caption">{_icon("play_arrow")} Playing moment at '
                    f'{st.session_state.get("play_label", "")}</div>',
                    unsafe_allow_html=True,
                )
            with reset_col:
                if st.button("↺ Start", key="player_reset_seek",
                             help="Play from the beginning again"):
                    st.session_state.play_label = ""
                    _request_play(0.0)
                    st.rerun()
    else:
        # Fallback when no .mp4 is present (e.g. just-uploaded videos)
        st.markdown(
            f"""
            <div style="aspect-ratio: 16/9; background: {SURFACE_SUNK};
                        border-radius: 8px; display: flex;
                        align-items: center; justify-content: center;
                        color: {INK_MUTED}; font-size: 12px;">
                Video file not available for playback
            </div>
            """,
            unsafe_allow_html=True,
        )

    # The video's name, directly under the video. Full length rather than
    # truncated, because down here it has the width of the column and a
    # participant reading it should not have to guess at an ellipsis.
    cat = st.session_state.get("demo_category", "")
    cat_style = category_style(cat)
    title = st.session_state.get("demo_video_name", "")
    if title:
        st.markdown(
            f'<div class="video-title-block">'
            f'<h3 class="video-title">{html.escape(title)}</h3>'
            f'<span class="video-title-cat" style="background:{cat_style["bg"]};'
            f'color:{cat_style["fg"]};border-color:{cat_style["line"]};">'
            f'{_icon(cat_style["icon"])} {cat_style["label"]}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

    # Metadata chips below player
    meta = st.session_state.demo_video_metadata
    fm = st.session_state.demo_frame_metadata
    fc = len(fm)
    wt = sum(1 for m in fm if m.get("has_text"))
    tlen = len(meta.get("transcription", ""))
    chips = [
        f"{fc} frames",
        f"{wt} with OCR",
    ]
    if tlen > 0:
        chips.append(f"audio: {tlen} chars")
    chips_html = "".join(
        f'<span class="video-meta-chip">{c}</span>' for c in chips
    )
    st.markdown(
        f'<div class="video-meta-strip">{chips_html}</div>',
        unsafe_allow_html=True,
    )


def _query_key() -> str:
    """Key of the question box right now.

    The key carries a counter so that clearing can mint a brand new
    widget. Removing a widget's key from session_state does not empty the
    box, because Streamlit restores the value the browser still holds on
    the next run, which is why the Clear button appeared to do nothing.
    A key that has never been seen before has no stored value to restore.
    """
    return f"watch_query_input_{st.session_state.get('query_nonce', 0)}"


def _rating_outstanding() -> bool:
    """True when the answer on screen can be rated and has not been.

    Three cases deliberately return False, because in each of them there
    is nothing to insist on: before the first answer of a session, after
    Clear has emptied the panel, and when a question failed, which leaves
    an error in place of an answer and no scales to fill in.
    """
    if not st.session_state.get("last_response"):
        return False
    query_id = st.session_state.get("last_query_id", "")
    if not query_id:
        return False
    return query_id not in st.session_state.get("rated_query_ids", set())


def _hold_for_rating() -> bool:
    """Refuse a new question while the last answer is unrated.

    Ratings are the study's measurement, and an answer left unrated is a
    data point that cannot be recovered afterwards. The prompt above the
    scales already asks; this is what happens when somebody scrolls past
    it to the question box anyway. It says so where the scales are rather
    than where the question was typed, because that is where the page is
    about to take them.
    """
    if not _rating_outstanding():
        return False
    st.session_state.rating_nag = True
    _request_scroll("rate")
    st.rerun()


def _clear_question_box():
    """Empty the question box on the next run."""
    st.session_state.query_nonce = st.session_state.get("query_nonce", 0) + 1


def _install_enter_to_submit():
    """Make Enter submit the question box and Shift+Enter open a new line.

    A text area treats Enter as a newline, which is right for Shift+Enter
    and wrong for Enter on a box whose whole purpose is one question. There
    is no Streamlit option for this, so the key is caught in the browser.

    Enter is turned into Ctrl+Enter, which Streamlit already treats as
    "apply" on a text area. Blur was the obvious alternative and it does
    not work: the box loses focus and the value is never committed, so
    on_change never fires and the question is silently dropped.

    Two things make this survive, and both were learned by getting them
    wrong.

    The handler is written into the parent page as a script element rather
    than registered from in here, so the function belongs to the page. A
    listener registered directly from this component would belong to its
    iframe, and Streamlit rebuilds that iframe, leaving a dead listener
    behind.

    And it reinstalls on every run instead of once behind a flag,
    replacing whatever it installed last time. A flag is what turns a
    single dead listener into a permanent one, because the flag survives on
    the parent document and stops anything live ever being put back.
    Reinstalling costs nothing and cannot get stuck.
    """
    components.html(
        """
        <script>
          (function () {
            const doc = window.parent.document;
            const old = doc.getElementById("mrag-enter-submit");
            if (old) { old.remove(); }
            const s = doc.createElement("script");
            s.id = "mrag-enter-submit";
            s.textContent = `
              if (window.__mragEnterHandler) {
                document.removeEventListener(
                  "keydown", window.__mragEnterHandler, true);
              }
              window.__mragEnterHandler = function (e) {
                // Shift+Enter is a new line and is left alone. The ctrl
                // and meta guard also stops the synthetic event below
                // coming back round and recursing.
                if (e.key !== "Enter" || e.shiftKey || e.ctrlKey || e.metaKey) {
                  return;
                }
                const el = e.target;
                if (!el || el.tagName !== "TEXTAREA") { return; }
                if (!el.closest('[class*="st-key-watch_query_input"]')) {
                  return;
                }
                e.preventDefault();
                e.stopPropagation();
                el.dispatchEvent(new KeyboardEvent("keydown", {
                  key: "Enter", code: "Enter", keyCode: 13, which: 13,
                  ctrlKey: true, bubbles: true, cancelable: true
                }));
                // The commit above only stores the text. Asking is the
                // button's job, so Enter presses it, and a click outside
                // the box, which also commits, no longer asks anything.
                setTimeout(function () {
                  const b = document.querySelector(
                    '[class*="st-key-watch_ask_btn"] button');
                  if (b) { b.click(); }
                }, 60);
              };
              document.addEventListener(
                "keydown", window.__mragEnterHandler, true);
            `;
            doc.head.appendChild(s);
          })();
        </script>
        """,
        height=0,
    )


def _install_click_feedback():
    """Colour a button the moment it is pressed, and keep it coloured while
    the work it started is running.

    Streamlit reruns the whole script on a click, so the button is redrawn
    with no memory of having been pressed. Between the press and the redraw
    there is nothing to say the click landed, and loading a video takes
    seconds, which is long enough for someone to press it again.

    A class is added on pointerdown, which is immediate, and it travels with
    the element until Streamlit replaces it, which is exactly the length of
    the work. Two things stop it sticking if Streamlit reuses the node
    instead of replacing it: the next click clears every marker, and a
    thirty second cap clears it anyway. It can flash off early, it cannot
    stay on forever.

    Injected into the parent page rather than registered from this iframe,
    and reinstalled every run, for the same reasons as the Enter handler.
    """
    components.html(
        """
        <script>
          (function () {
            const doc = window.parent.document;
            const old = doc.getElementById("mrag-click-feedback");
            if (old) { old.remove(); }
            const s = doc.createElement("script");
            s.id = "mrag-click-feedback";
            s.textContent = `
              if (window.__mragClickHandler) {
                document.removeEventListener(
                  "pointerdown", window.__mragClickHandler, true);
              }
              // One video at a time. A moment playing in a frame card and
              // the main player above it both played at once, talking over
              // each other. Whichever starts pauses every other. Media
              // events do not bubble, so this listens in the capture phase,
              // which still sees them.
              if (window.__mragPlayHandler) {
                document.removeEventListener(
                  "play", window.__mragPlayHandler, true);
              }
              window.__mragPlayHandler = function (e) {
                const started = e.target;
                if (!started || started.tagName !== "VIDEO") { return; }
                document.querySelectorAll("video").forEach(function (v) {
                  if (v !== started && !v.paused) { v.pause(); }
                });
              };
              document.addEventListener("play", window.__mragPlayHandler, true);
              // Scrolls to the progress panel when it appears, not when
              // the button is pressed. Pressing it is too early: the click
              // starts a rerun, and the rerun resets the scroll position a
              // moment later, so a scroll at click time is visibly undone.
              // The panel appearing is the first moment there is something
              // to look at and the last thing that moves the page.
              window.__mragScrollToStatus = function () {
                const main = document.querySelector('[data-testid="stMain"]');
                if (!main) { return; }
                const panel = [...document.querySelectorAll(
                  '[data-testid="stExpander"]')].find(function (e) {
                    return e.innerText.indexOf("Searching the video") === 0
                        || e.innerText.indexOf("Searching the video") === 1;
                  });
                if (!panel) { window.__mragScrolled = false; return; }
                if (window.__mragScrolled) { return; }
                window.__mragScrolled = true;
                const band = document.querySelector(".lab-header");
                const clear = (band ? band.getBoundingClientRect().height : 0)
                              + 16;
                const t = panel.getBoundingClientRect().top;
                const m = main.getBoundingClientRect().top;
                main.scrollTop += (t - m) - clear;
              };
              if (window.__mragStatusObserver) {
                window.__mragStatusObserver.disconnect();
              }
              window.__mragStatusObserver = new MutationObserver(function () {
                window.__mragScrollToStatus();
              });
              window.__mragStatusObserver.observe(document.body,
                {childList: true, subtree: true, characterData: true});
              // A frame is its own play button. The button underneath it
              // stays, because it names the moment and a keyboard user
              // needs something focusable, but the picture is the thing
              // people aim at and it was inert. The click is forwarded to
              // that button rather than duplicating what it does, so the
              // playback still goes through the same path and is still
              // logged.
              window.__mragWireFrames = function () {
                document.querySelectorAll('[class*="st-key-evframe_"]')
                  .forEach(function (card) {
                    const img = card.querySelector('[data-testid="stImage"]');
                    // Specifically the play button. Streamlit puts its own
                    // fullscreen toggle inside every image, and it comes
                    // first in the DOM, so a plain querySelector("button")
                    // finds that one and a click on the frame opened
                    // fullscreen instead of playing anything.
                    if (!img || img.dataset.mragWired) { return; }
                    img.dataset.mragWired = "1";
                    img.style.cursor = "pointer";
                    img.addEventListener("click", function (e) {
                      // Found now, not when this listener was attached.
                      // Streamlit keeps the picture between answers and
                      // replaces the button underneath it, so a button
                      // captured at wiring time is detached by the second
                      // answer and clicking it does nothing at all. The
                      // guard above sees the same picture and skips it, so
                      // nothing ever repaired itself either.
                      const live = e.currentTarget.closest(
                        '[class*="st-key-evframe_"]');
                      const btn = live && live.querySelector(
                        '[class*="st-key-play_"] button');
                      if (btn) { btn.click(); }
                    });
                  });
              };
              // Reaching for the question box with a rating still open
              // rings a bell. A script cannot set session state, so it
              // presses a button that Python renders only while a rating
              // is open and that is never seen; Python sees the press and
              // opens the window.
              //
              // One listener on the document, not one attached to the box.
              // Attaching to the box meant a flag on the node saying it
              // was wired, and Streamlit hands back a node carrying that
              // flag with the listener gone, so the bell went quiet and
              // nothing ever re-rang it. This is registered fresh on
              // every run and has nothing to go stale.
              if (window.__mragNagHandler) {
                document.removeEventListener(
                  "pointerdown", window.__mragNagHandler, true);
              }
              window.__mragNagHandler = function (e) {
                // Not while a window is already open. Opening one moves
                // focus, and letting it settle back fired this again,
                // which pressed the button again, which reran Streamlit,
                // which closed the window that had just opened.
                if (document.querySelector('[role="dialog"]')) { return; }
                const inBox = e.target && e.target.closest
                  ? e.target.closest('[class*="st-key-watch_query_input"]')
                  : null;
                if (!inBox) { return; }
                const t = document.querySelector(
                  '[class*="st-key-rate_nag_trigger"] button');
                if (t) { t.click(); }
              };
              document.addEventListener(
                "pointerdown", window.__mragNagHandler, true);
              window.__mragWireFrames();
              if (window.__mragFrameObserver) {
                window.__mragFrameObserver.disconnect();
              }
              // Undoes the masthead listener a tab loaded before this
              // change is still running. Removing the script element does
              // not remove what it registered, so without this a browser
              // left open since then keeps vibrating the band until it is
              // reloaded.
              if (window.__mragBandHandler) {
                const prev = document.querySelector('[data-testid="stMain"]');
                if (prev) {
                  prev.removeEventListener("scroll", window.__mragBandHandler);
                }
                window.__mragBandHandler = null;
              }
              window.__mragApplyBand = null;
              document.querySelectorAll(".lab-header.is-compact")
                .forEach(function (b) { b.classList.remove("is-compact"); });
              window.__mragFrameObserver = new MutationObserver(function () {
                window.__mragWireFrames();
              });
              window.__mragFrameObserver.observe(document.body,
                {childList: true, subtree: true});

              window.__mragClickHandler = function (e) {
                const b = e.target && e.target.closest
                  ? e.target.closest("button") : null;
                document.querySelectorAll(".mrag-busy")
                  .forEach(function (x) { x.classList.remove("mrag-busy"); });
                if (!b) { return; }
                b.classList.add("mrag-busy");
                setTimeout(function () { b.classList.remove("mrag-busy"); },
                           30000);
              };
              document.addEventListener(
                "pointerdown", window.__mragClickHandler, true);
            `;
            doc.head.appendChild(s);
          })();
        </script>
        """,
        height=0,
    )


def _question_submitted():
    """Fired when the question box is committed, which Enter does.

    Streamlit runs widget callbacks before the script body, so this only
    records that a question was entered. The body acts on it once the page
    is being drawn.
    """
    if (st.session_state.get(_query_key()) or "").strip():
        st.session_state.question_entered = True


def _render_ask_column():
    """Right column (55%) — suggested questions, question box, Get Answer.

    Two interaction rules, both from the supervisor review.

    Clicking a suggestion answers it immediately rather than only filling
    the box. The answer section is rendered after this column, so calling
    the query here means the answer appears in the same run.

    The question box is a form, so pressing Enter submits it exactly like
    the button. A form is what gives Enter that behaviour in Streamlit, and
    it also means the box and the button cannot disagree about the text.
    """

    # Header for suggestion section
    st.markdown(
        f"""
        <div class="suggest-hint">
            <span class="suggest-hint-icon">{_icon("lightbulb")}</span>
            <span class="suggest-hint-label">Suggested questions</span>
        </div>
        <p class="suggest-hint-desc">Click a question to start, or write your own below.</p>
        """,
        unsafe_allow_html=True,
    )

    # Always offer four starting points — curated for this video when
    # available, otherwise sensible defaults for its category.
    suggestions = _suggested_questions(
        st.session_state.get("demo_category", ""),
        st.session_state.demo_sample_questions or [],
    )
    # A suggestion is answered on click. The box is filled too, so the
    # participant can see what was asked and edit it for a follow-up. The
    # answer is worked out further down, under Get answer, so its progress
    # panel appears in the same place whichever way the question was
    # asked; run here, it opened in the middle of the suggestion list.
    suggested = None
    for i, sug in enumerate(suggestions):
        if st.button(
            sug,
            key=f"sug_btn_{i}",
            width="stretch",
            # Default type="secondary" so it picks up the card style.
        ):
            if not _hold_for_rating():
                st.session_state[_query_key()] = sug
                suggested = sug

    # Spacer
    st.markdown('<div style="height: 8px;"></div>', unsafe_allow_html=True)

    # Custom question label
    st.markdown(
        f"""
        <div class="suggest-hint">
            <span class="suggest-hint-icon">{_icon("edit")}</span>
            <span class="suggest-hint-label">Your question</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # A text area, so a long question can wrap and Shift+Enter can open a
    # new line. A single-line input was used before, which meant Shift+Enter
    # had nowhere to put a newline and fell through to submitting, and a
    # question longer than the box scrolled sideways out of sight.
    #
    # Enter on its own still submits. Nothing in Streamlit does that for a
    # text area, so _install_enter_to_submit below intercepts the key in the
    # browser. Commit happens through the on_change callback, which fires on
    # blur. The callback only raises a flag, because widget callbacks run
    # before the script body and so cannot draw the progress UI that
    # answering needs.
    # Invisible, and only here while a rating is open. The browser presses
    # it when the box takes focus; this is the only way a script can tell
    # Python that something happened on the page.
    if _rating_outstanding():
        if (st.button("Rate first", key="rate_nag_trigger")
                and not st.session_state.get("cat_feedback_for")):
            _rate_first_dialog()

    query = st.text_area(
        "Your question",
        key=_query_key(),
        height=88,
        placeholder="Type a question and press Enter. Shift and Enter for a new line.",
        label_visibility="collapsed",
    )
    _install_enter_to_submit()

    # The button is never disabled. Streamlit only learns the typed text
    # when the box commits, so a button disabled on the previous run's value
    # can be greyed out at the exact moment the user wants to press it. The
    # emptiness check happens when the click is handled instead.
    cta1, cta2 = st.columns([2, 1])
    with cta1:
        ask_clicked = st.button(
            "Get answer →",
            type="primary",
            width="stretch",
            key="watch_ask_btn",
        )
    with cta2:
        cleared = st.button("Clear", width="stretch", key="watch_clear_btn")

    entered = st.session_state.pop("question_entered", False)

    if cleared:
        _clear_question_box()
        st.session_state.last_response = None
        st.rerun()
    elif suggested:
        _run_query(suggested)
    elif (ask_clicked or entered) and query and query.strip():
        if not _hold_for_rating():
            _run_query(query)


# ═══════════════════════════════════════════════════════════════
# Watch & Ask: answer + frames area (chat style)
# ═══════════════════════════════════════════════════════════════
def _render_answer_section():
    if not st.session_state.last_response:
        return

    elapsed = st.session_state.last_response_time or 0.0
    response = st.session_state.last_response
    user_q = st.session_state.last_query
    images = st.session_state.last_frames
    fm = st.session_state.demo_frame_metadata
    # Show whichever model actually generated the answer.
    if st.session_state.get("llm_provider") == "openai":
        model = st.session_state.get("openai_vision_model", "gpt-5.4")
    else:
        model = st.session_state.gwdg_vision_model

    # No numeral. ① and ② are the two steps of the upload flow, which
    # only the facilitator can reach, so a participant met a step three
    # with no step one or two anywhere on their screen.
    #
    # The seconds and the model name are the facilitator's. They were
    # printed twice, here and again over the answer itself, and a
    # stopwatch beside an answer somebody is about to rate for trust is
    # a thumb on the scale, which is why the same number already left
    # the sidebar.
    meta = (f'<span class="step-meta">{elapsed:.1f}s · {model}</span>'
            if _is_facilitator() else "")
    st.markdown(f'<div class="step-label">Answer{meta}</div>',
                unsafe_allow_html=True)

    with st.container(border=True):
        # User bubble
        safe_q = (user_q.replace("&", "&amp;")
                       .replace("<", "&lt;").replace(">", "&gt;"))
        st.markdown(
            f"""
            <div class="user-bubble">
                <div class="user-avatar">{_icon("person")}</div>
                <div class="user-content">
                    <div class="answer-label">You</div>
                    <div class="user-text">{safe_q}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Model bubble (head only — frames + feedback rendered as
        # native Streamlit components below for proper interaction)
        safe_r = _format_answer_html(response)
        num_frames = sum(1 for p in images if p and os.path.exists(p))
        meta_row = (
            f'<div class="answer-meta-row">'
            f'<span class="answer-label">Model</span>'
            f'<span class="answer-tag">{model}</span>'
            f'<span class="answer-label">{elapsed:.1f}s · {num_frames} frames</span>'
            f'</div>'
        ) if _is_facilitator() else ""
        # One line, no indentation. With the meta row empty this was a
        # blank line inside an indented block, and Markdown reads four
        # spaces after a blank line as a code block, so the answer came
        # out as its own raw HTML on screen.
        st.markdown(
            f'<div class="answer-bubble">'
            f'<div class="answer-avatar">MRAG</div>'
            f'<div class="answer-content">{meta_row}'
            f'<div class="answer-text">{safe_r}</div>'
            f'</div></div>',
            unsafe_allow_html=True,
        )

        # Frame grid — native Streamlit components so they render reliably.
        # Each frame gets a "Play this moment" button that seeks the player
        # above to the segment this frame stands for.
        if num_frames > 0:
            valid_paths = [p for p in images if p and os.path.exists(p)][
                : st.session_state.max_display_frames
            ]
            # The frames are the argument this project makes, so they are
            # introduced as evidence rather than left as images trailing
            # after the text.
            st.markdown(
                f'''<div class="evidence-head">
                     <span class="evidence-title">Where this came from</span>
                     <span class="evidence-count">{len(valid_paths)} moment{"s" if len(valid_paths) != 1 else ""}</span>
                   </div>''',
                unsafe_allow_html=True,
            )
            video_playable = bool(
                st.session_state.get("demo_video_file")
                and os.path.exists(st.session_state.get("demo_video_file", ""))
            )
            # A single frame in a full-width column dominates the page, so one
            # and two results are laid out in the same grid the three-result
            # case uses. Every answer then shows frames at a similar size.
            n = len(valid_paths)
            if n == 1:
                cols = st.columns([1, 2, 1])[1:2]
            elif n == 2:
                cols = st.columns([2, 2, 1])[:2]
            else:
                cols = st.columns(n)
            for i, (col, path) in enumerate(zip(cols, valid_paths)):
                with col:
                    # Keyed so the timestamp can be laid over the image.
                    # Streamlit gives st.image no slot for an overlay, and a
                    # div from st.markdown never becomes its ancestor, so the
                    # key is the only reliable hook.
                    frame_key = f"evframe_{st.session_state.session_query_count}_{i}"
                    playing = st.session_state.get("inline_play") or {}
                    is_playing = playing.get("key") == frame_key
                    with st.container(key=frame_key):
                        try:
                            meta = next(
                                (m for m in fm if m.get("file_path") == path), None,
                            )
                            ts = (meta or {}).get("timestamp_str", "")
                            if is_playing:
                                # The picture gives way to the video, in the
                                # same card, from the frame's own moment.
                                # Autoplay is allowed here because the
                                # participant has just clicked on the page,
                                # which is the activation browsers require.
                                st.video(
                                    _video_source(
                                        st.session_state.demo_video_file),
                                    start_time=int(playing["start"]),
                                    autoplay=True,
                                )
                            else:
                                img = Image.open(path)
                                st.image(img, width="stretch")
                            st.markdown(
                                f'''<span class="frame-rank">{i + 1}</span>
                                    <span class="frame-stamp">{ts or "—"}</span>''',
                                unsafe_allow_html=True,
                            )
                            if meta is not None and video_playable:
                                start = _moment_start(meta)
                                if is_playing:
                                    if st.button(
                                        ":material/image: Back to the frame",
                                        key=f"play_{st.session_state.session_query_count}_{i}",
                                        width="stretch",
                                    ):
                                        st.session_state.inline_play = None
                                        st.rerun()
                                elif st.button(
                                    f":material/play_arrow: Play from {_fmt_ts(start)}",
                                    key=f"play_{st.session_state.session_query_count}_{i}",
                                    width="stretch",
                                    help="Plays the video here, from this moment",
                                ):
                                    _play_inline(
                                        frame_key, start,
                                        frame_number=meta.get("frame_number"),
                                    )
                        except Exception as e:
                            st.caption(f"Could not load image: {e}")
        else:
            # No frames: retrieval abstained because no moment in this video
            # was judged relevant. Saying so is more honest than showing the
            # nearest-but-unrelated frames.
            # Designed rather than left as a default info box. A
            # participant judging a refusal is one of the things the study
            # measures, and a refusal that looks like an error gets judged
            # as an error.
            st.markdown(
                f'''<div class="abstain">
                     <div class="abstain-mark">{_icon("search_off")}</div>
                     <div>
                       <div class="abstain-title">No matching moment in this video</div>
                       <div class="abstain-body">Nothing on screen answers this, so
                         no frame is shown rather than the nearest unrelated one.
                         The answer above comes from the transcript and the
                         on-screen text.</div>
                     </div>
                   </div>''',
                unsafe_allow_html=True,
            )

        # Per-answer rating, the study's main quantitative instrument.
        # Ratings go straight into the database, so the study needs no
        # separate rating sheet.
        #
        # No save button. A set saves itself the moment the last scale is
        # answered, which removes the one step a participant can forget
        # while looking at the next question they want to ask.
        #
        # The scales stay on screen and stay editable afterwards. Someone
        # who clicks 4, thinks again and clicks 5 would otherwise be locked
        # out by their own first answer. Re-saving is safe because the
        # write is an UPDATE keyed on the query, and it only happens when
        # the values actually differ from what was stored, so a rerun does
        # not rewrite the same row.
        st.markdown('<div style="height: 12px;"></div>', unsafe_allow_html=True)
        query_id = st.session_state.get("last_query_id", "")
        already = st.session_state.rated_query_ids
        n = st.session_state.session_query_count

        shown_paths = [p for p in images if p and os.path.exists(p)]
        frames_shown = bool(shown_paths)
        # Two or more, so there is something a frame could duplicate.
        several_frames = len(shown_paths) >= 2

        saved = bool(query_id and query_id in already)
        if saved:
            st.markdown(
                '<div class="rate-prompt done">Ratings saved. Thank you.'
                '</div>',
                unsafe_allow_html=True,
            )
        elif st.session_state.pop("rating_nag", False):
            st.markdown(
                '<div class="rate-prompt nag">Please rate this answer and '
                'press Submit before asking your next question.</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="rate-prompt">Before your next question, please '
                'rate this answer and press Submit.</div>',
                unsafe_allow_html=True,
            )

        # Set by the Submit handler on the run before this one, so the
        # window opens over the freshly saved state. Popped rather than
        # read, so dismissing the window does not bring it straight back.
        if (st.session_state.pop("show_thanks", None) == query_id and query_id
                and not st.session_state.get("cat_feedback_for")):
            _thanks_dialog()

        # All four questions on one row. The frame question sat on a row
        # of its own, which cost a screen of height between the answer
        # and the next question box and read as a separate task people
        # scrolled past. Its column is a little wider than the scales
        # because "Partly correct" is a wider option than "3".
        #
        # Three columns when the system abstained, because there is no
        # frame to judge and an empty fourth column would leave the
        # scales bunched to the left. Five when two or more frames were
        # shown: the duplicates question takes a column of its own beside
        # the frame question, rather than a second line under it that
        # broke the one row the ratings are read as.
        given = {}
        if several_frames:
            widths = [1, 1, 1, 1.35, 0.95]
        elif frames_shown:
            widths = [1, 1, 1, 1.3]
        else:
            widths = [1, 1, 1]
        rate_cols = st.columns(widths, gap="medium")
        for (key, question, anchors), col in zip(RATING_ITEMS, rate_cols):
            with col:
                given[key] = st.radio(
                    question,
                    options=list(range(1, RATING_SCALE_MAX + 1)),
                    index=None,
                    horizontal=True,
                    help=anchors,
                    key=f"rate_{key}_{n}",
                    disabled=saved,
                )
                st.caption(anchors)

        frames_right = None
        duplicates = None
        if frames_shown:
            with rate_cols[3]:
                frame_help = (FRAME_RATING_HELP_MANY if several_frames
                              else FRAME_RATING_HELP)
                frames_right = st.radio(
                    FRAME_RATING_QUESTION_MANY if several_frames
                    else FRAME_RATING_QUESTION,
                    options=FRAME_RATING_OPTIONS,
                    index=None,
                    horizontal=True,
                    help=frame_help,
                    key=f"rate_frames_{n}",
                    disabled=saved,
                )
                st.caption(frame_help)
        if several_frames:
            with rate_cols[4]:
                duplicates = st.radio(
                    DUPLICATE_RATING_QUESTION,
                    options=DUPLICATE_RATING_OPTIONS,
                    index=None,
                    horizontal=True,
                    help=DUPLICATE_RATING_HELP,
                    key=f"rate_dupes_{n}",
                    disabled=saved,
                )
                st.caption(DUPLICATE_RATING_HELP)

        complete = (
            all(given[k] is not None for k, _, _ in RATING_ITEMS)
            and (frames_right is not None if frames_shown else True)
            and (duplicates is not None if several_frames else True)
        )
        current = (given["correctness"], given["trust"],
                   given["helpfulness"], frames_right, duplicates)
        changed = current != st.session_state.get("rated_values", {}).get(query_id)

        # Written when Submit is pressed, not the moment the last scale is
        # clicked. The supervisor asked for the press: a participant should
        # know the point at which their answer is recorded and be able to
        # change their mind before it. The button stays disabled until all
        # four are answered, which says what is missing without an error.
        # Once saved the scales lock and the button is replaced by the two
        # next steps. There is no Save changes: the press is the point at
        # which the rating is recorded, and a scale that could still be
        # clicked afterwards, with nothing to save it, would only mislead.
        # Centred under the four scales, and only as wide as its label
        # needs. In the first column of a three column row it sat hard
        # against the left edge at nearly twice the width of any other
        # button in the study, which read as the page's main action
        # rather than as the last step of rating an answer.
        #
        # Before saving there is one thing to do, so it is alone in the
        # middle. After saving there are two, centred as a group, with the
        # next question taking the accent because that is what follows.
        #
        # Once the category has two videos with three questions each and
        # more categories are planned, Switch to next category joins
        # them and takes the accent.
        st.markdown('<div style="height: 6px;"></div>', unsafe_allow_html=True)
        pressed = False
        switch = saved and _can_switch()
        if switch:
            _, b2, b4, b3, _ = st.columns([0.45, 1.35, 1.45, 1.0, 0.45])
        elif saved:
            _, b2, b3, _ = st.columns([1, 1.35, 1.0, 1])
        else:
            _, b1, _ = st.columns([2, 1, 2])
            with b1:
                pressed = st.button(
                    "Submit ratings", type="primary",
                    width="stretch", key=f"submit_rating_{n}",
                    disabled=not (complete and changed),
                )
        if saved:
            with b2:
                if st.button("Ask the next question ↑",
                             type="secondary" if switch else "primary",
                             width="stretch", key=f"next_q_{n}"):
                    # A moment still playing in a frame card kept talking
                    # over the next question. Back to the picture.
                    st.session_state.inline_play = None
                    _clear_question_box()
                    _request_scroll("ask")
                    st.rerun()
            if switch:
                with b4:
                    if st.button("Switch to next category →",
                                 type="primary", width="stretch",
                                 key=f"switch_{n}"):
                        _switch_category()
                        st.rerun()
            with b3:
                if st.button("Finish session", width="stretch",
                             key=f"finish_{n}",
                             help="Opens the closing questionnaire."):
                    _ask_to_finish()
                    st.rerun()

        if pressed and complete and query_id:
            ok = study_logger.log_ratings(
                session_id=st.session_state.study_session_id,
                query_id=query_id,
                participant=(st.session_state.get("study_participant", "").strip()
                             or "anonymous"),
                correctness=given["correctness"],
                trust=given["trust"],
                helpfulness=given["helpfulness"],
                scale_max=RATING_SCALE_MAX,
                frames_right=frames_right,
                duplicates=duplicates,
            )
            if ok:
                st.session_state.setdefault("rated_values", {})[query_id] = current
                already.add(query_id)
                st.session_state.show_thanks = query_id
                st.rerun()
            else:
                # Not marked as rated, so the button stays live and a
                # second press tries again rather than losing the ratings.
                st.error("Those ratings could not be saved. Tell the "
                         "facilitator before continuing.")
        elif pressed and not query_id:
            st.error("This answer has no id, so the ratings cannot be "
                     "attached. Tell the facilitator.")

    # Source of answer — the frame numbers / video positions backing the
    # answer live here instead of cluttering the answer prose.
    valid_paths = [p for p in images if p and os.path.exists(p)]
    if valid_paths:
        video_playable = bool(
            st.session_state.get("demo_video_file")
            and os.path.exists(st.session_state.get("demo_video_file", ""))
        )
        with st.expander(":material/fact_check: Source of answer"):
            st.caption(
                "Frames and video positions this answer is based on. "
                "Each on-screen interval can be played directly."
            )
            for pi, path in enumerate(valid_paths):
                meta = next(
                    (m for m in fm if m.get("file_path") == path), None,
                )
                if meta is None:
                    continue
                st.markdown(
                    f"**Frame {meta.get('frame_number', '?')}** · "
                    f"appears at {meta.get('timestamp_str', '?')}"
                )
                spans = meta.get("spans") or []
                if not spans:
                    st.caption("On screen: single frame (no span recorded)")
                for si, (s, e) in enumerate(spans):
                    label = _fmt_ts(s) if s == e else f"{_fmt_ts(s)} – {_fmt_ts(e)}"
                    txt_col, btn_col = st.columns([3, 1])
                    with txt_col:
                        st.caption(f"On screen: {label}")
                    if video_playable:
                        with btn_col:
                            if st.button(
                                ":material/play_arrow: Play",
                                key=f"srcplay_{st.session_state.session_query_count}_{pi}_{si}",
                                width="stretch",
                            ):
                                _seek_player_to(
                                    s, _fmt_ts(s),
                                    frame_number=meta.get("frame_number"),
                                    source="source_panel",
                                )

    # Retrieval details, facilitator only.
    #
    # This is the raw matched text the ranking used, which is a debugging
    # view: it answers "why did it pick that frame" for me and nothing a
    # participant is being asked about. Left on their screen it is one
    # more thing to open, and opening it shows the machinery the study is
    # trying to have them judge from the outside. It stays for `dev`,
    # where it is still the quickest way to see a bad retrieval.
    if _is_facilitator():
        with st.expander(":material/manage_search: Retrieval details (advanced)"):
            st.caption("Matched moment-document text used for ranking:")
            for i, txt in enumerate(
                st.session_state.get("last_matched_texts", [])[:5]
            ):
                clipped = txt[:400] + ("…" if len(txt) > 400 else "")
                st.text(clipped)
                if i < 4:
                    st.markdown("---")


# ═══════════════════════════════════════════════════════════════
# Watch & Ask — full tab
# ═══════════════════════════════════════════════════════════════
def _render_watch_and_ask():
    """Two views, one at a time.

    The library lists videos to choose from. Loading one replaces it with a
    session view holding only that video, so the page can never show a grid
    of one category above a loaded video from another, which is what made
    the previous single page confusing.
    """
    catalog = scan_demo_videos()
    if not catalog:
        st.warning(
            "No demo videos found. Run `python prepare_demo.py` to index "
            "videos before using this tab."
        )
        return

    # Sorted by the same running order as the filter row. Building this
    # from the catalogue's own order left the filter reading lecture
    # first while the grid underneath still opened with cooking, so the
    # row and the cards disagreed about where to start.
    all_videos = []
    for cat in sorted(catalog.keys(), key=category_rank):
        for v in catalog[cat]:
            v["category"] = cat
            all_videos.append(v)

    cat_options = ["All"] + sorted(catalog.keys(), key=category_rank)
    if st.session_state.selected_category not in cat_options:
        st.session_state.selected_category = "All"

    in_session = (
        st.session_state.get("view") == "session"
        and st.session_state.demo_loaded
    )
    if in_session:
        _render_session_view(catalog, cat_options)
    else:
        _render_library_view(catalog, all_videos, cat_options)


def _category_css(cat_options: list) -> str:
    """Per-category colour for the filter pills and the jump bar.

    Emitted at render time rather than in the startup stylesheet, because
    the colours have to bind to positions and keys that only exist once the
    catalogue has been scanned. Filter pills are addressed by position,
    since a radio option carries no key of its own and CSS cannot match on
    text. Jump buttons are addressed by their widget key, which is stable.
    """
    rules = []
    for i, option in enumerate(cat_options):
        pos = i + 1
        if option == "All":
            continue
        c = category_style(option)
        rules.append(
            f'.st-key-cat_filter div[role="radiogroup"] > label:nth-child({pos}) '
            f'{{background:{c["bg"]} !important;'
            f'border-color:{c["line"]} !important;color:{c["fg"]} !important;}}'
        )
        # The chosen category in its own colour, filled. Without this the
        # rule above outranked the general "checked" style, and the pill
        # for the category on screen looked the same as all the others.
        rules.append(
            f'.st-key-cat_filter div[role="radiogroup"] > '
            f'label:nth-child({pos}):has(input:checked) '
            f'{{background:{c["fg"]} !important;'
            f'border-color:{c["fg"]} !important;color:#FFFFFF !important;'
            f'font-weight:600 !important;}}'
            f'.st-key-cat_filter div[role="radiogroup"] > '
            f'label:nth-child({pos}):has(input:checked) * '
            f'{{color:#FFFFFF !important;}}'
        )
        slug = category_slug(option)
        rules.append(
            f'.st-key-jumpcat_{slug} button {{background:{c["bg"]} !important;'
            f'border-color:{c["line"]} !important;color:{c["fg"]} !important;'
            f'font-weight:600 !important;}}'
            f'.st-key-jumpcat_{slug} button:hover {{'
            f'border-color:{c["fg"]} !important;'
            f'box-shadow:var(--e-2) !important;}}'
        )
    return "<style>" + "".join(rules) + "</style>"


# Categories each participant works through, from the counterbalancing
# table in the study script (Part C3). The app is not told which three,
# so progress counts categories in the order they are used.
STUDY_CATEGORIES_PER_PARTICIPANT = 3
# In each of them, at least two videos and three questions about each
# (the study plan, section 2.3). Switching category is offered once a
# category has two videos with three questions each, and held while it
# has only one video.
MIN_VIDEOS_PER_CATEGORY = 2
QUESTIONS_PER_VIDEO = 3


def _progress_html() -> str:
    """How far through the session the participant is, for the step heading.

    A bar of one segment per planned category, green once its feedback is
    given and blue for the one in use, and one line of text. It sits on
    the main page beside the step heading, where it is seen; a version in
    the sidebar was not noticed.
    """
    planned = STUDY_CATEGORIES_PER_PARTICIPANT
    used = list(st.session_state.get("cat_answers", {}))
    current = (st.session_state.get("demo_category") or ""
               if st.session_state.get("demo_loaded") else "")
    if current == "Uploaded":
        current = ""
    if current and current not in used:
        used.append(current)
    done = [c for c in st.session_state.get("cat_feedback_done", [])
            if c in used]
    rated = len(st.session_state.get("rated_query_ids", set()))

    segs = []
    for i in range(max(planned, len(used))):
        cat = used[i] if i < len(used) else ""
        state = ("done" if cat in done else
                 "now" if cat and cat == current else
                 "used" if cat else "")
        segs.append(f'<span class="seg {state}" title="{html.escape(cat)}">'
                    f'</span>')

    rated_txt = f"{rated} {'answer' if rated == 1 else 'answers'} rated"
    explored = _categories_explored()
    if len(explored) >= planned:
        text = (f"<b>{len(explored)} categories explored</b> · finish, or "
                f"explore more")
    elif not used:
        text = f"<b>Category 1 of {planned}</b> · open a video to start"
    elif current in done or not current:
        text = (f"<b>Category {len(used) + 1} of {planned}</b> · choose "
                f"the next kind of video")
    else:
        text = f"<b>Category {len(used)} of {planned}</b> · {rated_txt}"
    return (f'<div class="progress-line"><div class="progress-bar">'
            f'{"".join(segs)}</div><div class="progress-text">{text}</div>'
            f'</div>')


def _render_finish_bar():
    """The way out, in plain sight, once every planned category is done.

    It appears once three categories have answers, while the participant
    is still in the third, and stays for any further categories they
    explore. Pressing it asks for any category still owed feedback first.
    """
    explored = _categories_explored()
    if len(explored) < STUDY_CATEGORIES_PER_PARTICIPANT:
        return
    with st.container(horizontal=True, key="finish_bar",
                      vertical_alignment="center"):
        st.markdown(
            f'<div class="finish-text">{_icon("task_alt")} <b>You have '
            f'explored {len(explored)} categories.</b> You can explore more '
            f'if you like, or finish the session and answer a few last '
            f'questions.</div>', unsafe_allow_html=True)
        if st.button("Finish session :material/arrow_forward:",
                     key="finish_bar_btn", type="primary", width="content"):
            _ask_to_finish()
            st.rerun()


def _render_library_view(catalog: dict, all_videos: list, cat_options: list):
    """Choose a video. Nothing else is on screen at this point.

    "All" shows one row per category, the first LIBRARY_COLS videos of
    each with a button to see the rest, rather than all 105 cards. The
    full grid was about sixteen screens tall, and someone looking for a
    kind of video had to scroll past every other kind to reach it. A
    category shows its own videos in full, and a title search narrows
    whichever of the two is showing.
    """
    st.markdown(
        f"""
        <div class="section-head">
          <div class="section-lead">
            <span class="section-step">Step 1</span>
            <div>
              <h2>Choose a video</h2>
              <p class="section-guide">Pick a kind of video, then open one to watch it and ask about it.</p>
            </div>
          </div>
          {_progress_html()}
        </div>
        """,
        unsafe_allow_html=True,
    )

    # The loaded video, if any, is offered at the top. It used to be a
    # button under the last card, sixteen screens down.
    if st.session_state.demo_loaded and st.session_state.demo_video_name:
        with st.container(horizontal=True, key="resume_bar",
                          vertical_alignment="center"):
            st.markdown(
                f'<div class="resume-text">{_icon("play_circle")} You were '
                f'watching <b>{html.escape(st.session_state.demo_video_name)}'
                f'</b></div>', unsafe_allow_html=True)
            if st.button(":material/undo: Back to it", key="back_to_session",
                         width="content"):
                st.session_state.view = "session"
                st.rerun()

    _render_finish_bar()

    # A filter set from code (a category button, the end of a feedback
    # window, a "See all" button) is applied here, before the radio is
    # drawn. Once it is drawn its own state wins over index, so without
    # this the row would keep showing the old category.
    requested = st.session_state.pop("filter_request", None)
    if requested in cat_options:
        st.session_state.cat_filter = requested
        st.session_state.video_search = ""
    # The radio takes its value from this state alone, never from an
    # index as well, which Streamlit warns about when both are given.
    if st.session_state.get("cat_filter") not in cat_options:
        st.session_state.cat_filter = st.session_state.selected_category

    st.markdown(_category_css(cat_options), unsafe_allow_html=True)
    with st.container(horizontal=True, key="library_tools",
                      vertical_alignment="center"):
        # Centred by CSS keyed on "cat_filter", see .st-key-cat_filter.
        selected_cat = st.radio(
            "Category",
            options=cat_options,
            horizontal=True,
            key="cat_filter",
            label_visibility="collapsed",
            width="stretch",
        )
        # A search belongs to the category it was typed in. Carried over,
        # it greeted the next category with "0 videos match".
        if selected_cat != st.session_state.selected_category:
            st.session_state.video_search = ""
        search = st.text_input(
            "Search videos", key="video_search",
            placeholder="Search titles",
            label_visibility="collapsed", width=220,
            icon=":material/search:",
        )
    # Picking a different category in the filter is moving on too, so the
    # category being left is asked about first. "All" is not a category
    # and asks nothing; opening a video from it is caught on loading.
    if (selected_cat != "All"
            and selected_cat != st.session_state.selected_category
            and not st.session_state.get("cat_feedback_for")
            and (_owed_before(selected_cat) or _leaving_short(selected_cat))):
        _go_to_category(selected_cat)
        st.rerun()
    st.session_state.selected_category = selected_cat

    scope = (all_videos if selected_cat == "All"
             else catalog.get(selected_cat, []))
    words = (search or "").lower().split()

    if words:
        hits = [v for v in scope
                if all(w in v["name"].lower() for w in words)]
        where = "" if selected_cat == "All" else f" in {selected_cat}"
        st.markdown(
            f'<div class="library-note">{len(hits)} '
            f'{"video" if len(hits) == 1 else "videos"} match '
            f'<b>{html.escape(search.strip())}</b>{html.escape(where)}</div>',
            unsafe_allow_html=True)
        if hits:
            _render_video_grid(hits, show_category=selected_cat == "All")
        else:
            st.info("No title matches. Try fewer or different words.",
                    icon=":material/search_off:")
    elif selected_cat == "All":
        for cat in cat_options[1:]:
            videos = catalog.get(cat, [])
            if not videos:
                continue
            style = category_style(cat)
            with st.container(horizontal=True, key=f"shelf_{category_slug(cat)}",
                              vertical_alignment="center"):
                st.markdown(
                    f'<div class="shelf-title">{_icon(style["icon"])} '
                    f'{html.escape(cat)} <span class="shelf-count">'
                    f'{len(videos)} videos</span></div>',
                    unsafe_allow_html=True)
                if len(videos) > LIBRARY_COLS:
                    st.button(
                        f"See all {len(videos)} :material/arrow_forward:",
                        key=f"seeall_{category_slug(cat)}", width="content",
                        on_click=_go_to_category, args=(cat,))
            _render_video_grid(videos[:LIBRARY_COLS])
    else:
        _render_video_grid(scope)

    if not st.session_state.demo_loaded:
        st.info("Open a video to start asking questions.",
                icon=":material/touch_app:")

    if (_is_facilitator() and st.session_state.get("thumb_pick_for")
            and not st.session_state.get("cat_feedback_for")):
        _thumbnail_dialog()

    _emit_page_actions()


def _render_session_view(catalog: dict, cat_options: list):
    """One video, its questions, and its answers. No grid."""
    title = st.session_state.demo_video_name or ""
    cat = st.session_state.demo_category
    cat_style = category_style(cat)
    cat_label = f"{_icon(cat_style['icon'])} {html.escape(cat)}"

    # Top bar. The category buttons return to the library already filtered,
    # so a different kind of video is always one click away. Each button
    # carries the category's full name, the one the participant meets in
    # the library filter and in the feedback window, so the same category
    # is never called two different things.
    #
    # One wrapping row of buttons sized to their names, rather than a
    # column each. In columns a long name broke over three lines on a
    # laptop screen; here a name stays on one line and, if the screen is
    # too narrow for all eight, the last ones move to a second row.
    st.markdown(_category_css(cat_options), unsafe_allow_html=True)
    with st.container(horizontal=True, gap="small", key="catbar"):
        if st.button(":material/arrow_back: All videos", key="back_to_library",
                     width="content"):
            st.session_state.view = "library"
            st.session_state.selected_category = "All"
            st.session_state.filter_request = "All"
            st.rerun()
        # Names without icons: with an icon each, the eight buttons came to
        # 1117 pixels on a 1440 pixel laptop and the last one scrolled out
        # of sight. The category colours still tell them apart.
        for option in cat_options[1:]:
            if st.button(option,
                         key=f"jumpcat_{category_slug(option)}",
                         width="content"):
                _go_to_category(option)
                st.rerun()

    # The video's name used to sit in the top right of this header, far
    # from the video and truncated to fit the corner. It now sits under the
    # player, where it labels the thing it names and can be read in full.
    st.markdown(
        f"""
        <div class="section-head slim">
          <div class="section-lead">
            <span class="section-step">Step 2</span>
            <div>
              <h2>Watch and ask</h2>
              <p class="section-guide">Watch the video, then ask a question about it in your own words.</p>
            </div>
          </div>
          {_progress_html()}
        </div>
        """,
        unsafe_allow_html=True,
    )
    _render_finish_bar()

    with st.container(border=True):
        # 45/55 split — video player vs ask interface
        video_col, ask_col = st.columns([45, 55])
        with video_col:
            _render_video_player_column()
        with ask_col:
            _render_ask_column()

    # ── ③  Answer ────────────────────────────────────────────
    _render_answer_section()

    # Other videos of the same kind, so a related one can be opened without
    # going back to the library first.
    siblings = [
        v for v in catalog.get(cat, []) if v["name"] != title
    ]
    if siblings:
        st.markdown(
            # One span, so the label's flex layout keeps "More in", the
            # icon and the name together instead of spreading them across
            # the width.
            f'<div class="step-label"><span>More in {cat_label}</span></div>',
            unsafe_allow_html=True,
        )
        cols = st.columns(min(len(siblings), 3))
        for col, video in zip(cols, siblings[:3]):
            with col:
                name = video["name"]
                short = name if len(name) <= 44 else name[:41] + "…"
                if st.button(short, key=f"sib_{name}", width="stretch"):
                    _load_demo_video(video)
                    st.rerun()

    # Scroll and playback requested during this run are emitted last,
    # once every section above exists in the page.
    _emit_page_actions()


# ═══════════════════════════════════════════════════════════════
# Core query execution
# ═══════════════════════════════════════════════════════════════
def _stages_html(active: int, times: list, second: str) -> str:
    """The two steps of answering, ticked off with their time as they end.

    A spinner says only "wait". Naming the step in progress, and ticking
    the one before it, says what the eight or so seconds are being spent
    on and that the system has not stalled.
    """
    names = ("Finding the moments that match your question", second)
    rows = []
    for i, name in enumerate(names):
        if i < active:
            took = (f'<span class="stage-time">{times[i]:.1f}s</span>'
                    if i < len(times) else "")
            rows.append(f'<div class="stage done">{_icon("check_circle")}'
                        f'<span>{name}</span>{took}</div>')
        elif i == active:
            rows.append(f'<div class="stage now"><span class="stage-spin">'
                        f'</span><span>{name}…</span></div>')
        else:
            rows.append(f'<div class="stage todo"><span class="stage-dot">'
                        f'</span><span>{name}</span></div>')
    return '<div class="stages">' + "".join(rows) + "</div>"


def _run_query(query: str):
    retriever = st.session_state.retriever
    if not retriever:
        st.error("No index loaded. Pick a video first.")
        return

    # Refresh retriever in case top-k changed in Settings
    if st.session_state.index:
        retriever = st.session_state.index.as_retriever(
            similarity_top_k=st.session_state.text_top_k,
            image_similarity_top_k=st.session_state.image_top_k,
        )
        st.session_state.retriever = retriever

    custom_prompt = st.session_state.get("custom_prompt_text", DEFAULT_PROMPT)

    frame_metadata = st.session_state.demo_frame_metadata
    video_metadata = st.session_state.demo_video_metadata

    start = time.time()
    # Two slots, so the progress panel sits above the skeleton and the
    # scroll that follows the panel brings both into view.
    status_slot = st.empty()
    skeleton = st.empty()
    skeleton.markdown(
        '<div class="skel">'
        '<div class="skel-bubble"><div class="skel-avatar"></div>'
        '<div class="skel-lines"><i></i><i></i><i style="width:62%"></i></div></div>'
        '<div class="skel-frames"><div></div><div></div><div></div></div>'
        '</div>',
        unsafe_allow_html=True,
    )
    # The panel's title names the step in progress, and its body lists
    # both steps. The first title must keep starting "Searching the video",
    # because the script that scrolls the panel into view looks for it.
    with status_slot.status("Searching the video…", expanded=True) as status:
        steps = st.empty()
        try:
            steps.markdown(_stages_html(0, [], "Writing the answer"),
                           unsafe_allow_html=True)
            # When OpenAI is the active provider, run reranking through it too
            # (fast + strong judge). Otherwise rerank stays on free GWDG.
            rerank_client = None
            rerank_chat_model = None
            rerank_vision_model = None
            if st.session_state.get("llm_provider") == "openai":
                rerank_client = st.session_state.generator.openai_client
                rerank_chat_model = st.session_state.get("openai_rerank_text_model", "gpt-5.4")
                rerank_vision_model = st.session_state.get("openai_rerank_vision_model", "gpt-5.4")

            imgs, txts = retrieve_context(
                retriever, query, frame_metadata,
                score_threshold=st.session_state.score_threshold,
                max_display_frames=st.session_state.max_display_frames,
                min_separation_sec=st.session_state.get(
                    "min_frame_separation_sec", MIN_DISPLAY_SEPARATION_SEC),
                enable_reranking=st.session_state.enable_reranking,
                gwdg_client=st.session_state.gwdg_client,
                gwdg_chat_model=st.session_state.gwdg_chat_model,
                gwdg_vision_model=st.session_state.gwdg_vision_model,
                enable_vision_rerank=st.session_state.get("enable_vision_rerank", True),
                rerank_client=rerank_client,
                rerank_chat_model=rerank_chat_model,
                rerank_vision_model=rerank_vision_model,
                enable_abstention=st.session_state.get("enable_abstention", True),
            )
            found = time.time() - start
            second = (f"Writing the answer from {len(imgs)} "
                      f"{'frame' if len(imgs) == 1 else 'frames'}"
                      if imgs else "Writing the reply")
            status.update(label="Writing the answer…")
            steps.markdown(_stages_html(1, [found], second),
                           unsafe_allow_html=True)
            response = st.session_state.generator.generate(
                query, custom_prompt, txts, imgs, video_metadata,
            )
            elapsed = time.time() - start
            steps.markdown(_stages_html(2, [found, elapsed - found], second),
                           unsafe_allow_html=True)
            status.update(
                label=f"Done in {elapsed:.1f}s",
                state="complete",
                expanded=False,
            )
            skeleton.empty()
        except Exception as e:
            # A failed question is still a question the participant asked and
            # waited for. It used to return here and leave no row at all, so
            # the gap was invisible when the data was read afterwards and only
            # the facilitator's handwritten note could say one had gone
            # missing. The most likely cause is the paid embedding or
            # generation API, which is exactly the failure worth counting.
            elapsed = time.time() - start
            status.update(label="Failed", state="error")
            skeleton.empty()
            st.error(
                "Something went wrong answering that question. Tell the "
                "facilitator, then try again."
            )
            st.caption(f"`{type(e).__name__}: {e}`")
            st.session_state.session_query_count += 1
            study_logger.log_answer(
                session_id=st.session_state.study_session_id,
                query_id=study_logger.make_query_id(
                    st.session_state.study_session_id,
                    st.session_state.session_query_count),
                participant=st.session_state.get(
                    "study_participant", "").strip() or "anonymous",
                condition=st.session_state.get("study_condition", "full"),
                question=query,
                answer="",
                video_name=st.session_state.get("demo_video_name") or "",
                category=st.session_state.get("demo_category") or "",
                n_frames=0,
                # Not an abstention. The system did not decline, it broke,
                # and counting the two together would overstate how often it
                # correctly refuses.
                abstained=False,
                latency_s=elapsed,
                frames=[],
                provider="openai" if st.session_state.get(
                    "llm_provider") == "openai" else "gwdg",
                model=st.session_state.get("openai_vision_model", "gpt-5.4"),
                settings={},
                error=f"{type(e).__name__}: {e}",
            )
            return

    st.session_state.session_query_count += 1
    _note_category_answer()
    st.session_state.last_query = query
    st.session_state.last_response = response
    st.session_state.last_response_time = elapsed
    st.session_state.last_frames = imgs
    st.session_state.last_matched_texts = txts
    # A new answer means the previous "play this moment" caption is stale.
    st.session_state.play_label = ""

    # Carry the user down to the answer rather than making them scroll.
    _request_scroll("answer")

    # ── Log the answer for the user study ────────────────────────
    # Written for every query, whether or not the participant rates it, so
    # the log also captures answers people chose not to rate.
    session_id = st.session_state.study_session_id
    query_id = study_logger.make_query_id(
        session_id, st.session_state.session_query_count,
    )
    st.session_state.last_query_id = query_id

    shown = [p for p in imgs if p and os.path.exists(p)][
        : st.session_state.max_display_frames
    ]
    # One entry per frame actually shown, in the order shown. The on-screen
    # span and the OCR text travel with it, because the evidence a frame
    # carried is the thing the thesis argues about, and it cannot be
    # reconstructed later if the index is rebuilt.
    frames_detail = []
    for rank, path in enumerate(shown, start=1):
        meta = next((m for m in frame_metadata if m.get("file_path") == path), None)
        if meta is None:
            continue
        spans = meta.get("spans") or []
        frames_detail.append({
            "rank": rank,
            "frame_number": meta.get("frame_number"),
            "timestamp_sec": round(float(meta.get("timestamp_sec", 0.0)), 2),
            "span_start": round(float(spans[0][0]), 2) if spans else None,
            "span_end": round(float(spans[-1][1]), 2) if spans else None,
            "ocr_text": (meta.get("ocr_text") or "").strip()[:500] or None,
        })

    is_openai = st.session_state.get("llm_provider") == "openai"
    study_logger.log_answer(
        session_id=session_id,
        query_id=query_id,
        participant=st.session_state.get("study_participant", "").strip() or "anonymous",
        condition=st.session_state.get("study_condition", "full"),
        question=query,
        answer=response or "",
        video_name=st.session_state.get("demo_video_name") or "",
        category=st.session_state.get("demo_category") or "",
        n_frames=len(shown),
        # No frames plus abstention enabled means the system deliberately
        # declined, which is different from finding nothing.
        abstained=(len(shown) == 0
                   and st.session_state.get("enable_abstention", True)),
        latency_s=elapsed,
        frames=frames_detail,
        provider="openai" if is_openai else "gwdg",
        model=(st.session_state.get("openai_vision_model", "gpt-5.4") if is_openai
               else st.session_state.gwdg_vision_model),
        settings={
            "text_top_k": st.session_state.text_top_k,
            "image_top_k": st.session_state.image_top_k,
            "score_threshold": st.session_state.score_threshold,
            "max_display_frames": st.session_state.max_display_frames,
            "min_frame_separation_sec": st.session_state.get(
                "min_frame_separation_sec", MIN_DISPLAY_SEPARATION_SEC),
            "text_rerank": st.session_state.enable_reranking,
            "vision_rerank": st.session_state.get("enable_vision_rerank", True),
            "abstention": st.session_state.get("enable_abstention", True),
        },
    )


# ═══════════════════════════════════════════════════════════════
# Load demo video helper
# ═══════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner=False, max_entries=2)
def _video_bytes(path: str, mtime: float) -> bytes:
    """The video file, read from disk once rather than on every rerun.

    Given a path, st.video reads the whole file into memory every time the
    script runs, and only then fingerprints it to see whether it already
    holds a copy. Streamlit reruns on nearly every click, so a 636 MB video
    was read and copied again for each rating and each question. Handed
    the same bytes object from this cache, st.video only fingerprints it,
    which reads a few kilobytes.

    mtime is part of the key so a video re-processed while the server runs
    is read again rather than served stale. Two entries: the video on
    screen and the one before it, so switching back is free without
    holding the whole corpus in memory.
    """
    with open(path, "rb") as fh:
        return fh.read()


def _video_source(path: str):
    """What to hand st.video: cached bytes when the file is there."""
    try:
        return _video_bytes(path, os.path.getmtime(path))
    except OSError:
        return path


def _load_demo_video(video_info: dict):
    # Leaving a category for a different one asks about the category being
    # left, once, before the new video opens. Another video in the same
    # category goes straight through. Usually the question has already
    # been put when the category button was clicked; this catches a video
    # opened from the "All" list instead. A category with only one video
    # is held first, as on a category button.
    short = _leaving_short(video_info.get("category", ""))
    if short:
        st.session_state.more_videos_for = short
        return
    owed = _owed_before(video_info.get("category", ""))
    if owed:
        _open_category_feedback(owed, {"video": video_info})
        return

    with st.spinner(f"Loading {video_info['name'][:50]}…"):
        frame_metadata, video_metadata, transcription = load_demo_data(
            video_info["path"]
        )

        idx, ret = None, None
        if video_info.get("has_index"):
            idx, ret = load_persisted_index(
                persist_dir=video_info["path"],
                text_top_k=st.session_state.text_top_k,
                image_top_k=st.session_state.image_top_k,
            )

        if not idx:
            idx, ret = create_multimodal_index(
                frame_metadata, transcription,
                vector_store_type=st.session_state.vector_store_type,
                text_top_k=st.session_state.text_top_k,
                image_top_k=st.session_state.image_top_k,
                persist_dir=video_info["path"],
                transcription_segments=video_metadata.get(
                    "transcription_segments", []
                ),
            )

        if idx and ret:
            st.session_state.index = idx
            st.session_state.retriever = ret
            st.session_state.demo_loaded = True
            st.session_state.demo_video_name = video_info["name"]
            st.session_state.demo_category = video_info.get("category", "")
            st.session_state.demo_frame_metadata = frame_metadata
            st.session_state.demo_video_metadata = video_metadata
            st.session_state.demo_sample_questions = video_info.get(
                "sample_questions", []
            )
            st.session_state.demo_video_file = video_info.get("video_file", "")

            st.session_state.processor.frame_metadata = frame_metadata
            st.session_state.processor.video_metadata = video_metadata
            st.session_state.processor.extracted_frames_count = len(frame_metadata)

            st.session_state.last_response = None
            st.session_state.last_frames = []
            # A new video starts with an empty question box. The box may
            # already exist this run, because a video can be switched from
            # inside the session view where it is rendered above the
            # switcher, so the box is replaced rather than assigned to.
            _clear_question_box()
            # Different video → any previous moment caption no longer applies.
            st.session_state.play_label = ""
            st.session_state.view = "session"
            # Streamlit keeps the main container's scroll position across a
            # rerun, so opening a video landed wherever the library had been
            # scrolled to. Picking a card from the second row put the
            # participant below their own video, looking at the footer.
            #
            # The same request the play buttons use, so the player ends up
            # just under the masthead. It waits for the video element rather
            # than firing immediately, which matters here because the index
            # takes seconds to load before anything is drawn.
            _request_scroll("player")
        else:
            st.error("Failed to load index for this video.")


# ═══════════════════════════════════════════════════════════════
# Upload new video tab
# ═══════════════════════════════════════════════════════════════
def _render_upload_tab():
    st.markdown(
        '<div class="step-label">①  Upload a video file</div>',
        unsafe_allow_html=True,
    )
    uploaded = st.file_uploader(
        "Drop or browse a video file",
        type=["mp4", "avi", "mov", "mkv", "webm"],
        key="upload_file",
        label_visibility="collapsed",
    )

    if not uploaded:
        st.info(
            "Supported formats: MP4, AVI, MOV, MKV, WebM. "
            "Maximum upload size is configured in `.streamlit/config.toml` "
            "(currently 1 GB)."
        )
        return

    st.markdown(
        f'<span class="lab-chip">{_icon("folder")} {uploaded.name} · '
        f'{uploaded.size / (1024 * 1024):.1f} MB</span>',
        unsafe_allow_html=True,
    )

    with st.expander("Extraction settings (advanced)"):
        extract_method = st.selectbox(
            "Method",
            options=["hybrid", "histogram", "difference", "interval"],
            index=0,
            key="upload_method",
        )
        c1, c2 = st.columns(2)
        with c1:
            hist_thresh = st.slider(
                "Histogram threshold", 0.3, 0.95, 0.65, 0.05, key="upload_hist",
            )
            min_int = st.slider(
                "Min interval (s)", 0.1, 2.0, 0.3, 0.1, key="upload_min",
            )
            ocr_check_int = st.slider(
                "OCR check interval (s)", 0.3, 3.0, 1.0, 0.1, key="upload_ocr_check",
            )
        with c2:
            diff_thresh = st.slider(
                "Difference threshold", 5.0, 40.0, 12.0, 1.0, key="upload_diff",
            )
            max_int = st.slider(
                "Max interval (s)", 0.5, 30.0, 1.5, 0.5, key="upload_max",
            )
            ocr_change_thresh = st.slider(
                "OCR change threshold", 0.3, 0.9, 0.6, 0.05, key="upload_ocr_change",
            )
        dedup_thresh = st.slider(
            "Duplicate merge threshold (hash bits)", -1, 12, 4, 1,
            key="upload_dedup",
            help=(
                "A frame is merged with an already-saved frame when their "
                "64-bit perceptual hashes differ by at most this many bits. "
                "When OCR is active, moderately different frames (e.g. a "
                "hand moving over a static scene) are ALSO merged if their "
                "colour distribution and on-screen text both stay the same. "
                "Higher = more aggressive deduplication, -1 = disabled."
            ),
        )

    use_custom = st.checkbox(
        "Use custom output folder", value=False, key="upload_custom"
    )
    if use_custom:
        default = tempfile.gettempdir() + "/Frames"
        folder = st.text_input("Folder path", value=default, key="upload_folder")
        if folder:
            st.session_state.processor.set_output_folder(folder)

    st.markdown(
        '<div class="step-label">②  Process and index</div>',
        unsafe_allow_html=True,
    )

    if st.button(
        "Process video",
        type="primary",
        width="stretch",
        key="upload_process",
    ):
        progress = st.progress(0)
        proc = st.session_state.processor

        with st.status("Processing video…", expanded=True) as status:
            status.write(":material/movie: Extracting frames and running OCR…")
            success = proc.process_uploaded_video(
                uploaded, progress,
                hist_threshold=hist_thresh,
                diff_threshold=diff_thresh,
                min_interval=min_int,
                max_interval=max_int,
                extract_method=extract_method,
                ocr_check_interval_sec=ocr_check_int,
                ocr_text_change_threshold=ocr_change_thresh,
                dedup_hash_threshold=dedup_thresh,
            )
            if not success:
                status.update(label="Failed", state="error")
                return

            status.write(":material/link: Building vector index…")
            progress.progress(0.85)
            transcription = proc.video_metadata.get("transcription", "")
            idx, ret = create_multimodal_index(
                proc.frame_metadata, transcription,
                vector_store_type=st.session_state.vector_store_type,
                text_top_k=st.session_state.text_top_k,
                image_top_k=st.session_state.image_top_k,
                transcription_segments=proc.video_metadata.get(
                    "transcription_segments", []
                ),
            )
            st.session_state.index = idx
            st.session_state.retriever = ret
            st.session_state.demo_loaded = True
            st.session_state.demo_video_name = uploaded.name
            st.session_state.demo_frame_metadata = proc.frame_metadata
            st.session_state.demo_video_metadata = proc.video_metadata
            st.session_state.demo_sample_questions = []
            st.session_state.demo_video_file = ""
            st.session_state.demo_category = "Uploaded"
            progress.progress(1.0)
            status.update(
                label="Ready to query",
                state="complete",
                expanded=False,
            )

        st.success("Video processed. Switch to **Watch & Ask** to query it.")

        ca, cb = st.columns(2)
        ca.metric("Total frames", proc.extracted_frames_count)
        cb.metric(
            "Frames with text",
            sum(1 for m in proc.frame_metadata if m.get("has_text")),
        )


# ═══════════════════════════════════════════════════════════════
# Settings tab
# ═══════════════════════════════════════════════════════════════
def _render_settings_tab():
    st.markdown(
        '<div class="step-label">All advanced controls</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        "These controls were previously in the sidebar. Defaults are tuned "
        "for the user-study experience. Change only if you know what you're "
        "doing."
    )

    # ── Provider ────────────────────────────────────────────
    st.markdown("### LLM provider")
    gwdg_key = os.getenv("GWDG_API_KEY") or os.getenv("SAIA_API_KEY")
    gemini_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    mistral_key = os.getenv("MISTRAL_API_KEY")

    providers = []
    if gwdg_key and GWDG_AVAILABLE:
        providers.append("gwdg")
    if st.session_state.get("openai_available"):
        providers.append("openai")
    if gemini_key and GEMINI_AVAILABLE:
        providers.append("gemini")
    if mistral_key and MISTRAL_AVAILABLE:
        providers.append("mistral")

    if providers:
        selected = st.selectbox(
            "Active provider (for answer generation)",
            options=providers,
            index=providers.index(st.session_state.llm_provider) if st.session_state.llm_provider in providers else 0,
            key="settings_provider",
            help="This selects which LLM writes the answer. Embeddings are "
                 "configured separately in .env (EMBEDDING_PROVIDER / "
                 "USE_LOCAL_EMBEDDINGS) and are unaffected by this choice. "
                 "Choose 'openai' for fast, reliable generation.",
        )
        st.session_state.llm_provider = selected
        st.session_state.generator.llm_provider = selected
        if selected == "openai":
            st.success(
                ":material/bolt: Generation and reranking via OpenAI (paid). "
                "Embeddings are unchanged — see the System table below."
            )
    elif st.session_state.get("openai_available"):
        # No free providers detected but OpenAI key present
        st.session_state.llm_provider = "openai"
        st.session_state.generator.llm_provider = "openai"

    # ── GWDG models ─────────────────────────────────────────
    if st.session_state.llm_provider == "gwdg":
        st.markdown("### GWDG models")
        c1, c2 = st.columns(2)
        with c1:
            vision_models = [
                "internvl3.5-30b-a3b",
                "qwen3.6-35b-a3b",
                "gemma-3-27b-it",
                "gemma-4-31b-it",
                "qwen3.5-397b-a17b",
                "qwen3.5-122b-a10b",
                "qwen3.5-35b-a3b",
                "qwen3.5-27b",
                "mistral-large-instruct-2512",
                "qwen3-omni-30b-a3b-instruct",
            ]
            current_v = st.session_state.gwdg_vision_model
            v_idx = vision_models.index(current_v) if current_v in vision_models else 0
            st.session_state.gwdg_vision_model = st.selectbox(
                "Vision model",
                options=vision_models,
                index=v_idx,
                key="settings_vision",
                help="InternVL is the safest for multi-image queries. Qwen3.6 is a reasoning model and can return empty answers.",
            )
            st.session_state.generator.gwdg_vision_model = st.session_state.gwdg_vision_model
        with c2:
            chat_models = [
                "llama-3.3-70b-instruct",
                "qwen3-30b-a3b-instruct-2507",
                "openai-gpt-oss-120b",
                "glm-4.7",
                "deepseek-r1-distill-llama-70b",
                "meta-llama-3.1-8b-instruct",
            ]
            current_c = st.session_state.gwdg_chat_model
            c_idx = chat_models.index(current_c) if current_c in chat_models else 0
            st.session_state.gwdg_chat_model = st.selectbox(
                "Chat / rerank model",
                options=chat_models,
                index=c_idx,
                key="settings_chat",
            )
            st.session_state.generator.gwdg_chat_model = st.session_state.gwdg_chat_model

    # ── OpenAI models ────────────────────────────────────────
    if st.session_state.llm_provider == "openai":
        st.markdown("### OpenAI models")
        st.caption(
            "Paid API. The vision model is used when frames are attached to the "
            "question; the chat model is used for text-only answers. gpt-5.4 is "
            "the model this study runs on. gpt-5.5, the gpt-5.6 line and "
            "gpt-6-astra are newer and measured slower here."
        )
        c1, c2 = st.columns(2)
        with c1:
            openai_vision_options = [
                "gpt-5.4", "gpt-5.4-mini", "gpt-5.5", "gpt-6-astra",
                "gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna",
            ]
            cv = st.session_state.openai_vision_model
            vidx = openai_vision_options.index(cv) if cv in openai_vision_options else 0
            st.session_state.openai_vision_model = st.selectbox(
                "Vision model (frames attached)",
                options=openai_vision_options,
                index=vidx,
                key="settings_openai_vision",
            )
            st.session_state.generator.openai_vision_model = st.session_state.openai_vision_model
        with c2:
            openai_chat_options = [
                "gpt-5.4-mini", "gpt-5.4", "gpt-5.4-nano", "gpt-5.5",
                "gpt-5.6-terra", "gpt-5.6-luna",
            ]
            cc = st.session_state.openai_chat_model
            cidx = openai_chat_options.index(cc) if cc in openai_chat_options else 0
            st.session_state.openai_chat_model = st.selectbox(
                "Chat model (text-only)",
                options=openai_chat_options,
                index=cidx,
                key="settings_openai_chat",
            )
            st.session_state.generator.openai_chat_model = st.session_state.openai_chat_model
        custom = st.text_input(
            "Custom model name (optional — overrides the vision model above)",
            value="",
            key="settings_openai_custom",
            help="If your OpenAI account uses a different model string, type it "
                 "here and it will be used for frame-based answers.",
        )
        if custom.strip():
            st.session_state.openai_vision_model = custom.strip()
            st.session_state.generator.openai_vision_model = custom.strip()
        st.caption(
            "If you get a 'model not found' error, the exact API name may "
            "differ for your account — set it in the custom field above."
        )
    st.markdown("### Retrieval")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.session_state.text_top_k = st.slider(
            "Text top-k", 3, 15, st.session_state.text_top_k, 1, key="settings_textk",
        )
    with c2:
        st.session_state.image_top_k = st.slider(
            "Image top-k", 1, 10, st.session_state.image_top_k, 1, key="settings_imgk",
        )
    with c3:
        st.session_state.max_display_frames = st.slider(
            "Frames to show", 1, 5, st.session_state.max_display_frames, 1, key="settings_show",
        )

    st.session_state.score_threshold = st.slider(
        "Minimum score", 0.0, 0.8, st.session_state.score_threshold, 0.05, key="settings_score",
        help="Frames below this similarity score are discarded before reranking.",
    )

    # Exposed rather than fixed in code because it is the ablation knob for
    # temporal redundancy. Setting it to 0 restores the old behaviour, which
    # is how the before and after for the evaluation chapter is produced.
    st.session_state.min_frame_separation_sec = st.slider(
        "Minimum gap between shown frames (seconds)",
        0.0, 60.0, st.session_state.get("min_frame_separation_sec",
                                        MIN_DISPLAY_SEPARATION_SEC), 1.0,
        key="settings_separation",
        help="Two frames closer together than this are not shown side by "
             "side, even when they look different. Set to 0 to disable, "
             "which reproduces the behaviour before this rule existed.",
    )

    # ── Reranking toggles ───────────────────────────────────
    st.markdown("### Reranking")
    c1, c2 = st.columns(2)
    with c1:
        st.session_state.enable_reranking = st.toggle(
            "Text LLM rerank (slower, better)",
            value=st.session_state.enable_reranking,
            key="settings_rerank",
        )
    with c2:
        st.session_state["enable_vision_rerank"] = st.toggle(
            "Vision LLM rerank (slower, best)",
            value=st.session_state.get("enable_vision_rerank", True),
            key="settings_visionrerank",
        )

    st.session_state.enable_abstention = st.toggle(
        "Hide frames for out-of-scope questions",
        value=st.session_state.get("enable_abstention", True),
        key="settings_abstention",
        help=(
            "Vector search always returns the nearest frames, even when the "
            "video never covers the topic. With this on, frames are hidden "
            "when EVERY rerank judge scores its best candidate 0-3 out of 10 "
            "(\"a different subject\"). Requires at least one rerank toggle "
            "above; the text answer is unaffected."
        ),
    )

    # Rerank model selection — only relevant when OpenAI is the provider.
    if st.session_state.llm_provider == "openai":
        st.caption(
            "Reranking runs on OpenAI (fast + strong). Defaults to gpt-5.4 for "
            "best quality. A cheaper model can be set below. "
            "small quality trade-off."
        )
        rr_options = ["gpt-5.4", "gpt-5.4-mini", "gpt-5.5",
                      "gpt-6-astra", "gpt-5.6-terra", "gpt-5.6-luna"]
        rc1, rc2 = st.columns(2)
        with rc1:
            cur = st.session_state.get("openai_rerank_text_model", "gpt-5.4")
            idx = rr_options.index(cur) if cur in rr_options else 0
            st.session_state.openai_rerank_text_model = st.selectbox(
                "Text rerank model",
                options=rr_options,
                index=idx,
                key="settings_rerank_text_model",
                help="Judges relevance from OCR + transcript text. Cheap call — "
                     "gpt-5.4 is affordable here.",
            )
        with rc2:
            cur = st.session_state.get("openai_rerank_vision_model", "gpt-5.4")
            idx = rr_options.index(cur) if cur in rr_options else 0
            st.session_state.openai_rerank_vision_model = st.selectbox(
                "Vision rerank model",
                options=rr_options,
                index=idx,
                key="settings_rerank_vision_model",
                help="Looks at the frame images to judge relevance. This is the "
                     "pricier call (sends images). gpt-5.4 = best, mini = cheaper.",
            )
    else:
        st.caption(
            "Reranking currently runs on GWDG (free). Switch the provider to "
            "'openai' above to run faster, stronger reranking."
        )

    # ── Vector store ────────────────────────────────────────
    st.markdown("### Vector store")
    available = detect_available_vector_stores()
    if available:
        idx_default = available.index(st.session_state.vector_store_type) if st.session_state.vector_store_type in available else 0
        st.session_state.vector_store_type = st.selectbox(
            "Backend",
            options=available,
            index=idx_default,
            key="settings_vs",
        )

    # ── Prompt template ────────────────────────────────────
    st.markdown("### Prompt template")
    st.session_state["custom_prompt_text"] = st.text_area(
        "Edit the prompt sent to the model",
        value=st.session_state.get("custom_prompt_text", DEFAULT_PROMPT),
        height=240,
        key="settings_prompt",
    )
    if st.button("↺ Reset prompt", key="settings_reset_prompt"):
        st.session_state["custom_prompt_text"] = DEFAULT_PROMPT
        st.rerun()

    # ── System info ────────────────────────────────────────
    # Reports the configuration actually in use. Every row is derived from
    # live state rather than hard-coded, so it stays correct when the
    # embedding backend or rerank provider is switched.
    st.markdown("### System")
    is_openai = st.session_state.get("llm_provider") == "openai"
    if is_openai:
        gen_vision = st.session_state.get("openai_vision_model", "gpt-5.4")
        gen_chat = st.session_state.get("openai_chat_model", "gpt-5.4-mini")
        gen_label = "OpenAI (paid)"
    else:
        gen_vision = st.session_state.gwdg_vision_model
        gen_chat = st.session_state.gwdg_chat_model
        gen_label = "GWDG SAIA (free)"

    # Embeddings — name the backend that setup_embedding_model() selected.
    embed_provider = st.session_state.get("embedding_provider") or "unknown"
    embed_labels = {
        "gemini-embed-2": (
            f"Gemini Embedding 2 "
            f"({os.getenv('GEMINI_EMBED_DIM', '3072')}-dim, multimodal)"
        ),
        "jinaclip-v2-local": "JinaCLIP-v2 (local, 1024-dim, joint vision+text)",
        "gwdg": "GWDG e5-mistral (cloud, text-only)",
        "gemini": "Gemini text-embedding-004 (cloud, text-only)",
        "mistral": "Mistral embed (cloud, text-only)",
    }
    embed_label = embed_labels.get(embed_provider, embed_provider)
    embed_space = (
        "text + images in one space"
        if embed_provider in ("gemini-embed-2", "jinaclip-v2-local")
        else "text-only; images fall back to CLIP"
    )

    # Reranking — mirrors the routing used in _run_query().
    text_rr_on = st.session_state.get("enable_reranking", True)
    vision_rr_on = st.session_state.get("enable_vision_rerank", True)
    if not (text_rr_on or vision_rr_on):
        rerank_label = "disabled"
    else:
        if is_openai:
            rr_text = st.session_state.get("openai_rerank_text_model", "gpt-5.4")
            rr_vision = st.session_state.get("openai_rerank_vision_model", "gpt-5.4")
            rr_backend = "OpenAI"
        else:
            rr_text = st.session_state.gwdg_chat_model
            rr_vision = st.session_state.gwdg_vision_model
            rr_backend = "GWDG"
        stages = []
        if text_rr_on:
            stages.append(f"text `{rr_text}`")
        if vision_rr_on:
            stages.append(f"vision `{rr_vision}`")
        rerank_label = f"{rr_backend} — " + " / ".join(stages)

    abstain_label = (
        "on (frames hidden when no moment is relevant)"
        if st.session_state.get("enable_abstention", True) else "off"
    )

    st.markdown(
        f"""
| Component | Value |
|---|---|
| Embeddings | {embed_label} |
| Embedding space | {embed_space} |
| Generation provider | {gen_label} |
| Vision model (answers) | `{gen_vision}` |
| Chat model (text-only) | `{gen_chat}` |
| Rerank (retrieval) | {rerank_label} |
| Out-of-scope abstention | {abstain_label} |
| OCR engine | `{OCR_ENGINE or "none"}` |
| Vector store | `{st.session_state.vector_store_type}` |
| Speech-to-text | OpenAI Whisper (local) |
"""
    )


# ═══════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════
def _render_footer():
    """Close the page.

    Without one the content simply stops, which reads as an unfinished
    page rather than the end of a document. It also carries the honest
    framing: this is a research prototype being evaluated, not a product,
    and anyone who lands on it should know that without having to ask.
    """
    catalog = scan_demo_videos()
    n_videos = sum(len(v) for v in catalog.values())
    n_genres = len(catalog)
    n_frames = sum(
        v.get("frame_count", 0) for group in catalog.values() for v in group
    )
    st.markdown(
        f"""
        <div class="lab-footer">
          <div class="lab-footer-grid">
            <div>
              <div class="lab-footer-title">{APP_TITLE_HTML}</div>
              <p>Ask a video a question in your own words and get the
                 answer with the exact moments it came from.</p>
            </div>
            <div>
              <div class="lab-footer-head">Corpus</div>
              <ul>
                <li><b>{n_videos}</b> videos across <b>{n_genres}</b> genres</li>
                <li><b>{n_frames:,}</b> key frames indexed</li>
                <li>OCR, speech and image in one space</li>
              </ul>
            </div>
            <div>
              <div class="lab-footer-head">Research</div>
              <ul>
                <li>Md. Imdadul Hoque</li>
                <li>Master&#39;s thesis, 2026</li>
                <li>University of Bremen</li>
              </ul>
            </div>
          </div>
          <div class="lab-footer-rule">
            <span>Research prototype under evaluation. Answers are generated
                  and can be wrong, so check the frames.</span>
            <span class="lab-footer-mark">MRAG</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main():
    _init_state()
    st.markdown(_build_css(), unsafe_allow_html=True)

    if st.session_state.llm_provider is None:
        st.error("Set GWDG_API_KEY, GOOGLE_API_KEY, or MISTRAL_API_KEY in your .env file.")
        st.stop()

    # Intake gate. Neither page shows the app header, the sidebar or the
    # tabs, so a participant cannot reach the system before consenting, and
    # the first screen they see is one question at a time rather than a
    # status bar and a wall of settings.
    if st.session_state.study_stage == "login":
        _render_login_page()
        _emit_page_actions()
        return
    if st.session_state.study_stage == "background":
        _render_background_page()
        _emit_page_actions()
        return
    if st.session_state.study_stage == "closing":
        _render_closing_page()
        _emit_page_actions()
        return
    if st.session_state.study_stage == "final":
        _render_final_page()
        _emit_page_actions()
        return
    if st.session_state.study_stage == "done":
        _render_done_page()
        _emit_page_actions()
        return

    _render_header()
    # Installed here rather than beside the question box, because the
    # button that most needs it, Load this video, lives on the library
    # page and never reaches that column.
    _install_click_feedback()
    _render_sidebar()

    # A participant sees one tab. Upload and Settings are facilitator tools,
    # and Settings can change the model, the top_k values and the abstention
    # gate, so a curious participant clicking through it changes their own
    # condition halfway through a session. Every answer records the settings
    # it ran under, so it would be detectable afterwards, but detecting it
    # after twelve sessions is not a repair.
    #
    # They stay visible under the code `dev`, which is what the development
    # skip button and the pre-session checklist both use, so nothing the
    # facilitator needs is harder to reach.
    if _is_facilitator():
        watch_tab, upload_tab, settings_tab = st.tabs([
            ":material/play_circle: Watch & Ask",
            ":material/upload: Upload new video",
            ":material/settings: Settings",
        ])
        with watch_tab:
            _render_watch_and_ask()
        with upload_tab:
            _render_upload_tab()
        with settings_tab:
            _render_settings_tab()
    else:
        _render_watch_and_ask()

    _render_footer()

    # Drawn last, over whatever the participant was looking at. Only one
    # window can be open at a time, so the two others hold back while this
    # one is owed.
    if st.session_state.get("cat_feedback_for"):
        _category_feedback_dialog()
    elif st.session_state.get("confirm_finish"):
        _finish_dialog()
    elif st.session_state.get("more_videos_for"):
        _more_videos_dialog()
    if st.session_state.pop("catfb_save_failed", False):
        st.warning("Your answers about the last category could not be fully "
                   "saved. Tell the facilitator before continuing.")


if __name__ == "__main__":
    main()
