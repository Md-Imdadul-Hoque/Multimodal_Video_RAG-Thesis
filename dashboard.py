"""dashboard.py — the study data as a page, updating itself.

Reading the study through `study_data.py --show` means scrolling a
terminal and holding the numbers in your head. This is the same data as a
page you leave open on a second screen. It re-reads the database on a
timer, so a session in progress fills it in as it happens and nothing has
to be re-run.

Run it beside the study app, on its own port:

    venv/Scripts/python.exe -m streamlit run dashboard.py --server.port 8600

Safe to leave open during a session. The connection is opened query_only
and closed after every read, and SQLite's WAL mode lets a reader and the
writing app share the file. This is not DB Browser, which takes a write
lock and can block the app mid-answer.
"""

import glob
import io
import json
import os
import sqlite3
import sys
import zlib
from datetime import datetime

import altair as alt
import pandas as pd
import streamlit as st
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.background_questions import (  # noqa: E402
    BACKGROUND_QUESTIONS, GENDER_OPTIONS, VIDEO_TYPE_OPTIONS)

DB = os.path.join("study_logs", "study.db")
# The two datasets the page can show. The pilot study's files were moved
# out of the main study's before participant P01, so the main study holds
# P01 to P21 only and the pilot can be analysed on its own.
DATASETS = {"Main study": DB,
            "Pilot study": os.path.join("study_logs", "pilot", "study.db")}


def current_db() -> str:
    """The database of the dataset chosen at the top of the page."""
    return DATASETS.get(st.session_state.get("dataset") or "Main study", DB)

# The counterbalancing table in the study script plans for twenty-one,
# three categories each, so every category is seen nine times. The count
# has to divide participants times three by the number of categories:
# twenty-one and twenty-eight do for seven categories, twenty-four does
# not, which is why this is not the round number it looks like it should
# be.
TARGET_PARTICIPANTS = 21
CATEGORIES = ["Lessons and lectures", "Sports",
              "Product review", "Talks and interviews", "How-to guides",
              "Documentary and News", "Vlog and influencer"]

# The four statements of the window a participant answers when leaving a
# category, in the order asked, with the short name used on this page.
CAT_STATEMENTS = [
    ("cat_correct", "Correct",
     "The answers I got about these videos were correct."),
    ("cat_find", "Find",
     "The frames shown took me to the right part of the video."),
    ("cat_rely", "Rely",
     "For videos like these, I would ask the system instead of watching "
     "the whole video."),
    ("cat_use", "Use",
     "To find a specific part or information of a video, I would use this system."),
]
AGREE_LABELS = {1: "1 Strongly disagree", 2: "2 Disagree", 3: "3 Neither",
                4: "4 Agree", 5: "5 Strongly agree"}
AGREE_COLOURS = ["#B3412C", "#E7A08F", "#D5DCE5", "#93B4EA", "#2563EB"]
# Fewer answers than this in a category and its feedback rests on a short
# visit; it is kept, and marked, rather than dropped.
SHORT_VISIT = 3
ROOT = os.path.dirname(os.path.abspath(__file__))

INK = "#0C2440"
ACCENT = "#2563EB"
MUTED = "#5B7699"
LINE = "#CBD9EA"

st.set_page_config(page_title="Study data", page_icon="📊", layout="wide")

st.markdown(
    f"""
    <style>
    .stApp {{background: #F4F7FB;}}
    [data-testid="stMainBlockContainer"] {{padding-top: 1.5rem; max-width: 1500px;}}
    h1, h2, h3 {{color: {INK};}}
    [data-testid="stMetricValue"] {{color: {INK}; font-size: 30px;}}
    [data-testid="stMetricLabel"] {{color: {MUTED};}}
    .dash-head {{
        background: #1E3A5F; color: #FFFFFF;
        padding: 16px 22px; border-radius: 12px; margin-bottom: 18px;
        display: flex; align-items: baseline; justify-content: space-between;
        flex-wrap: wrap; gap: 10px;
    }}
    .dash-head h1 {{
        color: #FFFFFF !important; font-size: 24px; margin: 0; padding: 0 !important;
    }}
    .dash-head span {{color: #AFC6DE; font-size: 13px;}}
    .empty-note {{
        background: #FFFFFF; border: 1px solid {LINE}; border-radius: 12px;
        padding: 26px; color: {MUTED}; text-align: center;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


def read(sql: str, params: tuple = ()) -> pd.DataFrame:
    """One query against the live database, read only, connection closed.

    query_only is set on the connection rather than trusted to the SQL,
    so a mistake in here cannot write to a study in progress.
    """
    path = current_db()
    if not os.path.exists(path):
        return pd.DataFrame()
    conn = sqlite3.connect(path, timeout=5)
    try:
        conn.execute("PRAGMA query_only = ON")
        return pd.read_sql_query(sql, conn, params=params)
    except Exception:
        return pd.DataFrame()
    finally:
        conn.close()


def msd(values, fmt: str = ".2f", signed: bool = False) -> str:
    """Mean ± standard deviation as one string, or a dash with no data.

    The supervisor asked for the spread beside every mean (8 October
    2026). With about twenty participants, a group split between people
    who liked the system and people who did not gives a middling mean that
    describes nobody, and only the spread shows it. The sample standard
    deviation, so it needs two values; with one there is only the mean.
    """
    s = pd.to_numeric(pd.Series(values), errors="coerce").dropna()
    if s.empty:
        return "—"
    f = ("+" if signed else "") + fmt
    if len(s) < 2:
        return format(s.mean(), f)
    return f"{format(s.mean(), f)} ± {format(s.std(), fmt)}"


def _ordered(present, order):
    """The groups present, in the given order and then alphabetically."""
    first = [g for g in (order or []) if g in present]
    return first + sorted(g for g in present if g not in first)


def mean_sd_chart(df: pd.DataFrame, value: str, group: str, domain: list,
                  base: float, order: list = None, title: str = None,
                  zones: bool = False, fmt: str = ".2f"):
    """One bar per group to its mean, with a line for one SD either side.

    The usual way to show a mean with its spread, and what the supervisor
    meant by error indication. The numbers themselves are written into the
    row label, so nothing has to be read off the axis. The bar starts at
    base: the bottom of a 1 to 5 scale, or 0 on a scale that has a
    neutral middle, where a bar to the left is a negative mean. The SD
    line stops at the ends of the scale rather than running off the chart.
    With zones, the -3 to +3 scale is shaded as the UEQ handbook reads it:
    below -0.8 negative, -0.8 to +0.8 neutral, above +0.8 positive.
    """
    d = df[[group, value]].copy()
    d[value] = pd.to_numeric(d[value], errors="coerce")
    d = d.dropna()
    if title:
        st.markdown(f"**{title}**")
    if d.empty:
        need("No answers yet.")
        return
    stat = d.groupby(group)[value].agg(["mean", "std", "count"]).reset_index()
    stat["std"] = stat["std"].fillna(0.0)
    stat["lo"] = (stat["mean"] - stat["std"]).clip(lower=domain[0])
    stat["hi"] = (stat["mean"] + stat["std"]).clip(upper=domain[1])
    stat["base"] = base
    sign = "+" if base == 0 and domain[0] < 0 else ""
    stat["row"] = [
        f"{g}   {format(m, sign + fmt)} ± {format(sd, fmt)}   (n = {int(n)})"
        for g, m, sd, n in zip(stat[group], stat["mean"], stat["std"],
                               stat["count"])]
    by_group = dict(zip(stat[group], stat["row"]))
    rows = [by_group[g] for g in _ordered(set(stat[group]), order)]
    x_scale = alt.Scale(domain=domain)
    y = alt.Y("row:N", sort=rows, title=None,
              axis=alt.Axis(labelLimit=460, labelFontSize=12,
                            labelOverlap=False))
    layers = []
    if zones:
        z = pd.DataFrame({"x0": [domain[0], -0.8, 0.8],
                          "x1": [-0.8, 0.8, domain[1]],
                          "zone": ["negative", "neutral", "positive"]})
        layers.append(alt.Chart(z).mark_rect(opacity=0.45).encode(
            x=alt.X("x0:Q", scale=x_scale, title=None), x2="x1:Q",
            color=alt.Color("zone:N", legend=None, scale=alt.Scale(
                domain=["negative", "neutral", "positive"],
                range=["#F6DCD5", "#ECEFF4", "#D9EEDC"]))))
    layers.append(alt.Chart(stat).mark_bar(size=18).encode(
        x=alt.X("base:Q", scale=x_scale, title=None), x2="mean:Q", y=y,
        color=alt.condition(alt.datum.mean >= base, alt.value(ACCENT),
                            alt.value("#B3412C")),
        tooltip=[alt.Tooltip(f"{group}:N", title="Group"),
                 alt.Tooltip("mean:Q", title="Mean", format=fmt),
                 alt.Tooltip("std:Q", title="SD", format=fmt),
                 alt.Tooltip("count:Q", title="n")]))
    layers.append(alt.Chart(stat).mark_rule(color=INK, strokeWidth=1.6)
                  .encode(x=alt.X("lo:Q", scale=x_scale), x2="hi:Q", y=y))
    for end in ("lo", "hi"):
        layers.append(alt.Chart(stat).mark_tick(color=INK, thickness=1.6,
                                                size=12)
                      .encode(x=alt.X(f"{end}:Q", scale=x_scale), y=y))
    if domain[0] < base < domain[1]:
        layers.append(alt.Chart(pd.DataFrame({"x": [base]})).mark_rule(
            color="#526B8C").encode(x=alt.X("x:Q", scale=x_scale)))
    st.altair_chart(alt.layer(*layers).properties(height=alt.Step(34)),
                    width="stretch")


def share_chart(df: pd.DataFrame, value: str, group: str, levels: list,
                labels: dict, colours: list, order: list = None,
                title: str = None, band=None, white: tuple = (0, 4)):
    """For each group, how many gave each answer, as one bar of 100 per cent.

    Read like a progress bar split into colours: "72 per cent gave 5". A
    group split into people who liked something and people who did not
    shows as two large blocks at opposite ends, which a mean hides. With
    band, values are first put into bands (the 0 to 100 workload scale in
    five), and labels name the bands. white lists the positions in levels
    whose colour is dark enough to need white text.
    """
    d = df[[group, value]].copy()
    d[value] = pd.to_numeric(d[value], errors="coerce")
    d = d.dropna()
    if title:
        st.markdown(f"**{title}**")
    if d.empty:
        need("No answers yet.")
        return
    d["level"] = d[value].map(band) if band else d[value].round().astype(int)
    st.markdown(
        '<div style="display:flex;gap:16px;flex-wrap:wrap;font-size:12.5px;'
        'color:#2C4B6E;margin:0 0 6px;">' + "".join(
            f'<span><span style="display:inline-block;width:11px;height:11px;'
            f'border-radius:2px;background:{c};margin-right:5px;'
            f'vertical-align:-1px;"></span>{labels[lv]}</span>'
            for lv, c in zip(levels, colours)) + '</div>',
        unsafe_allow_html=True)
    rows, order_rows = [], []
    for g in _ordered(set(d[group]), order):
        vals = d.loc[d[group] == g, "level"]
        n = len(vals)
        label = f"{g}   (n = {n})"
        order_rows.append(label)
        start = 0.0
        for lv in levels:
            pct = 100 * int((vals == lv).sum()) / n
            rows.append({"row": label, "level": labels[lv], "start": start,
                         "end": start + pct, "mid": start + pct / 2,
                         "pct": pct, "count": int((vals == lv).sum()),
                         "text": f"{pct:.0f}%" if pct >= 12 else "",
                         "ink": ("#FFFFFF" if levels.index(lv) in white
                                 else "#0C2440")})
            start += pct
    data = pd.DataFrame(rows)
    y = alt.Y("row:N", sort=order_rows, title=None,
              axis=alt.Axis(labelLimit=460, labelFontSize=12,
                            labelOverlap=False))
    bars = alt.Chart(data).mark_bar(size=20).encode(
        x=alt.X("start:Q", scale=alt.Scale(domain=[0, 100]),
                title="per cent of answers", axis=alt.Axis(format="d")),
        x2="end:Q", y=y,
        color=alt.Color("level:N", legend=None, scale=alt.Scale(
            domain=[labels[lv] for lv in levels], range=colours)),
        tooltip=[alt.Tooltip("row:N", title="Group"),
                 alt.Tooltip("level:N", title="Answer"),
                 alt.Tooltip("count:Q", title="People"),
                 alt.Tooltip("pct:Q", title="%", format=".0f")])
    text = alt.Chart(data).mark_text(fontSize=11, fontWeight="bold").encode(
        x="mid:Q", y=y, text="text:N",
        color=alt.Color("ink:N", scale=None))
    st.altair_chart((bars + text).properties(height=alt.Step(30)),
                    width="stretch")


# The five ratings after each answer and the agreement statements share one
# colour scale, red for the low end to blue for the high end.
RATING_LEVELS = [1, 2, 3, 4, 5]
RATING_LABELS = {1: "1 lowest", 2: "2", 3: "3", 4: "4", 5: "5 highest"}
# The 0 to 100 workload scale in five bands, light for little workload and
# dark for a lot. Values come in steps of 5, so each band holds four or
# five of the 21 points.
WORKLOAD_BANDS = ["0 to 20 · very low", "25 to 40 · low",
                  "45 to 60 · medium", "65 to 80 · high",
                  "85 to 100 · very high"]
WORKLOAD_COLOURS = ["#DCE7F5", "#A9C4EA", "#6F9BDB", "#3667C2", "#1E3A6E"]


def workload_band(v):
    for limit, name in zip((20, 40, 60, 80, 100), WORKLOAD_BANDS):
        if v <= limit:
            return name
    return WORKLOAD_BANDS[-1]


def bar(series: pd.Series, title: str):
    """A 1 to 5 distribution, with the empty ratings shown as empty."""
    counts = series.dropna().astype(int).value_counts()
    frame = pd.DataFrame(
        {"answers": [int(counts.get(i, 0)) for i in range(1, 6)]},
        index=[str(i) for i in range(1, 6)],
    )
    st.caption(f"{title} · mean ± SD {msd(series)}")
    st.bar_chart(frame, height=170, color=ACCENT)


@st.cache_data(ttl=3600, show_spinner=False)
def corpus_text_share() -> pd.DataFrame:
    """Per category, how much is on screen and how much is said.

    The measured side of RQ1's "mix of on-screen text and spoken content".
    On screen is the mean number of OCR words per key frame, not the share
    of frames with any text: a match broadcast has a scoreboard and
    advertising boards in nearly every frame, which counted as text and
    put sports above talks. Spoken is words of transcript per minute. Read
    from the corpus, so it is there before anyone rates.
    """
    from demo_manager import _get_display_name
    rows = []
    for path in glob.glob(os.path.join(ROOT, "demo_data", "*", "*",
                                       "frame_metadata.json")):
        vdir = os.path.dirname(path)
        folder = os.path.basename(os.path.dirname(vdir))
        if folder.startswith(("_", ".")):
            continue
        try:
            frames = json.load(open(path, encoding="utf-8"))
        except Exception:
            continue
        words = [int(f.get("word_count") or 0) for f in frames]
        spoken, minutes = 0, 0.0
        seg_path = os.path.join(vdir, "transcription_segments.json")
        if os.path.exists(seg_path):
            try:
                segs = json.load(open(seg_path, encoding="utf-8"))
                spoken = sum(len((g.get("text") or "").split()) for g in segs)
                minutes = (segs[-1].get("end", 0) / 60) if segs else 0.0
            except Exception:
                pass
        rows.append({"category": _get_display_name(folder),
                     "screen_words": sum(words) / max(1, len(words)),
                     "speech_wpm": spoken / minutes if minutes else None})
    if not rows:
        return pd.DataFrame(columns=["category", "videos", "screen_words",
                                     "speech_wpm"])
    df = pd.DataFrame(rows)
    out = df.groupby("category").agg(videos=("screen_words", "size"),
                                     screen_words=("screen_words", "mean"),
                                     speech_wpm=("speech_wpm", "mean"))
    return out.reset_index()


def spearman(x, y):
    """Spearman's rho and its p value, or (None, None) with too few pairs."""
    pairs = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(pairs) < 3 or pairs["x"].nunique() < 2 or pairs["y"].nunique() < 2:
        return None, None
    rho, p = stats.spearmanr(pairs["x"], pairs["y"])
    return float(rho), float(p)


def rho_cell(x, y) -> str:
    """Spearman's rho as a short table cell, or a dash with too little data."""
    rho, p = spearman(x, y)
    if rho is None:
        return "—"
    p_txt = "p < 0.01" if p < 0.01 else f"p = {p:.2f}"
    return f"{rho:+.2f}  ({p_txt})"


# How much data each part needs before it is drawn. Below these a chart is
# one or two dots, which reads as a finding when it is not one.
MIN_CATEGORIES_FOR_RQ1 = 4
MIN_WINDOWS_FOR_RQ3 = 6
TARGET_WINDOWS = TARGET_PARTICIPANTS * 3


# Short names for the six background questions, used as column headers.
# The full wording is in each header's tooltip.
BG_SHORT = {
    "video_freq": "Watches videos",
    "video_types": "Kinds of video",
    "video_sources": "Where",
    "find_habit": "Finding a detail",
    "ai_freq": "Uses AI",
    "ai_trust": "Trusts AI",
}

# The kinds of video a participant can say they watch, each matched to the
# corpus category it stands for. The first seven options are the seven
# categories in the same order, which is what the comment on
# VIDEO_TYPE_OPTIONS in utils/background_questions.py requires.
WATCH_TO_CATEGORY = dict(zip(VIDEO_TYPE_OPTIONS[:len(CATEGORIES)],
                             CATEGORIES))


def need(text: str):
    """A quiet note in place of a chart that has too little data yet."""
    st.markdown(f'<div class="empty-note" style="padding:16px;text-align:'
                f'left;">{text}</div>', unsafe_allow_html=True)


def likert_chart(fb: pd.DataFrame, key: str, title: str):
    """One statement as diverging stacked bars, one bar per category.

    Disagreement runs left of zero and agreement right, with "neither"
    split across the middle, so how far a bar leans is how far that
    category's participants lean (Heiberger and Robbins 2014). Each bar is
    given a fixed height, so three categories or seven, the labels never
    collide.
    """
    rows = []
    for cat, grp in fb.groupby("category"):
        vals = grp[key].dropna().astype(int)
        n = len(vals)
        if not n:
            continue
        pct = {k: 100 * int((vals == k).sum()) / n for k in range(1, 6)}
        start = -(pct[1] + pct[2] + pct[3] / 2)
        for k in range(1, 6):
            rows.append({"category": f"{cat}  (n = {n})",
                         "level": AGREE_LABELS[k],
                         "start": start, "end": start + pct[k],
                         "percent": round(pct[k]),
                         "median": float(vals.median()),
                         "agree": pct[4] + pct[5]})
            start += pct[k]
    st.markdown(f"**{title}**")
    if not rows:
        need("No ratings yet.")
        return
    df = pd.DataFrame(rows)
    order = (df.drop_duplicates("category")
             .sort_values("agree", ascending=False)["category"].tolist())
    bars = alt.Chart(df).mark_bar().encode(
        x=alt.X("start:Q", scale=alt.Scale(domain=[-100, 100]),
                axis=alt.Axis(title="← disagree    per cent of participants"
                              "    agree →", format="d",
                              labelExpr="abs(datum.value)")),
        x2="end:Q",
        y=alt.Y("category:N", sort=order, title=None,
                axis=alt.Axis(labelLimit=320, labelFontSize=12)),
        color=alt.Color("level:N", legend=None,
                        scale=alt.Scale(domain=list(AGREE_LABELS.values()),
                                        range=AGREE_COLOURS)),
        tooltip=["category", "level", alt.Tooltip("percent:Q", title="%"),
                 alt.Tooltip("median:Q", title="median")],
    )
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(
        color="#526B8C").encode(x="x:Q")
    st.altair_chart((bars + zero).properties(height=alt.Step(26)),
                    width="stretch")


def category_feedback_section(answers: pd.DataFrame):
    """The window asked when a participant leaves a category, analysed.

    Organised as tabs, one per question the analysis asks, following the
    plan in the category feedback design note. Charts and correlations
    appear only once there is enough data for them to mean something;
    until then a tab says what it is waiting for.
    """
    st.subheader("Category feedback")
    st.caption("The four statements and two comment boxes a participant "
               "answers when leaving a category they asked questions in.")
    fb = read("SELECT * FROM v_category_feedback")
    if fb.empty:
        need("No category feedback yet. It fills in when a participant "
             "leaves a category they asked questions in.")
        return
    for key, _, _ in CAT_STATEMENTS:
        # Use was added later. Until the app has opened the database
        # once since, the view has no such column, and windows answered
        # before it existed have none to give.
        if key not in fb:
            fb[key] = pd.NA
        fb[key] = pd.to_numeric(fb[key], errors="coerce")

    # Everything below works from these three frames.
    ans = answers.copy()
    ans["played"] = pd.to_numeric(ans.get("moments_played"),
                                  errors="coerce").fillna(0) > 0
    ans["frames_yes"] = ans["frames_right"].map(
        {"Yes": 1.0, "Partly correct": 0.0, "No": 0.0})
    per = fb.groupby("category").agg(
        n=("participant", "nunique"),
        correct=("cat_correct", "mean"), correct_md=("cat_correct", "median"),
        find=("cat_find", "mean"), find_md=("cat_find", "median"),
        rely=("cat_rely", "mean"), rely_md=("cat_rely", "median"),
        use=("cat_use", "mean"), use_md=("cat_use", "median"),
    ).reset_index()
    per_ans = ans.groupby("category").agg(
        answers=("question", "size"),
        answer_correctness=("correctness", "mean"),
        answer_trust=("trust", "mean"),
        frames_right_yes=("frames_yes", "mean"),
        played_share=("played", "mean"),
    ).reset_index()
    per_ans[["frames_right_yes", "played_share"]] *= 100
    table = (per.merge(per_ans, on="category", how="left")
             .merge(corpus_text_share(), on="category", how="left"))
    table["correct_gap"] = table["correct"] - table["answer_correctness"]
    table["rely_gap"] = table["rely"] - table["answer_trust"]
    pc = ans.groupby(["participant", "category"]).agg(
        played_share=("played", "mean"),
        trust=("trust", "mean")).reset_index()
    pc["played_share"] *= 100
    pair = fb.merge(pc, on=["participant", "category"], how="left")
    n_cats = int(table["correct"].notna().sum())

    (t_over, t_cat, t_rq1, t_rq3, t_order, t_comments) = st.tabs([
        "Overview", "By category", "RQ1 · Text and speech",
        "RQ3 · Ratings and behaviour", "Order and short visits",
        f"Comments"])

    # ── Overview ─────────────────────────────────────────────────
    with t_over:
        m = st.columns(3 + len(CAT_STATEMENTS))
        m[0].metric("Windows answered", f"{len(fb)} of {TARGET_WINDOWS}",
                    help=f"{TARGET_PARTICIPANTS} participants times three "
                         f"categories.")
        m[1].metric("Participants", fb["participant"].nunique())
        m[2].metric("Categories rated", f"{n_cats} of {len(CATEGORIES)}")
        for i, (key, short, text) in enumerate(CAT_STATEMENTS, start=3):
            m[i].metric(short, msd(fb[key]),
                        help=f"{text} Mean ± standard deviation over all "
                             f"windows, 1 strongly disagree to 5 strongly "
                             f"agree.")
        st.progress(min(1.0, len(fb) / TARGET_WINDOWS),
                    text=f"{len(fb)} of {TARGET_WINDOWS} windows")

        # Every category, rated or not, against the four statements: the
        # whole comparison on one screen, with how many rated each.
        grid = []
        for cat in CATEGORIES:
            row = table[table["category"] == cat]
            for key, short, _ in CAT_STATEMENTS:
                col = key.replace("cat_", "")
                val = (float(row[col].iloc[0])
                       if len(row) and pd.notna(row[col].iloc[0]) else None)
                n = int(row["n"].iloc[0]) if len(row) else 0
                vals = fb.loc[fb["category"] == cat, key].dropna()
                grid.append({"category": cat, "statement": short,
                             "mean": val, "n": n,
                             "sd": float(vals.std()) if len(vals) > 1
                             else None,
                             "label": f"{val:.1f}" if val is not None else "–"})
        g = pd.DataFrame(grid)
        g["row"] = g.apply(lambda r: f"{r['category']}  (n = {r['n']})",
                           axis=1)
        heat = alt.Chart(g).mark_rect(stroke="#FFFFFF", strokeWidth=2).encode(
            x=alt.X("statement:N", sort=[s for _, s, _ in CAT_STATEMENTS],
                    title=None, axis=alt.Axis(orient="top", labelAngle=0,
                                              labelFontSize=13)),
            y=alt.Y("row:N", sort=None, title=None,
                    axis=alt.Axis(labelLimit=320, labelFontSize=12)),
            color=alt.Color("mean:Q", title="Mean (1 to 5)",
                            scale=alt.Scale(domain=[1, 3, 5],
                                            range=["#B3412C", "#F1EFEA",
                                                   "#2563EB"],
                                            interpolate="rgb")),
            tooltip=["category", "statement", alt.Tooltip("mean:Q",
                     format=".2f"), alt.Tooltip("sd:Q", title="SD",
                     format=".2f"), "n"])
        # White on the strong colours at either end, dark in between.
        text = alt.Chart(g).mark_text(fontSize=13, fontWeight="bold").encode(
            x=alt.X("statement:N", sort=[s for _, s, _ in CAT_STATEMENTS]),
            y=alt.Y("row:N", sort=None), text="label:N",
            color=alt.condition(
                "datum.mean != null && (datum.mean >= 4.2 || datum.mean <= 1.8)",
                alt.value("#FFFFFF"), alt.value("#0C2440")))
        left, right = st.columns([3, 2])
        with left:
            st.markdown("**Mean agreement by category**")
            st.altair_chart((heat + text).properties(height=alt.Step(34)),
                            width="stretch")
        with right:
            st.markdown("**What the four statements ask**")
            for key, short, text_ in CAT_STATEMENTS:
                st.markdown(f"- **{short}** · {text_}")
            st.caption("1 strongly disagree to 5 strongly agree. A dash is "
                       "a category nobody has rated yet. Each category "
                       "should end with about nine ratings.")
        with st.expander("How this section is analysed, and why"):
            st.markdown(
                "- Each statement is one five point agreement item, which "
                "is ordinal. So each category is shown as its **whole "
                "distribution** (By category tab), with the **median** next "
                "to the mean (Sullivan and Artino 2013). Means of such items "
                "are still reported, as is common and defensible (Norman "
                "2010).\n"
                "- The distributions are **diverging stacked bars** centred "
                "on \"neither\" (Heiberger and Robbins 2014).\n"
                "- Every mean is shown with **± one standard deviation**, "
                "and the share of each answer is shown too, so a group that "
                "split into likers and dislikers is visible rather than "
                "averaged into a neutral middle.\n"
                "- With 21 participants each rating three of seven "
                "categories, every category gets **about nine ratings**. "
                "Differences are descriptive. Associations use **Spearman's "
                "rho**, suited to ordinal ratings and small n, and are read "
                "as tendencies.\n"
                "- A category a participant came back to and asked more "
                "about was asked again; the later answers replaced the "
                "earlier ones here (the event log keeps both).")

    # ── By category ──────────────────────────────────────────────
    with t_cat:
        st.markdown(
            '<div style="display:flex;gap:18px;flex-wrap:wrap;font-size:13px;'
            'color:#2C4B6E;margin:2px 0 10px;">' + "".join(
                f'<span><span style="display:inline-block;width:12px;'
                f'height:12px;border-radius:2px;background:{colour};'
                f'margin-right:6px;vertical-align:-1px;"></span>{label}</span>'
                for label, colour in zip(AGREE_LABELS.values(),
                                         AGREE_COLOURS))
            + '</div>', unsafe_allow_html=True)
        for key, short, text_ in CAT_STATEMENTS:
            likert_chart(fb, key, f"{short} · {text_}")

        names = {short: key for key, short, _ in CAT_STATEMENTS}
        pick = st.radio("Statement to plot", list(names), horizontal=True,
                        key="catfb_spread_pick")
        mean_sd_chart(fb, names[pick], "category", [1, 5], base=1,
                      order=CATEGORIES,
                      title=f"{pick}: average ± standard deviation")
        st.caption("The bar runs to the average agreement, 1 strongly "
                   "disagree to 5 strongly agree, and the thin line shows "
                   "one standard deviation either side. The coloured bars "
                   "above show how many gave each answer.")

        st.markdown("**The statements, per category**")
        stat = fb.groupby("category").agg(
            n=("participant", "nunique"),
            **{f"{short}": (key, msd) for key, short, _ in CAT_STATEMENTS},
            **{f"{short} md": (key, "median")
               for key, short, _ in CAT_STATEMENTS}).reset_index()
        stat = stat[["category", "n"] + [
            c for _, short, _ in CAT_STATEMENTS
            for c in (short, f"{short} md")]]
        st.dataframe(
            stat, width="stretch", hide_index=True,
            column_config={
                "category": "Category", "n": "Rated by",
                **{f"{short} md": st.column_config.NumberColumn(
                    "median", format="%.1f")
                   for _, short, _ in CAT_STATEMENTS}})
        st.caption("Each statement as mean ± standard deviation, then its "
                   "median, 1 strongly disagree to 5 strongly agree.")
        st.markdown("**Against the single answers in the same category**")
        st.dataframe(
            table[["category", "answers", "correct", "answer_correctness",
                   "correct_gap", "rely", "answer_trust", "rely_gap",
                   "frames_right_yes", "played_share"]],
            width="stretch", hide_index=True,
            column_config={
                "category": "Category", "answers": "Answers",
                "correct": st.column_config.NumberColumn("Correct",
                                                         format="%.2f"),
                "answer_correctness": st.column_config.NumberColumn(
                    "Answer correctness", format="%.2f"),
                "correct_gap": st.column_config.NumberColumn(
                    "Gap", format="%+.2f",
                    help="Correct minus the mean correctness of the "
                         "category's answers. Positive: the category is "
                         "remembered better than its answers were rated."),
                "rely": st.column_config.NumberColumn("Rely", format="%.2f"),
                "answer_trust": st.column_config.NumberColumn(
                    "Answer trust", format="%.2f"),
                "rely_gap": st.column_config.NumberColumn(
                    "Gap", format="%+.2f",
                    help="Rely minus the mean trust given to the "
                         "category's answers."),
                "frames_right_yes": st.column_config.NumberColumn(
                    "Frame right %", format="%.0f"),
                "played_share": st.column_config.NumberColumn(
                    "Moment played %", format="%.0f"),
            })
        st.caption("All ratings 1 to 5. Frame right % is the share of "
                   "answers whose frame was judged right; Moment played % "
                   "the share where the participant played a moment.")

    # ── RQ1: text and speech ─────────────────────────────────────
    with t_rq1:
        st.markdown("Does the mix of on-screen text and speech in a "
                    "category go with how well it was judged? The measures "
                    "come from the corpus: words on screen per key frame, "
                    "and transcript words per minute.")
        rq1 = table.sort_values("screen_words", ascending=False)
        st.dataframe(
            rq1[["category", "screen_words", "speech_wpm", "n", "correct",
                 "find"]],
            width="stretch", hide_index=True,
            column_config={
                "category": "Category",
                "screen_words": st.column_config.NumberColumn(
                    "Words on screen per frame", format="%.1f"),
                "speech_wpm": st.column_config.NumberColumn(
                    "Words spoken per minute", format="%.0f"),
                "n": "Rated by",
                "correct": st.column_config.NumberColumn("Correct",
                                                         format="%.2f"),
                "find": st.column_config.NumberColumn("Find", format="%.2f"),
            })
        if n_cats < MIN_CATEGORIES_FOR_RQ1:
            need(f"The chart and correlations appear once at least "
                 f"{MIN_CATEGORIES_FOR_RQ1} categories have been rated "
                 f"({n_cats} so far). With fewer, a rank correlation is "
                 f"meaningless.")
        else:
            corr = pd.DataFrame({
                "": ["Words on screen", "Words spoken"],
                "Correct": [rho_cell(table["screen_words"], table["correct"]),
                            rho_cell(table["speech_wpm"], table["correct"])],
                "Find": [rho_cell(table["screen_words"], table["find"]),
                         rho_cell(table["speech_wpm"], table["find"])],
            })
            left, right = st.columns([3, 2])
            with left:
                # A dot plot rather than a scatter: one row per category,
                # most text on screen at the top, so the trend reads down
                # the rows and no label can sit on another.
                long = table.melt(id_vars=["category", "screen_words"],
                                  value_vars=["correct", "find"],
                                  var_name="statement",
                                  value_name="mean").dropna()
                long["statement"] = long["statement"].str.capitalize()
                long["row"] = long.apply(
                    lambda r: f"{r['category']}  ({r['screen_words']:.0f} "
                              f"words)", axis=1)
                order = (long.drop_duplicates("row")
                         .sort_values("screen_words", ascending=False)["row"]
                         .tolist())
                base = alt.Chart(long).encode(
                    y=alt.Y("row:N", sort=order, title="Most text on screen "
                            "at the top", axis=alt.Axis(labelLimit=320,
                                                       labelFontSize=12)))
                lines = base.mark_rule(color="#CBD9EA", strokeWidth=2).encode(
                    x=alt.X("min(mean):Q", scale=alt.Scale(domain=[1, 5])),
                    x2="max(mean):Q")
                dots = base.mark_circle(size=150, opacity=1).encode(
                    x=alt.X("mean:Q", title="Mean rating (1 to 5)",
                            scale=alt.Scale(domain=[1, 5])),
                    color=alt.Color("statement:N", title=None,
                                    scale=alt.Scale(range=["#2563EB",
                                                           "#0F9D73"]),
                                    legend=alt.Legend(orient="top")),
                    tooltip=["category", "statement",
                             alt.Tooltip("mean:Q", format=".2f"),
                             alt.Tooltip("screen_words:Q", format=".1f",
                                         title="words on screen")])
                st.altair_chart((lines + dots).properties(height=alt.Step(30)),
                                width="stretch")
            with right:
                st.markdown("**Spearman's rho over the category means**")
                st.dataframe(corr, width="stretch", hide_index=True)
                st.caption("Positive with words on screen: categories with "
                           "more text were judged better. With at most seven "
                           "categories this is a tendency to report, not a "
                           "test to pass.")

    # ── RQ3: ratings against behaviour ───────────────────────────
    with t_rq3:
        st.markdown("Do the statements match what participants did? One "
                    "point per participant and category.")
        n_win = int(pair["cat_find"].notna().sum())
        if n_win < MIN_WINDOWS_FOR_RQ3:
            need(f"The charts appear once at least {MIN_WINDOWS_FOR_RQ3} "
                 f"windows are answered ({n_win} so far).")
        else:
            # A little jitter, because ratings are whole numbers and nine
            # people who all said 4 would otherwise be one dot. Fixed per
            # participant and category, so the dots do not jump at every
            # refresh of the page.
            jit = pair.copy()
            jit["jitter"] = [
                ((zlib.crc32(f"{p}|{c}".encode()) % 1000) / 1000 - 0.5) * 0.3
                for p, c in zip(jit["participant"], jit["category"])]
            jit["fx"] = jit["cat_find"] + jit["jitter"]
            jit["fy"] = jit["cat_rely"] + jit["jitter"]
            left, right = st.columns(2)
            with left:
                st.markdown("**Find against moments actually played**")
                st.caption("Spearman's rho: " + rho_cell(
                    pair["cat_find"], pair["played_share"]))
                st.altair_chart(alt.Chart(jit.dropna(subset=["cat_find"]))
                    .mark_circle(size=70, opacity=0.65, color="#2563EB")
                    .encode(
                        x=alt.X("fx:Q", title="Find (1 to 5)",
                                scale=alt.Scale(domain=[0.5, 5.5])),
                        y=alt.Y("played_share:Q", title="Answers with a "
                                "moment played (%)",
                                scale=alt.Scale(domain=[0, 100])),
                        tooltip=["participant", "category", "cat_find",
                                 alt.Tooltip("played_share:Q",
                                             format=".0f")])
                    .properties(height=280), width="stretch")
                st.caption("Agreeing the frames led to the right part, "
                           "then never playing them, is a judgement made "
                           "from the picture alone.")
            with right:
                st.markdown("**Rely against trust in the answers**")
                st.caption("Spearman's rho: " + rho_cell(
                    pair["cat_rely"], pair["trust"]))
                st.altair_chart(alt.Chart(jit.dropna(subset=["cat_rely"]))
                    .mark_circle(size=70, opacity=0.65, color="#0F9D73")
                    .encode(
                        x=alt.X("trust:Q", title="Mean trust in the "
                                "answers (1 to 5)",
                                scale=alt.Scale(domain=[0.5, 5.5])),
                        y=alt.Y("fy:Q", title="Rely (1 to 5)",
                                scale=alt.Scale(domain=[0.5, 5.5])),
                        tooltip=["participant", "category", "cat_rely",
                                 alt.Tooltip("trust:Q", format=".2f")])
                    .properties(height=280), width="stretch")
                odd = pair[(pair["trust"] >= 4) & (pair["cat_rely"] <= 2)]
                st.caption(
                    f"{len(odd)} window(s) trusted the answers (4 or more) "
                    f"but would not rely on the system for that kind of "
                    f"video (2 or less); worth reading their comments."
                    if len(odd) else
                    "No window trusted the answers but would not rely on "
                    "the system for that kind of video.")

    # ── Order and short visits ───────────────────────────────────
    with t_order:
        left, right = st.columns([3, 2])
        with left:
            st.markdown("**By the order the category came in**")
            ordered = fb.copy()
            ordered["position"] = ordered["position"].apply(
                lambda x: {1: "1st", 2: "2nd", 3: "3rd"}.get(
                    int(x), f"{int(x)}th") if pd.notna(x) else "?")
            by_pos = ordered.groupby("position").agg(
                windows=("category", "size"),
                **{short: (key, msd) for key, short, _ in CAT_STATEMENTS}
            ).reset_index()
            st.dataframe(by_pos, width="stretch", hide_index=True)
            st.caption("Mean ± standard deviation, 1 to 5.")
            st.caption("Every category comes first, second and third "
                       "equally often, so the rows should look alike. A "
                       "drift downwards suggests fatigue; upwards, "
                       "learning.")
        with right:
            short = fb[fb["n_answers"] < SHORT_VISIT]
            st.markdown(f"**Short visits** (fewer than {SHORT_VISIT} "
                        f"answers)")
            st.metric("Windows", f"{len(short)} of {len(fb)}")
            if len(short):
                st.dataframe(short[["participant", "category", "n_answers"]]
                             .rename(columns={"n_answers": "answers"}),
                             width="stretch", hide_index=True)
            st.caption("Kept, not dropped: real judgements on little "
                       "evidence. Report results with and without them.")

    # ── Comments ─────────────────────────────────────────────────
    with t_comments:
        notes = fb[["category", "participant", "cat_positive",
                    "cat_negative"]].copy()
        for col in ("cat_positive", "cat_negative"):
            notes[col] = notes[col].fillna("").astype(str).str.strip()
        notes = notes[(notes["cat_positive"] != "")
                      | (notes["cat_negative"] != "")]
        if notes.empty:
            need("No comments yet. Both boxes are optional.")
        else:
            st.dataframe(
                notes.sort_values(["category", "participant"]),
                width="stretch", hide_index=True,
                column_config={
                    "category": "Category", "participant": "Participant",
                    "cat_positive": st.column_config.TextColumn(
                        "What worked well", width="large"),
                    "cat_negative": st.column_config.TextColumn(
                        "What did not, or should improve", width="large"),
                })
            st.caption(f"{int((notes['cat_positive'] != '').sum())} "
                       f"positive and "
                       f"{int((notes['cat_negative'] != '').sum())} negative "
                       f"comments.")


def option_chart(answers: pd.Series, options: list, many: bool):
    """How many participants chose each option, every option shown.

    An option nobody chose is drawn as an empty row rather than left out,
    because "no one watches sports" is a finding and a missing row hides
    it. For a question with several answers a participant counts once
    under each pick, so the bars add up to more than the people asked.
    """
    answered = answers.dropna()
    answered = answered[answered.astype(str).str.strip() != ""]
    counts = {}
    for value in answered:
        for pick in (str(value).split("; ") if many else [str(value)]):
            counts[pick] = counts.get(pick, 0) + 1
    # Anything recorded under an earlier wording goes last, not lost.
    order = list(options) + [o for o in counts if o not in options]
    df = pd.DataFrame({"option": order,
                       "n": [counts.get(o, 0) for o in order]})
    n = len(answered)
    base = alt.Chart(df).encode(
        y=alt.Y("option:N", sort=order, title=None,
                axis=alt.Axis(labelLimit=340, labelOverlap=False,
                              labelFontSize=11)))
    bars = base.mark_bar(color=ACCENT, cornerRadiusEnd=2).encode(
        x=alt.X("n:Q", title="participants",
                scale=alt.Scale(domain=[0, max(1, n)]),
                # Whole people only: left to itself the axis puts ticks at
                # halves and prints each count twice.
                axis=alt.Axis(values=list(range(0, max(1, n) + 1,
                                                max(1, -(-n // 8)))),
                              format="d")),
        tooltip=[alt.Tooltip("option:N", title="Answer"),
                 alt.Tooltip("n:Q", title="Participants")])
    labels = base.mark_text(align="left", dx=4, fontSize=11,
                            color="#2C4B6E").encode(x="n:Q", text="n:Q")
    st.altair_chart((bars + labels).properties(height=alt.Step(22)),
                    width="stretch")
    return n


def participants_section(people: pd.DataFrame, answers: pd.DataFrame):
    """Who took part: the intake, the six background answers, and what
    the background says about the ratings."""
    st.subheader("Participants and background")
    st.caption("The intake (code, age, gender, consent) and the six quick "
               "questions asked before the session.")
    if people.empty:
        need("No one has completed the intake yet.")
        return
    bg = read("SELECT * FROM v_background")
    if bg.empty:
        bg = pd.DataFrame(columns=["participant"] + list(BG_SHORT))
    texts = {k: q for k, q, _, _, _ in BACKGROUND_QUESTIONS}

    t_who, t_answers, t_glance, t_against = st.tabs([
        "Who took part", "Background answers", "Background at a glance",
        "Background and ratings"])

    # ── The intake ───────────────────────────────────────────────
    with t_who:
        ages = pd.to_numeric(people["age"], errors="coerce").dropna()
        finished = int((people["finished"] == "yes").sum())
        m = st.columns(4)
        m[0].metric("Participants", f"{len(people)} of {TARGET_PARTICIPANTS}")
        m[1].metric("Age, median", f"{ages.median():.0f}" if len(ages)
                    else "—",
                    help=(f"Range {ages.min():.0f} to {ages.max():.0f}, "
                          f"mean {ages.mean():.1f}.") if len(ages) else None)
        m[2].metric("Background answered",
                    f"{bg['participant'].nunique()} of {len(people)}")
        m[3].metric("Sessions finished", f"{finished} of {len(people)}",
                    help="Reached the closing questionnaire and ended the "
                         "session.")
        gender = people["gender"].fillna("Not recorded").value_counts()
        st.markdown(
            "**Gender** &nbsp; " + " &nbsp;·&nbsp; ".join(
                f"{g} {int(gender.get(g, 0))}" for g in GENDER_OPTIONS)
            + (f" &nbsp;·&nbsp; Not recorded {int(gender['Not recorded'])}"
               if "Not recorded" in gender else ""))
        st.dataframe(people, width="stretch", hide_index=True)

    # ── One row per participant, the six answers in full ─────────
    with t_answers:
        table = people[["participant", "age", "gender"]].merge(
            bg, on="participant", how="left")
        keys = [k for k in BG_SHORT if k in table]
        st.dataframe(
            table[["participant", "age", "gender"] + keys],
            width="stretch", hide_index=True,
            # The two questions with several answers get the room to show
            # them; the rest are one short phrase each.
            column_config={k: st.column_config.TextColumn(
                BG_SHORT[k], help=texts.get(k, ""),
                width="large" if k in ("video_types", "video_sources")
                else None) for k in keys})
        st.caption("Hover a header for the full question. The two questions "
                   "with several answers hold the picks joined by a "
                   "semicolon. A blank means the participant was not asked "
                   "it: the earliest pilot sessions ran a version without "
                   "the questions about kinds of video and where.")

    # ── Each question as counts ───────────────────────────────────
    with t_glance:
        if bg.empty:
            need("No background answers yet.")
        else:
            for row in range(0, len(BACKGROUND_QUESTIONS), 2):
                cols = st.columns(2, gap="large")
                for col, (key, text, options, _, kind) in zip(
                        cols, BACKGROUND_QUESTIONS[row:row + 2]):
                    with col:
                        st.markdown(f"**{text}**")
                        if key not in bg:
                            st.caption("Not in this database.")
                            continue
                        n = option_chart(bg[key], options, kind == "many")
                        st.caption(f"{n} answered" + (
                            " · several answers allowed, so the bars add "
                            "up to more" if kind == "many" else ""))

    # ── What the background says about the ratings ───────────────
    with t_against:
        st.markdown("##### 1 · Did people rate the kinds of video they "
                    "already watch differently?")
        st.caption("Each category a participant explored, split by whether "
                   "they had said they watch that kind of video regularly. "
                   "If the two rows differ a lot, a category's score says as "
                   "much about who saw it as about the system.")
        watched = {}
        for _, r in bg.dropna(subset=["video_types"]).iterrows():
            picks = str(r["video_types"]).split("; ")
            watched[r["participant"]] = {WATCH_TO_CATEGORY[p] for p in picks
                                         if p in WATCH_TO_CATEGORY}

        def familiar(row):
            if row["participant"] not in watched:
                return None
            return ("Watches this kind" if row["category"] in
                    watched[row["participant"]] else "Does not")

        fb = read("SELECT * FROM v_category_feedback")
        groups = ["Watches this kind", "Does not"]
        out = pd.DataFrame({"group": groups})
        if not fb.empty:
            fb["group"] = fb.apply(familiar, axis=1)
            for key, short, _ in CAT_STATEMENTS:
                if key not in fb:
                    fb[key] = pd.NA
                fb[key] = pd.to_numeric(fb[key], errors="coerce")
            g = fb.dropna(subset=["group"]).groupby("group").agg(
                windows=("category", "size"),
                **{short: (key, msd) for key, short, _ in CAT_STATEMENTS})
            out = out.merge(g.reset_index(), on="group", how="left")
        if not answers.empty:
            a = answers.copy()
            a["group"] = a.apply(familiar, axis=1)
            g = a.dropna(subset=["group"]).groupby("group").agg(
                answers=("question", "size"),
                correctness=("correctness", msd),
                trust=("trust", msd))
            out = out.merge(g.reset_index(), on="group", how="left")
        if "windows" not in out or out["windows"].isna().all():
            need("Waiting for category feedback from participants who "
                 "answered the question about kinds of video.")
        else:
            fmt = st.column_config.NumberColumn
            st.dataframe(out, width="stretch", hide_index=True, column_config={
                "group": st.column_config.TextColumn("Category explored"),
                "windows": fmt("Windows", format="%d"),
                "answers": fmt("Answers", format="%d"),
                "correctness": "Answer correctness",
                "trust": "Answer trust"})
            st.caption("Correct, Find, Rely and Use come from the category "
                       "windows, Answer correctness and trust from the "
                       "ratings after each answer, all 1 to 5 and shown "
                       "as mean ± standard deviation. Only "
                       "participants who answered the question about kinds "
                       "of video are counted.")

        st.markdown("##### 2 · Trust in AI in general, against trust in "
                    "these answers")
        st.caption("A mean trust of 3.5 means little on its own. Against a "
                   "participant's general trust in AI assistants it says "
                   "whether this system was trusted more or less than AI "
                   "usually is.")
        if "ai_trust" not in bg or bg["ai_trust"].dropna().empty:
            need("No answers to the general trust question yet.")
        else:
            base = bg[["participant", "ai_trust"]].copy()
            base["general"] = pd.to_numeric(
                base["ai_trust"].astype(str).str.extract(r"^(\d)")[0],
                errors="coerce")
            base = base.merge(people[["participant", "mean_trust"]],
                              on="participant", how="left")
            base["difference"] = base["mean_trust"] - base["general"]
            st.dataframe(
                base[["participant", "general", "mean_trust", "difference"]],
                width="stretch", hide_index=True, column_config={
                    "general": st.column_config.NumberColumn(
                        "Trust in AI in general", format="%d",
                        help=texts.get("ai_trust", "")),
                    "mean_trust": st.column_config.NumberColumn(
                        "Mean trust in the answers", format="%.2f",
                        help="The trust rating after each answer, 1 to 5, "
                             "averaged per participant."),
                    "difference": st.column_config.NumberColumn(
                        "Difference", format="%+.2f",
                        help="Positive: the answers were trusted more than "
                             "AI in general.")})
            both = base.dropna(subset=["general", "mean_trust"])
            if len(both):
                st.caption(f"Over {len(both)} participant(s) the answers "
                           f"were trusted {msd(both['difference'], signed=True)} "
                           "points against general trust in AI (mean ± "
                           "standard deviation). Both are 1 to 5.")


@st.fragment(run_every="5s")
def dashboard():
    answers = read("SELECT * FROM v_answers ORDER BY asked_at DESC")
    people = read("SELECT * FROM v_participants")

    st.markdown(
        f"""
        <div class="dash-head">
          <h1>Study data</h1>
          <span>{st.session_state.get("dataset") or "Main study"} ·
                {current_db()} · refreshed {datetime.now().strftime('%H:%M:%S')} ·
                updates every 5 seconds</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if answers.empty:
        st.markdown(
            '<div class="empty-note">Nothing recorded yet. This page fills '
            'itself in as a session runs, so it can be left open.</div>',
            unsafe_allow_html=True,
        )
        return

    # ── Where the study stands ───────────────────────────────────
    rated = answers["correctness"].notna().sum()
    n_people = len(people)
    failed = int(answers["error"].notna().sum()) if "error" in answers else 0

    c = st.columns(6)
    c[0].metric("Participants", f"{n_people} of {TARGET_PARTICIPANTS}")
    c[1].metric("Answers", len(answers))
    c[2].metric("Rated", f"{rated} of {len(answers)}")
    for col, (key, name) in zip(c[3:], (("correctness", "Correctness"),
                                        ("trust", "Trust"),
                                        ("helpfulness", "Helpfulness"))):
        col.metric(name, msd(answers[key]) if rated else "—",
                   help="Mean ± standard deviation over every rated "
                        "answer, 1 to 5.")

    st.progress(min(1.0, n_people / TARGET_PARTICIPANTS),
                text=f"{n_people} of {TARGET_PARTICIPANTS} participants")

    # A failed question is not an abstention and not an answer. It is the
    # one thing on this page that means something went wrong rather than
    # something was measured, so it is called out rather than averaged in.
    if failed:
        st.error(f"{failed} question(s) failed and produced no answer. "
                 f"Look for a filled `error` column in the table below.")

    unrated = len(answers) - rated
    unfinished = (people["finished"] == "no").sum() if not people.empty else 0
    notes = []
    if unrated:
        notes.append(f"{unrated} answer(s) not rated")
    if unfinished:
        notes.append(f"{unfinished} session(s) never marked finished")
    if notes:
        st.warning(" · ".join(notes))

    st.divider()

    # ── The three ratings ────────────────────────────────────────
    left, right = st.columns([3, 2])
    with left:
        st.subheader("How the answers were rated")
        if rated:
            r1, r2, r3 = st.columns(3)
            with r1:
                bar(answers["correctness"], "Correctness")
            with r2:
                bar(answers["trust"], "Trust")
            with r3:
                bar(answers["helpfulness"], "Helpfulness")
            gap = answers["correctness"].mean() - answers["trust"].mean()
            st.caption(
                f"Correctness minus trust: **{gap:+.2f}**. A positive number "
                "means participants judged answers right more often than they "
                "trusted them, which is the interesting direction."
            )
        else:
            st.caption("No ratings yet.")

    with right:
        st.subheader("Response time")
        if "seconds" in answers:
            secs = answers["seconds"].dropna()
            if len(secs):
                t0, t1, t2, t3 = st.columns(4)
                t0.metric("Mean ± SD", f"{msd(secs, '.1f')}s")
                t1.metric("Median", f"{secs.median():.1f}s")
                t2.metric("95th", f"{secs.quantile(0.95):.1f}s")
                t3.metric("Slowest", f"{secs.max():.1f}s")
                st.line_chart(
                    answers.sort_values("asked_at")[["seconds"]]
                    .reset_index(drop=True),
                    height=150, color=ACCENT,
                )

    st.divider()

    # ── Per category, which is the comparison the thesis makes ───
    st.subheader("By video category")
    if answers.empty:
        st.caption("No answers yet.")
    else:
        # Built here rather than read from v_by_category, which has means
        # only and no spread.
        g = answers.groupby("category")
        by_cat = pd.DataFrame({
            "answers": g.size(),
            "Correctness": g["correctness"].apply(msd),
            "Trust": g["trust"].apply(msd),
            "Helpfulness": g["helpfulness"].apply(msd),
            "abstained": g["abstained"].apply(
                lambda v: round(100 * (v == "yes").mean())),
            "frames": g["frames_shown"].apply(
                lambda v: pd.to_numeric(v, errors="coerce").mean()),
            "seconds": g["seconds"].apply(lambda v: msd(v, ".1f")),
        }).reset_index()
        st.dataframe(by_cat, width="stretch", hide_index=True, column_config={
            "category": "Category", "answers": "Answers",
            "abstained": st.column_config.NumberColumn("Abstained %",
                                                       format="%d"),
            "frames": st.column_config.NumberColumn("Frames shown",
                                                    format="%.2f"),
            "seconds": "Seconds"})
        st.caption("Ratings are mean ± standard deviation, 1 to 5.")
        seen = " ".join(str(x) for x in by_cat["category"].tolist())
        missing = [c for c in CATEGORIES if c.lower() not in seen.lower()]
        if missing:
            st.caption("Not seen by anyone yet: **" + ", ".join(missing) + "**")
        pick = st.radio("Rating to plot", ["Correctness", "Trust",
                                           "Helpfulness"],
                        horizontal=True, key="cat_spread_pick")
        g1, g2 = st.columns(2, gap="large")
        with g1:
            mean_sd_chart(answers, pick.lower(), "category", [1, 5], base=1,
                          order=CATEGORIES,
                          title=f"{pick}: average ± standard deviation")
        with g2:
            share_chart(answers, pick.lower(), "category", RATING_LEVELS,
                        RATING_LABELS, AGREE_COLOURS,
                        order=CATEGORIES,
                        title=f"{pick}: how many gave each rating")
        st.caption("Left: the bar runs to the average rating and the thin "
                   "line shows the usual spread, one standard deviation "
                   "either side; the numbers are in each row's name. Right: "
                   "the share of answers that gave each rating, 1 (red) to "
                   "5 (blue). Red and blue blocks in the same row mean "
                   "people disagreed.")

    st.divider()
    category_feedback_section(answers)
    st.divider()

    # ── Abstention, the behaviour B5 of the script is about ──────
    st.subheader("Abstention")
    abst = (answers["abstained"] == "yes")
    n_abst = int(abst.sum())
    a1, a2, a3 = st.columns(3)
    a1.metric("Refused to answer", f"{n_abst} of {len(answers)}")
    a2.metric("Helpfulness when refusing",
              msd(answers.loc[abst, "helpfulness"]),
              help="Mean ± standard deviation, 1 to 5.")
    a3.metric("Helpfulness when showing frames",
              msd(answers.loc[~abst, "helpfulness"]),
              help="Mean ± standard deviation, 1 to 5.")
    st.caption(
        "A question the video cannot answer should still score well. A low "
        "score there means the refusal was worded badly, or was wrong."
    )

    # ── Were the frames the right ones ───────────────────────────
    st.subheader("Were the retrieved frames right?")
    if "frames_right" in answers:
        asked = answers["frames_right"].dropna()
        if len(asked):
            counts = asked.value_counts()
            f1, f2, f3 = st.columns(3)
            for col, label in ((f1, "Yes"), (f2, "Partly correct"), (f3, "No")):
                n = int(counts.get(label, 0))
                col.metric(label, f"{n}",
                           f"{100 * n / len(asked):.0f}%")
            st.caption(
                f"Asked on {len(asked)} of {len(answers)} answers. Counted "
                "rather than averaged, because the three answers are named "
                "states and a mean of \"partly correct\" would be a number "
                "nobody gave. Abstentions are excluded: there was no frame "
                "to judge, so a blank means not asked, not a failure."
            )
        else:
            st.caption("Not rated yet.")
        # Asked only when two or more frames were shown. A database the
        # app has not opened since the question was added has no column.
        if "duplicates" in answers:
            several = answers[pd.to_numeric(
                answers["frames_shown"], errors="coerce").fillna(0) >= 2]
            judged = several["duplicates"].dropna()
            if len(judged):
                n_dup = int((judged == "Yes").sum())
                st.markdown(
                    f"**Duplicates reported:** {n_dup} of {len(judged)} "
                    f"answers with two or more frames "
                    f"({100 * n_dup / len(judged):.0f}%)")
            st.caption(
                "\"Are any of the frames duplicates?\" is asked only when "
                "two or more frames were shown, since one frame cannot "
                "duplicate itself. Answers rated before the question "
                "existed are blank and not counted."
                + ("" if len(judged) else " None judged yet."))
    else:
        st.caption("This database predates the question.")

    # ── The closing questionnaire ────────────────────────────────
    st.subheader("Closing questionnaire")
    post = read("SELECT * FROM v_post_study")
    if post.empty:
        st.caption("No one has reached it yet.")
    else:
        def col(name):
            # A database the app has not reopened since a column was added
            # has an older view without it.
            return (pd.to_numeric(post[name], errors="coerce").dropna()
                    if name in post else pd.Series(dtype=float))

        tlx, trust = col("raw_tlx"), col("trust_content")
        prag, hed, future = (col("ueq_pragmatic"), col("ueq_hedonic"),
                             col("bi_future"))
        q = st.columns(6)
        q[0].metric("Completed", f"{len(post)} of {n_people}")
        q[1].metric("Workload (Raw TLX)", msd(tlx, ".1f"),
                    help="Mean of mental demand, performance, effort and "
                         "frustration. Higher is more workload.")
        q[2].metric("UEQ-S pragmatic", msd(prag, signed=True),
                    help="Supportive, easy, efficient, clear. -3 to +3; the "
                         "handbook reads above +0.8 as positive and below "
                         "-0.8 as negative.")
        q[3].metric("UEQ-S hedonic", msd(hed, signed=True),
                    help="Exciting, interesting, inventive, leading edge. "
                         "-3 to +3, read the same way.")
        q[4].metric("Trust in the information", msd(trust, signed=True),
                    help="UEQ+ Trustworthiness of Content, -3 to +3.")
        q[5].metric("Would use it again", msd(future),
                    help="\"I would like to use this system in the "
                         "future.\" 1 strongly disagree to 5 strongly "
                         "agree, from the last page.")
        st.caption(
            "Workload is a Raw NASA-TLX with four of its six subscales, each "
            "0 to 100, where higher is more workload on all four (performance "
            "runs from Very successful to Not successful). The UEQ-S is eight "
            "pairs of opposite words, four pragmatic and four hedonic; trust "
            "is the UEQ+ scale Trustworthiness of Content, four pairs. Every "
            "pair is scored -3 to +3. Would use it again is one agreement "
            "statement on the page after the questionnaire. Every score is "
            "mean ± standard deviation over participants."
        )

        # Averages with their spread, and how the answers fall. On three
        # scales, so separate charts rather than one axis that would
        # flatten the -3 to +3 scores against 0 to 100.
        def long(pairs):
            frames = [pd.DataFrame({"score": name,
                                    "value": pd.to_numeric(post[key],
                                                           errors="coerce")})
                      for key, name in pairs if key in post]
            return (pd.concat(frames, ignore_index=True) if frames
                    else pd.DataFrame(columns=["score", "value"]))

        tlx_rows = [("tlx_mental", "Mental"), ("tlx_performance",
                    "Performance"), ("tlx_effort", "Effort"),
                    ("tlx_frustration", "Frustration"), ("raw_tlx", "Raw TLX")]
        ux_rows = [("ueq_pragmatic", "UEQ-S pragmatic"),
                   ("ueq_hedonic", "UEQ-S hedonic"),
                   ("trust_content", "Trust in the information")]
        s1, s2 = st.columns(2, gap="large")
        with s1:
            mean_sd_chart(long(tlx_rows), "value", "score", [0, 100], base=0,
                          order=[n for _, n in tlx_rows], fmt=".0f",
                          title="Workload: average ± SD, 0 to 100 "
                                "(higher is more work)")
            share_chart(long(tlx_rows), "value", "score", WORKLOAD_BANDS,
                        {b: b for b in WORKLOAD_BANDS}, WORKLOAD_COLOURS,
                        order=[n for _, n in tlx_rows], band=workload_band,
                        white=(3, 4),
                        title="Workload: how many people in each band")
        with s2:
            mean_sd_chart(long(ux_rows), "value", "score", [-3, 3], base=0,
                          order=[n for _, n in ux_rows], zones=True,
                          title="Experience and trust: average ± SD, "
                                "-3 to +3")
            st.caption("Shading as the UEQ handbook reads a score: red "
                       "below -0.8 is negative, grey between is neutral, "
                       "green above +0.8 is positive.")
            share_chart(long([("bi_future", "Would use it again")]),
                        "value", "score", RATING_LEVELS,
                        AGREE_LABELS, AGREE_COLOURS,
                        title="Would use it again: how many gave each "
                              "answer")
        st.caption("Bars run to the average and the thin line shows one "
                   "standard deviation either side; the numbers are in "
                   "each row's name. Coloured bars show how the answers "
                   "fall: two large blocks at opposite ends mean people "
                   "split, not that they were lukewarm.")

        # Everything each person actually chose, not just what it averages
        # to: a workload of 40 made of low effort and high frustration is a
        # different finding from one made of the reverse.
        st.markdown("**Every answer, participant by participant**")
        labels = [
            ("tlx_mental", "Mental"), ("tlx_performance", "Performance"),
            ("tlx_effort", "Effort"), ("tlx_frustration", "Frustration"),
            ("raw_tlx", "Raw TLX"),
            ("ueq_01", "Supportive"), ("ueq_02", "Easy"),
            ("ueq_03", "Efficient"), ("ueq_04", "Clear"),
            ("ueq_05", "Exciting"), ("ueq_06", "Interesting"),
            ("ueq_07", "Inventive"), ("ueq_08", "Leading edge"),
            ("ueq_pragmatic", "Pragmatic"), ("ueq_hedonic", "Hedonic"),
            ("trust_useful", "Useful"), ("trust_plausible", "Plausible"),
            ("trust_trustworthy", "Trustworthy"),
            ("trust_accurate", "Accurate"), ("trust_content", "Trust"),
            ("bi_future", "Use again"),
        ]
        cols = [c for c, _ in labels if c in post]
        if cols:
            table = post[["participant"] + cols].copy()
            table.columns = ["participant"] + [
                name for key, name in labels if key in post]
            st.dataframe(table, width="stretch", hide_index=True)
            st.caption(
                "TLX columns are 0 to 100. The word pair columns are the "
                "raw positions, 1 to 7, with the negative word at 1; "
                "Pragmatic, Hedonic and Trust are those positions minus "
                "four, averaged. Use again is 1 to 5."
            )
        # The one TLX line whose good end is on the left. A reversed scale is
        # a known source of misread answers (Taylor 2026), so a performance
        # answer that contradicts the participant's own ratings of the
        # answers is flagged: answers rated well but performance marked
        # near "Not successful", or the reverse. Flagged, not changed; the
        # thesis reports how many.
        if "tlx_performance" in post and not answers.empty:
            own = (answers.groupby("participant")[["correctness",
                                                    "helpfulness"]]
                   .mean().mean(axis=1))
            chk = post[["participant"]].copy()
            chk["performance"] = pd.to_numeric(post["tlx_performance"],
                                               errors="coerce")
            chk["rating"] = chk["participant"].map(own)
            odd = chk[((chk["rating"] >= 4) & (chk["performance"] >= 70))
                      | ((chk["rating"] <= 2) & (chk["performance"] <= 30))]
            if len(odd):
                st.warning(
                    "Possibly reversed success answer: " + "; ".join(
                        f"**{r.participant}** rated the answers "
                        f"{r.rating:.1f} of 5 on average but marked success "
                        f"at {r.performance:.0f} of 100, where 0 is Very "
                        f"successful" for r in odd.itertuples())
                    + ". Do not change it; report it.")
            else:
                st.caption("No success answer contradicts the participant's "
                           "own ratings (checked: answers rated 4 or more "
                           "with success at 70 or more, or rated 2 or less "
                           "with success at 30 or less).")
        if "final_comments" in post:
            notes = post[["participant", "final_comments"]].copy()
            notes = notes[notes["final_comments"].fillna("").str.strip()
                          != ""]
            st.markdown(f"**Final questions and observations** "
                        f"({len(notes)})")
            if len(notes):
                st.dataframe(notes, width="stretch", hide_index=True,
                             column_config={"participant": "Participant",
                                            "final_comments": "Comment"})
            else:
                st.caption("None yet. The box is optional.")

    st.divider()

    # ── Who took part ────────────────────────────────────────────
    participants_section(people, answers)
    st.divider()

    # ── Every answer, newest first ───────────────────────────────
    st.subheader("Answers, newest first")
    show = answers.copy()
    if "answer" in show:
        show["answer"] = show["answer"].fillna("").str.slice(0, 160)
    if "question" in show:
        show["question"] = show["question"].fillna("").str.replace(
            "\\n", " ", regex=False)
    cols = [c for c in ["asked_at", "participant", "category", "video",
                        "question", "answer", "abstained", "frames_shown",
                        "moments_played", "correctness", "trust",
                        "helpfulness", "frames_right", "duplicates",
                        "seconds",
                        "error"] if c in show]
    st.dataframe(show[cols], width="stretch", hide_index=True, height=420)

    st.caption(
        "Ratings are empty rather than zero when a participant did not rate "
        "an answer. Do not read a blank as a low score."
    )


# Outside the refreshing part of the page, so the choice holds between
# refreshes; the refreshing part reads it from the session.
st.radio("Showing", list(DATASETS), horizontal=True, key="dataset",
         help="The main study (P01 to P21) and the pilot study are kept in "
              "separate files and shown separately.")
dashboard()
