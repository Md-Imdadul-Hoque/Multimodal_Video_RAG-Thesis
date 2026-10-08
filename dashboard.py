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
from datetime import datetime

import altair as alt
import pandas as pd
import streamlit as st
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

DB = os.path.join("study_logs", "study.db")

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

# The three statements of the window a participant answers when leaving a
# category, in the order asked, with the short name used on this page.
CAT_STATEMENTS = [
    ("cat_correct", "Correct",
     "The answers I got about these videos were correct."),
    ("cat_find", "Find",
     "The frames shown took me to the right part of the video."),
    ("cat_rely", "Rely",
     "For videos like these, I would ask the system instead of watching "
     "the whole video."),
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
    if not os.path.exists(DB):
        return pd.DataFrame()
    conn = sqlite3.connect(DB, timeout=5)
    try:
        conn.execute("PRAGMA query_only = ON")
        return pd.read_sql_query(sql, conn, params=params)
    except Exception:
        return pd.DataFrame()
    finally:
        conn.close()


def bar(series: pd.Series, title: str):
    """A 1 to 5 distribution, with the empty ratings shown as empty."""
    counts = series.dropna().astype(int).value_counts()
    frame = pd.DataFrame(
        {"answers": [int(counts.get(i, 0)) for i in range(1, 6)]},
        index=[str(i) for i in range(1, 6)],
    )
    st.caption(title)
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


def rho_text(rho, p, n, what):
    if rho is None:
        return f"{what}: not enough data yet."
    p_txt = "p < 0.01" if p < 0.01 else f"p = {p:.2f}"
    return f"{what}: Spearman's rho **{rho:+.2f}** over {n} ({p_txt})."


def likert_chart(fb: pd.DataFrame, key: str, title: str):
    """One statement as diverging stacked bars, one bar per category.

    Disagreement runs left of zero and agreement right, with "neither"
    split across the middle, so how far a bar leans is how far that
    category's participants lean (Heiberger and Robbins 2014). Percent of
    the participants who rated the category, which is named with its n.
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
            rows.append({"category": f"{cat} (n={n})", "level": AGREE_LABELS[k],
                         "start": start, "end": start + pct[k],
                         "percent": round(pct[k]), "median": float(vals.median()),
                         "agree": pct[4] + pct[5]})
            start += pct[k]
    if not rows:
        st.caption(f"{title}: no ratings yet.")
        return
    df = pd.DataFrame(rows)
    order = (df.drop_duplicates("category").sort_values("agree",
             ascending=False)["category"].tolist())
    bars = alt.Chart(df).mark_bar(height=16).encode(
        x=alt.X("start:Q", scale=alt.Scale(domain=[-100, 100]),
                axis=alt.Axis(title="← disagree   per cent of participants"
                              "   agree →", format="d",
                              labelExpr="abs(datum.value)")),
        x2="end:Q",
        y=alt.Y("category:N", sort=order, title=None,
                axis=alt.Axis(labelLimit=260, labelOverlap=False,
                              labelFontSize=11)),
        color=alt.Color("level:N", title=None,
                        scale=alt.Scale(domain=list(AGREE_LABELS.values()),
                                        range=AGREE_COLOURS),
                        legend=None),
        tooltip=["category", "level", alt.Tooltip("percent:Q", title="%"),
                 alt.Tooltip("median:Q", title="median")],
    )
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(
        color="#526B8C").encode(x="x:Q")
    st.markdown(f"**{title}**")
    st.altair_chart((bars + zero).properties(
        height=30 * len(order) + 20), width="stretch")


def category_feedback_section(answers: pd.DataFrame):
    """The window asked when a participant leaves a category, analysed.

    Follows the plan in the category feedback design note: the categories
    compared (RQ1), on-screen text against Correct and Find (RQ1), Find
    against the moments actually played and Rely against per-answer trust
    (RQ3), order effects, short visits, and the comments.
    """
    st.subheader("Category feedback (asked when leaving a category)")
    fb = read("SELECT * FROM v_category_feedback")
    if fb.empty:
        st.caption("No category feedback yet. It fills in when a participant "
                   "leaves a category they asked questions in.")
        return
    for key, _, _ in CAT_STATEMENTS:
        fb[key] = pd.to_numeric(fb[key], errors="coerce")

    # ── Where it stands ──────────────────────────────────────────
    seen = fb["category"].nunique()
    m = st.columns(6)
    m[0].metric("Windows answered", len(fb))
    m[1].metric("Participants", fb["participant"].nunique())
    m[2].metric("Categories covered", f"{seen} of {len(CATEGORIES)}")
    for i, (key, short, text) in enumerate(CAT_STATEMENTS, start=3):
        m[i].metric(short, f"{fb[key].mean():.2f}" if fb[key].notna().any()
                    else "—", help=f"{text} 1 strongly disagree to 5 "
                                   f"strongly agree. Mean over all windows.")

    with st.expander("How to read this section, and why it is built this way"):
        st.markdown(
            "- Each statement is one five point agreement item, which is "
            "ordinal. So every category is shown as its **whole "
            "distribution**, with the **median** next to the mean "
            "(Sullivan and Artino 2013). Means of such items are still "
            "reported, as is common and defensible (Norman 2010).\n"
            "- The charts are **diverging stacked bars** centred on "
            "\"neither\": disagreement extends left, agreement right "
            "(Heiberger and Robbins 2014). Categories are sorted by how "
            "many agree.\n"
            "- With 21 participants each rating three of seven categories, "
            "every category gets **about nine ratings**. Differences "
            "between categories are descriptive. Associations use "
            "**Spearman's rho**, which suits ordinal ratings and small n, "
            "and are read as tendencies, not tests.\n"
            "- A category a participant came back to and asked more about "
            "was asked again; the later answers replaced the earlier ones "
            "in the database (the event log keeps both).")

    # ── RQ1: the categories compared ─────────────────────────────
    st.markdown("##### 1 · The categories compared")
    # One legend for the three charts, rather than one each cut short.
    st.markdown(
        '<div style="display:flex;gap:18px;flex-wrap:wrap;font-size:13px;'
        'color:#2C4B6E;margin:2px 0 8px;">' + "".join(
            f'<span><span style="display:inline-block;width:12px;height:12px;'
            f'border-radius:2px;background:{colour};margin-right:6px;'
            f'vertical-align:-1px;"></span>{label}</span>'
            for label, colour in zip(AGREE_LABELS.values(), AGREE_COLOURS))
        + '</div>', unsafe_allow_html=True)
    c = st.columns(3)
    for col, (key, short, text) in zip(c, CAT_STATEMENTS):
        with col:
            likert_chart(fb, key, f"{short}: {text}")

    # The participants' judgement of a category next to the ratings they
    # gave its single answers, and the corpus measure of on-screen text.
    per = fb.groupby("category").agg(
        participants=("participant", "nunique"),
        correct=("cat_correct", "mean"), correct_md=("cat_correct", "median"),
        find=("cat_find", "mean"), find_md=("cat_find", "median"),
        rely=("cat_rely", "mean"), rely_md=("cat_rely", "median"),
    ).reset_index()
    ans = answers.copy()
    ans["played"] = pd.to_numeric(ans.get("moments_played"),
                                  errors="coerce").fillna(0) > 0
    ans["frames_yes"] = ans["frames_right"].map(
        {"Yes": 1.0, "Partly correct": 0.0, "No": 0.0})
    per_ans = ans.groupby("category").agg(
        answers=("question", "size"),
        answer_correctness=("correctness", "mean"),
        answer_trust=("trust", "mean"),
        frames_right_yes=("frames_yes", "mean"),
        played_share=("played", "mean"),
    ).reset_index()
    per_ans["frames_right_yes"] *= 100
    per_ans["played_share"] *= 100
    table = (per.merge(per_ans, on="category", how="left")
             .merge(corpus_text_share(), on="category", how="left"))
    table["correct_gap"] = table["correct"] - table["answer_correctness"]
    table["rely_gap"] = table["rely"] - table["answer_trust"]
    table = table.sort_values("screen_words", ascending=False)
    st.dataframe(
        table[["category", "participants", "screen_words", "speech_wpm",
               "correct",
               "correct_md", "answer_correctness", "correct_gap", "find",
               "find_md", "frames_right_yes", "played_share", "rely",
               "rely_md", "answer_trust", "rely_gap", "answers"]],
        width="stretch", hide_index=True,
        column_config={
            "category": "Category",
            "participants": st.column_config.NumberColumn("n"),
            "screen_words": st.column_config.NumberColumn(
                "Words on screen", format="%.1f",
                help="Mean OCR words per key frame, from the corpus. The "
                     "on-screen side of RQ1."),
            "speech_wpm": st.column_config.NumberColumn(
                "Words spoken / min", format="%.0f",
                help="Transcript words per minute, from the corpus. The "
                     "spoken side of RQ1."),
            "correct": st.column_config.NumberColumn("Correct", format="%.2f"),
            "correct_md": st.column_config.NumberColumn("md", format="%.1f"),
            "answer_correctness": st.column_config.NumberColumn(
                "Per-answer correctness", format="%.2f"),
            "correct_gap": st.column_config.NumberColumn(
                "Gap", format="%+.2f",
                help="Category Correct minus the mean correctness the same "
                     "category's answers got. Positive: the category is "
                     "remembered better than its answers were rated."),
            "find": st.column_config.NumberColumn("Find", format="%.2f"),
            "find_md": st.column_config.NumberColumn("md", format="%.1f"),
            "frames_right_yes": st.column_config.NumberColumn(
                "Frame right: yes %", format="%.0f"),
            "played_share": st.column_config.NumberColumn(
                "Answers with a moment played %", format="%.0f"),
            "rely": st.column_config.NumberColumn("Rely", format="%.2f"),
            "rely_md": st.column_config.NumberColumn("md", format="%.1f"),
            "answer_trust": st.column_config.NumberColumn(
                "Per-answer trust", format="%.2f"),
            "rely_gap": st.column_config.NumberColumn(
                "Gap", format="%+.2f",
                help="Category Rely minus the mean trust given to the "
                     "category's single answers."),
            "answers": st.column_config.NumberColumn("Answers"),
        })
    st.caption("Sorted from the most text on screen to the least. All "
               "ratings are 1 to 5; md is the median.")

    # ── RQ1: on-screen text against Correct and Find ─────────────
    st.markdown("##### 2 · Does the amount of on-screen text matter? (RQ1)")
    long = table.melt(id_vars=["category", "screen_words"],
                      value_vars=["correct", "find"],
                      var_name="statement", value_name="mean").dropna()
    if long.empty:
        st.caption("Not enough data yet.")
    else:
        long["statement"] = long["statement"].str.capitalize()
        pts = alt.Chart(long).mark_circle(size=110).encode(
            x=alt.X("screen_words:Q", title="Words on screen per key frame "
                    "(category mean)", scale=alt.Scale(zero=False)),
            y=alt.Y("mean:Q", title="Mean rating (1 to 5)",
                    scale=alt.Scale(domain=[1, 5])),
            color=alt.Color("statement:N", title=None,
                            scale=alt.Scale(range=["#2563EB", "#0F9D73"])),
            tooltip=["category", "statement", alt.Tooltip("mean:Q", format=".2f"),
                     alt.Tooltip("screen_words:Q", format=".1f")])
        # Named once per category, beside its Correct point, with a thin
        # line to its Find point, so the two read as a pair.
        pairs = alt.Chart(long).mark_line(color="#CBD9EA").encode(
            x="screen_words:Q", y="mean:Q", detail="category:N")
        labels = pts.mark_text(align="left", dx=9, fontSize=10,
                               color="#526B8C").encode(
            text="category:N").transform_filter(
            alt.datum.statement == "Correct")
        left, right = st.columns([3, 2])
        with left:
            st.altair_chart((pairs + pts + labels).properties(height=300),
                            width="stretch")
        with right:
            n = table["correct"].notna().sum()
            for key, short in (("correct", "Correct"), ("find", "Find")):
                rho, p = spearman(table["screen_words"], table[key])
                st.markdown("- " + rho_text(rho, p, f"{n} categories",
                                            f"Words on screen and {short}"))
            for key, short in (("correct", "Correct"), ("find", "Find")):
                rho, p = spearman(table["speech_wpm"], table[key])
                st.markdown("- " + rho_text(rho, p, f"{n} categories",
                                            f"Words spoken and {short}"))
            st.caption("A positive rho with words on screen means categories "
                       "with more text were judged better; with words spoken, "
                       "that more speech helped. Over at most seven category "
                       "means this is a tendency to report, not a test to "
                       "pass.")

    # ── RQ3: Find against playback, Rely against trust ───────────
    st.markdown("##### 3 · Do the ratings match what people did? (RQ3)")
    pc = ans.groupby(["participant", "category"]).agg(
        played_share=("played", "mean"), trust=("trust", "mean"),
        answers=("question", "size")).reset_index()
    pc["played_share"] *= 100
    pair = fb.merge(pc, on=["participant", "category"], how="left")
    left, right = st.columns(2)
    with left:
        st.markdown("**Find against moments actually played**")
        rho, p = spearman(pair["cat_find"], pair["played_share"])
        st.markdown(rho_text(rho, p, f"{pair['cat_find'].notna().sum()} "
                             "windows", "Find and share of answers played"))
        if pair["played_share"].notna().any():
            st.altair_chart(alt.Chart(pair.dropna(subset=["cat_find"])).mark_circle(
                size=70, opacity=0.6, color="#2563EB").encode(
                x=alt.X("cat_find:Q", title="Find (1 to 5)",
                        scale=alt.Scale(domain=[0.5, 5.5])),
                y=alt.Y("played_share:Q", title="Answers with a moment "
                        "played (%)", scale=alt.Scale(domain=[0, 100])),
                tooltip=["participant", "category", "cat_find",
                         alt.Tooltip("played_share:Q", format=".0f")]
            ).properties(height=240), width="stretch")
        st.caption("One point per participant and category. Saying the "
                   "frames led to the right part, and then not playing "
                   "them, is a judgement made from the picture alone.")
    with right:
        st.markdown("**Rely against per-answer trust**")
        rho, p = spearman(pair["cat_rely"], pair["trust"])
        st.markdown(rho_text(rho, p, f"{pair['cat_rely'].notna().sum()} "
                             "windows", "Rely and mean trust"))
        if pair["trust"].notna().any():
            st.altair_chart(alt.Chart(pair.dropna(subset=["cat_rely"])).mark_circle(
                size=70, opacity=0.6, color="#0F9D73").encode(
                x=alt.X("trust:Q", title="Mean trust in the answers (1 to 5)",
                        scale=alt.Scale(domain=[0.5, 5.5])),
                y=alt.Y("cat_rely:Q", title="Rely (1 to 5)",
                        scale=alt.Scale(domain=[0.5, 5.5])),
                tooltip=["participant", "category", "cat_rely",
                         alt.Tooltip("trust:Q", format=".2f")]
            ).properties(height=240), width="stretch")
        odd = pair[(pair["trust"] >= 4) & (pair["cat_rely"] <= 2)]
        st.caption(
            f"{len(odd)} window(s) where answers were trusted (mean 4 or "
            f"more) but the participant would not rely on the system for "
            f"that kind of video (2 or less). Those are worth a look in "
            f"the comments." if len(odd) else
            "No window yet where answers were trusted but the participant "
            "would not rely on the system for that kind of video.")

    # ── Order and short visits ───────────────────────────────────
    st.markdown("##### 4 · Order effects and short visits")
    left, right = st.columns([3, 2])
    with left:
        fb["position_label"] = fb["position"].apply(
            lambda x: f"{int(x)}{'st' if x == 1 else 'nd' if x == 2 else 'rd' if x == 3 else 'th'}"
            if pd.notna(x) else "?")
        order = fb.groupby("position_label").agg(
            windows=("category", "size"), Correct=("cat_correct", "mean"),
            Find=("cat_find", "mean"), Rely=("cat_rely", "mean")
        ).reset_index().rename(columns={"position_label": "position"})
        st.dataframe(order, width="stretch", hide_index=True,
                     column_config={k: st.column_config.NumberColumn(
                         format="%.2f") for k in ("Correct", "Find", "Rely")})
        st.caption("The counterbalancing puts every category first, second "
                   "and third equally often, so the rows should look alike. "
                   "A drift down the table suggests fatigue; up, learning.")
    with right:
        short = fb[fb["n_answers"] < SHORT_VISIT]
        st.metric(f"Windows based on fewer than {SHORT_VISIT} answers",
                  f"{len(short)} of {len(fb)}")
        if len(short):
            st.dataframe(short[["participant", "category", "n_answers"]],
                         width="stretch", hide_index=True)
        st.caption("Kept, not dropped: they are real judgements, but on "
                   "little evidence, so report results with and without "
                   "them.")

    # ── Comments ─────────────────────────────────────────────────
    st.markdown("##### 5 · Comments")
    texts = fb.copy()
    for col in ("cat_positive", "cat_negative"):
        texts[col] = texts[col].fillna("").astype(str).str.strip()
    have = texts[(texts["cat_positive"] != "") | (texts["cat_negative"] != "")]
    if have.empty:
        st.caption("No comments yet. Both boxes are optional.")
    else:
        for cat, grp in have.groupby("category"):
            pos = grp[grp["cat_positive"] != ""]
            neg = grp[grp["cat_negative"] != ""]
            with st.expander(f"{cat} · {len(pos)} worked well · {len(neg)} "
                             f"to improve"):
                a, b = st.columns(2)
                with a:
                    st.markdown("**What worked well**")
                    for _, r in pos.iterrows():
                        st.markdown(f"- {r['cat_positive']} "
                                    f"<span style='color:#5B7699'>"
                                    f"({r['participant']})</span>",
                                    unsafe_allow_html=True)
                with b:
                    st.markdown("**What did not, or should improve**")
                    for _, r in neg.iterrows():
                        st.markdown(f"- {r['cat_negative']} "
                                    f"<span style='color:#5B7699'>"
                                    f"({r['participant']})</span>",
                                    unsafe_allow_html=True)


@st.fragment(run_every="5s")
def dashboard():
    answers = read("SELECT * FROM v_answers ORDER BY asked_at DESC")
    people = read("SELECT * FROM v_participants")

    st.markdown(
        f"""
        <div class="dash-head">
          <h1>Study data</h1>
          <span>{DB} · refreshed {datetime.now().strftime('%H:%M:%S')} ·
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
    c[3].metric("Correctness", f"{answers['correctness'].mean():.2f}"
                if rated else "—")
    c[4].metric("Trust", f"{answers['trust'].mean():.2f}" if rated else "—")
    c[5].metric("Helpfulness", f"{answers['helpfulness'].mean():.2f}"
                if rated else "—")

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
                t1, t2, t3 = st.columns(3)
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
    by_cat = read("SELECT * FROM v_by_category")
    if by_cat.empty:
        st.caption("No answers yet.")
    else:
        st.dataframe(by_cat, width="stretch", hide_index=True)
        seen = " ".join(str(x) for x in by_cat["category"].tolist())
        missing = [c for c in CATEGORIES if c.lower() not in seen.lower()]
        if missing:
            st.caption("Not seen by anyone yet: **" + ", ".join(missing) + "**")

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
              f"{answers.loc[abst, 'helpfulness'].mean():.2f}"
              if answers.loc[abst, "helpfulness"].notna().any() else "—")
    a3.metric("Helpfulness when showing frames",
              f"{answers.loc[~abst, 'helpfulness'].mean():.2f}"
              if answers.loc[~abst, "helpfulness"].notna().any() else "—")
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
    else:
        st.caption("This database predates the question.")

    # ── The closing questionnaire ────────────────────────────────
    st.subheader("Closing questionnaire")
    post = read("SELECT * FROM v_post_study")
    if post.empty:
        st.caption("No one has reached it yet.")
    else:
        tlx = post["raw_tlx"].dropna()
        trust = post["trust_content"].dropna()
        q1, q2, q3 = st.columns(3)
        q1.metric("Completed", f"{len(post)} of {n_people}")
        q2.metric("Workload (Raw TLX)", f"{tlx.mean():.1f} of 100"
                  if len(tlx) else "—",
                  help="Mean of mental demand, performance, effort and "
                       "frustration. Higher is more workload.")
        q3.metric("Trust in the information", f"{trust.mean():+.2f}"
                  if len(trust) else "—",
                  help="UEQ+ Trustworthiness of Content, -3 to +3.")
        st.caption(
            "Workload is a Raw NASA-TLX with four of its six subscales, each "
            "0 to 100, where higher is more workload on all four (performance "
            "runs from Very successful to Not successful). Trust is the UEQ+ "
            "scale Trustworthiness of Content: four pairs of opposite words, "
            "each scored -3 to +3."
        )

        # Everything each person actually chose, not just what it averages
        # to: a workload of 40 made of low effort and high frustration is a
        # different finding from one made of the reverse.
        st.markdown("**Every answer, participant by participant**")
        labels = [
            ("tlx_mental", "Mental"), ("tlx_performance", "Performance"),
            ("tlx_effort", "Effort"), ("tlx_frustration", "Frustration"),
            ("raw_tlx", "Raw TLX"),
            ("trust_useful", "Useful"), ("trust_plausible", "Plausible"),
            ("trust_trustworthy", "Trustworthy"),
            ("trust_accurate", "Accurate"), ("trust_content", "Trust"),
        ]
        cols = [c for c, _ in labels if c in post]
        if cols:
            table = post[["participant"] + cols].copy()
            table.columns = ["participant"] + [
                name for key, name in labels if key in post]
            st.dataframe(table, width="stretch", hide_index=True)
            st.caption(
                "TLX columns are 0 to 100. The word pair columns are the "
                "raw positions, 1 to 7, with the negative word at 1; Trust "
                "is those positions minus four, averaged."
            )

    st.divider()

    # ── Who took part ────────────────────────────────────────────
    st.subheader("Participants")
    if people.empty:
        st.caption("No one has completed the intake yet.")
    else:
        st.dataframe(people, width="stretch", hide_index=True)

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
                        "helpfulness", "frames_right", "seconds",
                        "error"] if c in show]
    st.dataframe(show[cols], width="stretch", hide_index=True, height=420)

    st.caption(
        "Ratings are empty rather than zero when a participant did not rate "
        "an answer. Do not read a blank as a low score."
    )


dashboard()
