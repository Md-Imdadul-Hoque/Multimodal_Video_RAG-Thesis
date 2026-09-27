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

import io
import os
import sqlite3
import sys
from datetime import datetime

import pandas as pd
import streamlit as st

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
        prag = post["ueq_pragmatic"].dropna()
        hedo = post["ueq_hedonic"].dropna()
        future = post["bi_future"].dropna()
        q1, q2, q3, q4 = st.columns(4)
        q1.metric("Completed", f"{len(post)} of {n_people}")
        q2.metric("UEQ-S pragmatic", f"{prag.mean():+.2f}" if len(prag)
                  else "—",
                  help="Does the system help get the task done. -3 to +3; "
                       "above +0.8 is a positive evaluation.")
        q3.metric("UEQ-S hedonic", f"{hedo.mean():+.2f}" if len(hedo)
                  else "—",
                  help="Is it engaging to use. -3 to +3; above +0.8 is a "
                       "positive evaluation.")
        q4.metric("Would use again", f"{future.mean():.2f} of 5"
                  if len(future) else "—")
        st.caption(
            "UEQ-S is eight pairs of opposite words (Schrepp, Hinderks and "
            "Thomaschewski 2017), each scored -3 to +3. Pragmatic quality "
            "is the first four pairs, hedonic the last four. The handbook "
            "reads a mean above +0.8 as positive and below -0.8 as "
            "negative. Would use again is one agreement item, 1 to 5."
        )

        # Everything each person actually chose, not just what it averages
        # to. Three tables rather than one of twenty columns: the ten
        # standard items, then the rest of the scales, then what people
        # wrote. Reading a mean of 85 without being able to see which item
        # someone scored a 2 on is how a usability score becomes a number
        # nobody can act on.
        st.markdown("**Every answer, participant by participant**")

        ueq_cols = [c for c in (f"ueq_{i:02d}" for i in range(1, 9))
                    if c in post]
        if ueq_cols:
            items = post[["participant"] + ueq_cols
                         + ["ueq_pragmatic", "ueq_hedonic",
                            "ueq_overall"]].copy()
            items.columns = (["participant"]
                             + [f"U{i}" for i in range(1, len(ueq_cols) + 1)]
                             + ["Pragmatic", "Hedonic", "Overall"])
            st.dataframe(items, width="stretch", hide_index=True)

            # The wording comes from the database rather than from a copy
            # of the list in app.py, so this cannot drift from what people
            # were actually asked.
            wording = read(
                "SELECT question_key, MIN(question_text) AS question_text, "
                "       MIN(id) AS ord "
                "FROM post_study_answers GROUP BY question_key ORDER BY ord"
            )
            if not wording.empty:
                said = dict(zip(wording["question_key"],
                                wording["question_text"]))
                with st.expander("What U1 to U8 say"):
                    for i, key in enumerate(ueq_cols, start=1):
                        st.markdown(f"**U{i}.** {said.get(key, key)}")
                    st.caption(
                        "U1 to U8 are the raw positions, 1 to 7, with the "
                        "negative word at 1. The three scores are those "
                        "positions minus four, averaged."
                    )

        labels = [
            ("bi_future", "Would use again"),
            ("usefulness", "Faster than now"),
            ("trust_frames", "Frames raised trust"),
        ]
        cols = [c for c, _ in labels if c in post]
        if cols:
            rest = post[["participant"] + cols].copy()
            rest.columns = ["participant"] + [
                name for key, name in labels if key in post]
            st.dataframe(rest, width="stretch", hide_index=True)
            st.caption(
                "The first four are 1 to 5, where 5 is strong agreement."
            )

        opens = [(c, n) for c, n in (("open_comments", "Comments"),)
                 if c in post]
        if opens:
            words = post[["participant"] + [c for c, _ in opens]].copy()
            words.columns = ["participant"] + [n for _, n in opens]
            written = words[
                words[[n for _, n in opens]]
                .fillna("").apply(lambda r: r.str.strip().any(), axis=1)
            ]
            if not written.empty:
                st.markdown("**In their own words**")
                st.dataframe(written, width="stretch", hide_index=True)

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
