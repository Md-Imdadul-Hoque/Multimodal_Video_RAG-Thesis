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
        tlx = post["raw_tlx"].dropna()
        trust = post["trust_index"].dropna()
        appeal = post["appeal_index"].dropna()
        q1, q2, q3, q4 = st.columns(4)
        q1.metric("Completed", f"{len(post)} of {n_people}")
        q2.metric("Workload (Raw TLX)", f"{tlx.mean():.1f} of 100"
                  if len(tlx) else "—",
                  help="Mean of mental demand, performance, effort and "
                       "frustration. Higher is more workload.")
        q3.metric("Trust", f"{trust.mean():+.2f}" if len(trust) else "—",
                  help="Three pairs: useful, trustworthy, accurate. -3 to +3.")
        q4.metric("Appeal", f"{appeal.mean():+.2f}" if len(appeal) else "—",
                  help="Two pairs: exciting, inventive. -3 to +3.")
        st.caption(
            "Workload is a Raw NASA-TLX with four of its six subscales, each "
            "0 to 100, where higher is more workload on all four (performance "
            "runs from Good to Poor). Trust is three pairs of opposite "
            "words taken from the UEQ+ scale Trustworthiness of Content, "
            "appeal two from the UEQ-S; each pair is scored -3 to +3."
        )

        # Everything each person actually chose, not just what it averages
        # to: a workload of 40 made of low effort and high frustration is a
        # different finding from one made of the reverse.
        st.markdown("**Every answer, participant by participant**")
        labels = [
            ("tlx_mental", "Mental"), ("tlx_performance", "Performance"),
            ("tlx_effort", "Effort"), ("tlx_frustration", "Frustration"),
            ("raw_tlx", "Raw TLX"),
            ("trust_useful", "Useful"), ("trust_trustworthy", "Trustworthy"),
            ("trust_accurate", "Accurate"), ("trust_index", "Trust"),
            ("appeal_exciting", "Exciting"), ("appeal_inventive", "Inventive"),
            ("appeal_index", "Appeal"),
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
                "and Appeal are those positions minus four, averaged."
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
