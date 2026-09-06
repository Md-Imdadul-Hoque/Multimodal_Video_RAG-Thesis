# Reading the study data

Everything a session records lives in two files under `study_logs/`, which is
git ignored and stays on university machines.

| file | what it is |
|---|---|
| `study.db` | SQLite. Five tables, five views. This is what the analysis reads. |
| `study_events.jsonl` | The same events as plain text, one JSON object per line. |

Two copies on purpose. The database is what you query; the text file is what
survives a database that will not open. `analyze_study.py` rebuilds the
database from the text file when the database is missing, so **a delete has to
touch both** or the deleted rows come back. `study_data.py` always does both.

---

## Three ways to look at it

### 1. Quickest — what is in there right now

```bash
venv/Scripts/python.exe study_data.py
```

Row counts per table. Add `--show` for every answer with its ratings, or
`--show P01` for one participant.

### 2. The tables the thesis needs

```bash
venv/Scripts/python.exe analyze_study.py
```

Prints the three ratings overall and per category, abstention behaviour,
playback usage, a per participant breakdown, and the background
questionnaire. It also writes:

- `study_logs/study_data.csv` — one row per answer, opens in Excel, R or SPSS
- `study_logs/study_data.xlsx` — one sheet per table, only when pandas is installed

Add `--exclude-dev` to drop your own testing sessions from the report.

### 3. Clicking around — DB Browser for SQLite

Install once from **https://sqlitebrowser.org** (Windows, the standard
installer). Then:

1. **Open Database** → `study_logs/study.db`
2. Go to the **Browse Data** tab
3. In the **Table** dropdown at the top left, switch from a table to a **view**
   — the entries beginning `v_`

Browse the views, not the tables. The tables store ids and JSON; the views
join them into something readable, with real participant codes and video
names instead of keys.

To run your own query, use the **Execute SQL** tab:

```sql
SELECT category, mean_correctness, mean_trust, answers
FROM v_by_category
ORDER BY mean_correctness DESC;
```

> **Close DB Browser before running a study session.** It holds a lock on the
> file, and a locked database is the one way to lose a participant's answers
> while they are sitting in front of you.

---

## What each view answers

| view | the question it answers |
|---|---|
| `v_answers` | What did each participant ask, what came back, how did they rate it? One row per question. **Start here.** |
| `v_by_category` | Does the system do better on lectures than on cooking? One row per genre. |
| `v_participants` | Who took part, and what did each of them think on average? One row per person. |
| `v_frames` | Which frames were shown as evidence, at what second, and did the participant play them? |
| `v_background` | The five intake questions, one row per person. |

### `v_answers`, column by column

| column | meaning |
|---|---|
| `asked_at` | when the question was asked, UTC |
| `participant` | participant code, never a name |
| `condition` | which study condition this session ran under |
| `category`, `video` | which video was open |
| `question` | what the participant typed or clicked |
| `answer` | the generated answer, stored in full |
| `abstained` | 1 when the system deliberately showed no frames |
| `frames_shown` | how many frames were offered as evidence |
| `moments_played` | how many times they clicked play on one |
| `correctness`, `trust`, `helpfulness` | the three ratings, 1 to 5, empty when not rated |
| `seconds` | how long the answer took |
| `model` | which model produced it |
| `query_id` | joins to `v_frames` |

Ratings are empty rather than zero when a participant did not rate an answer.
That distinction matters: **do not** treat a blank as a low score.

---

## Clearing test data

Always before a real session, so your own testing never reaches the results.

```bash
venv/Scripts/python.exe study_data.py --delete P01     # one participant
venv/Scripts/python.exe study_data.py --reset --yes    # everything
```

Both write a timestamped copy into `study_logs/backups/` first, and both
touch the database and the text mirror, so nothing comes back.

`--reset` deletes the database file outright rather than emptying it, so
straight after a reset there is nothing for DB Browser to open. The app
rebuilds the tables and views the first time it writes anything, so just start
a session. To get the empty structure back without running the app:

```bash
venv/Scripts/python.exe -c "from utils import study_db; study_db.connect().close()"
```

To take a backup without changing anything:

```bash
venv/Scripts/python.exe study_data.py --backup
```

---

## Checking the database is sound

If a session ever ends badly, or before a study day:

```bash
venv/Scripts/python.exe -c "import sqlite3; c=sqlite3.connect('study_logs/study.db'); print(c.execute('PRAGMA integrity_check').fetchone()[0]); print(c.execute('PRAGMA foreign_key_check').fetchall() or 'foreign keys clean')"
```

`ok` and `foreign keys clean` means the file is fine. Anything else, restore
the newest file from `study_logs/backups/`.

Schema version lives in `PRAGMA user_version` and is currently **2**. The app
migrates an older file forward on startup, so an old backup can be restored
without editing anything.
