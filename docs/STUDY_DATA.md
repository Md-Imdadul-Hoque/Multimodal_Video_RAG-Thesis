# Reading the study data

Everything a session records lives in two files under `study_logs/`, which is
git ignored and stays on university machines.

| file | what it is |
|---|---|
| `study.db` | SQLite. Seven tables, eight views. This is what the analysis reads. |
| `study_events.jsonl` | The same events as plain text, one JSON object per line. |

Two copies on purpose. The database is what you query; the text file is what
survives a database that will not open. `analyze_study.py` rebuilds the
database from the text file when the database is missing, so **a delete has to
touch both** or the deleted rows come back. `study_data.py` always does both.

Everything below assumes you are in the project folder, `D:\RAG_openai_gemini`.

## The pilot study is kept apart

The three pilot sessions (PILOT1 to PILOT3) were moved into their own folder,
`study_logs/pilot/`, before participant P01, with their own `study.db` and
`study_events.jsonl`. The main study's files hold P01 to P21 only, and the app
writes nothing to the pilot folder. Every tool shows the main study unless told
otherwise:

```bash
venv/Scripts/python.exe study_data.py --pilot          # what the pilot holds
venv/Scripts/python.exe analyze_study.py --pilot       # the pilot's report and CSV
```

The dashboard has a switch at the top, *Main study* or *Pilot study*.
`--reset` is refused on the pilot's files; a single pilot participant can
still be deleted on request with `--pilot --delete PILOT2`.

---

# SHOW

## The fastest look

```bash
venv/Scripts/python.exe study_data.py
```

Row counts per table, then one line per participant. Two more forms:

```bash
venv/Scripts/python.exe study_data.py --show        # every answer with its ratings
venv/Scripts/python.exe study_data.py --show P01    # just one participant
```

## Watching it live, on a page

```bash
venv/Scripts/python.exe -m streamlit run dashboard.py --server.port 8600
```

Then open **http://localhost:8600** and leave it there. It re-reads the
database every five seconds, so a session in progress fills it in as it
happens and nothing has to be re-run. Best on a second screen while a
participant works.

It shows progress against the 21 participants the counterbalancing plans
for, the three ratings and their distributions, response times, a per
category table with a note saying which genres nobody has seen yet, the
abstention split, and every answer newest first.

**Safe to leave open during a session.** The connection is opened
`query_only` and closed after every read, and SQLite's WAL mode lets a reader
and the writing app share the file. Verified while it was polling: three
writes to the same database succeeded in 5 to 11 milliseconds each. This is
the difference between it and DB Browser, which takes a write lock.

## The tables the thesis needs

```bash
venv/Scripts/python.exe analyze_study.py
```

Prints the three ratings overall and per category, the judgements of the
frames and the reported duplicates, abstention behaviour, playback usage, a
per participant breakdown, the background questionnaire, and the closing
questionnaire with each participant's Raw TLX, UEQ-S and trust scores. It
also writes two files you can open in anything:

- `study_logs/study_data.csv` — one row per answer, opens in Excel, R or SPSS
- `study_logs/study_data.xlsx` — one sheet per table, only when pandas is installed

Add `--exclude-dev` to drop your own testing sessions from the report.

## Clicking around — DB Browser for SQLite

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

# UPDATE

Most of the time you should not. The database is a record of what happened,
and the honest fix for a mistake is usually a note in your session log rather
than an edit. But two cases are legitimate: a participant code typed wrongly
at login, and a rating you watched the participant enter against the wrong
answer.

## In DB Browser, one value at a time

1. **Browse Data** tab
2. **Table** dropdown → `interactions` or `participants` — a real table, not a
   `v_` view. **Views cannot be edited.** They are read only by design.
3. Click the cell, type the new value
4. **Write Changes** in the toolbar, or `Ctrl+S`

> **Nothing is saved until you press Write Changes.** Closing DB Browser
> without it silently throws the edit away, and this is the single most common
> way people think they have fixed something and have not.

## In DB Browser, with SQL

**Execute SQL** tab, run it, then **Write Changes**:

```sql
-- fix a participant code typed wrongly at login
UPDATE participants  SET participant_id = 'P07' WHERE participant_id = 'P7';
UPDATE interactions  SET participant_id = 'P07' WHERE participant_id = 'P7';
UPDATE playbacks     SET participant_id = 'P07' WHERE participant_id = 'P7';
UPDATE background_answers SET participant_id = 'P07' WHERE participant_id = 'P7';
UPDATE post_study_answers SET participant_id = 'P07' WHERE participant_id = 'P7';
UPDATE category_feedback  SET participant_id = 'P07' WHERE participant_id = 'P7';
```

A participant code appears in six tables. Changing it in one leaves the
others pointing at a person who no longer exists, and `v_participants` will
then show two half participants instead of one.

Check before and after with:

```sql
SELECT participant_id, count(*) FROM interactions GROUP BY participant_id;
```

## Marking a session finished

If someone forgot to press **End session**:

```sql
UPDATE participants
SET finished_at = '2026-11-14T15:40:00+00:00'
WHERE participant_id = 'P07';
```

## Two things to know before you edit

**Take a backup first.** One command, and it changes nothing:

```bash
venv/Scripts/python.exe study_data.py --backup
```

**An edit touches the database only, not `study_events.jsonl`.** The two are
then out of step. That does not matter while the database exists, because
nothing reads the mirror. It matters if the database is ever lost and rebuilt
from the mirror, because your edit is not in there. So after any edit that
matters, take a fresh backup, and treat that backup rather than the mirror as
the copy of record.

---

# DELETE

Always before a real session, so your own testing never reaches the results.

Sessions run under the code `dev` are not recorded at all, so testing the
system yourself leaves nothing behind. The cost of that is worth knowing:
using the app as `dev` no longer exercises the writing path, so a fault in
recording cannot be caught that way. Before a study day, check recording
with a throwaway code and then delete it.

```bash
venv/Scripts/python.exe study_data.py --delete P01     # one participant
venv/Scripts/python.exe study_data.py --reset --yes    # everything
```

Both write a timestamped copy into `study_logs/backups/` first, and both touch
the database **and** the text mirror, so nothing comes back.

Use these rather than deleting rows by hand in DB Browser. A hand delete
removes the rows from the database and leaves them in the mirror, so if the
database is ever rebuilt the deleted participant reappears.

## After `--reset` the file is gone, not empty

`--reset` deletes the database file rather than emptying it, so straight
afterwards there is nothing for DB Browser to open. The app rebuilds the
tables and views the first time it writes anything, so just start a session.
To get the empty structure back without running the app:

```bash
venv/Scripts/python.exe -c "from utils import study_db; study_db.connect().close()"
```

## If a participant withdraws

They are entitled to have their data removed, and the script is the whole
procedure:

```bash
venv/Scripts/python.exe study_data.py --delete P07
```

Then delete the backup that still contains them, which the delete itself
wrote, otherwise the data is still on disk:

```
study_logs/backups/<timestamp>-before-delete-P07.db
study_logs/backups/<timestamp>-before-delete-P07.jsonl
```

---

# What each view answers

| view | the question it answers |
|---|---|
| `v_answers` | What did each participant ask, what came back, how did they rate it? One row per question. **Start here.** |
| `v_by_category` | Does the system do better on lectures than on cooking? One row per genre. |
| `v_participants` | Who took part, and what did each of them think on average? One row per person. |
| `v_frames` | Which frames were shown as evidence, at what second, and did the participant play them? |
| `v_background` | The six intake questions, one row per person. |
| `v_post_study` | The closing questionnaire, one row per person, with the Raw TLX, UEQ-S and trust scores already computed. |
| `v_category_feedback` | The feedback window after each category, one row per person and category. |
| `v_category_feedback_summary` | The same feedback, averaged per category. |

## `v_answers`, column by column

| column | meaning |
|---|---|
| `asked_at` | when the question was asked, UTC |
| `participant` | participant code, never a name |
| `condition` | always `full`. Kept for a later study that runs more than one |
| `category`, `video` | which video was open |
| `question` | what the participant typed or clicked |
| `answer` | the generated answer, stored in full |
| `abstained` | `yes` when the system deliberately showed no frames |
| `frames_shown` | how many frames were offered as evidence |
| `moments_played` | how many times they clicked play on one |
| `correctness`, `trust`, `helpfulness` | the three ratings, 1 to 5, empty when not rated |
| `frames_right` | whether the frames were correctly retrieved: `Yes`, `Partly correct` or `No`, empty when no frame was shown |
| `duplicates` | `Yes` or `No`, whether any of the frames were duplicates, empty when fewer than two were shown |
| `seconds` | how long the answer took |
| `model` | which model produced it |
| `error` | set only when the question failed and no answer came back |
| `query_id` | joins to `v_frames` |

Two distinctions that matter when you analyse this:

**Ratings are empty rather than zero** when a participant did not rate an
answer. Do not treat a blank as a low score.

**A refusal and a failure are different rows.** `abstained = yes` means the
system decided the video does not cover the question, which is correct
behaviour. A filled `error` means it broke. Counting them together would
overstate how often the system correctly refuses.

---

# Checking the database is sound

Before a study day, or after a session that ended badly:

```bash
venv/Scripts/python.exe preflight.py
```

That checks the corpus, the database, disk space and both APIs. For the
database alone:

```bash
venv/Scripts/python.exe -c "import sqlite3; c=sqlite3.connect('study_logs/study.db'); print(c.execute('PRAGMA integrity_check').fetchone()[0]); print(c.execute('PRAGMA foreign_key_check').fetchall() or 'foreign keys clean')"
```

`ok` and `foreign keys clean` means the file is fine. Anything else, restore
the newest file from `study_logs/backups/`.

Schema version lives in `PRAGMA user_version` and is currently **7**. The app
migrates an older file forward when it opens it, so a backup from an earlier
version can be restored without editing anything.
