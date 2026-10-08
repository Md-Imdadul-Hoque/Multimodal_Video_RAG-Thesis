"""The background questions asked before the session, and the gender options.

Kept here rather than in app.py so the app that asks them and the dashboard
that summarises them read one list. The dashboard needs every option in its
asked order, including the ones nobody has picked yet, and a copy of the
list there would drift the way VIDEO_TYPE_OPTIONS already has twice.
"""

# Six background items, and no more. Anything longer competes for attention
# with the task itself, and every extra item is one the analysis then has to
# justify.
#
# The supervisor asked for these to be about behaviour: what people watch,
# where, and how, before anything about attitudes. Three describe the
# participant's video habits, one records what they do today when they need
# a detail from a long video, which is the baseline the closing interview
# asks them to compare against, and two give the per answer trust ratings a
# baseline, since a mean trust of 3.5 means nothing on its own and a lot
# against a general AI trust of 2.
#
# The two habit questions that take several answers double as the survey
# the supervisor asked for before the corpus grows: every participant says
# which kinds of video they actually watch and on which platforms, in the
# same terms the corpus categories use, so the study itself accumulates
# the evidence for which categories a fifty video corpus should hold.
#
# The question about checking an AI's answer against its source moved to
# the closing questionnaire. Asked before the session it told participants
# what the study was watching for, and a person who has just been asked
# whether they check sources opens the frames.
#
# Each entry is a key, the wording, the options, a line of help, and how
# it is answered: "one" is a single choice, "many" allows several.
#
# Ordered habits, then the specific need, then attitudes. The attitude
# questions come last on purpose: asking what someone thinks of AI before
# asking what they do colours the answer about what they do.
#
# Every scale is labelled at all five points rather than only at the ends
# and the middle. An unlabelled 2 or 4 leaves each participant to decide
# privately what it means, and with twenty-one people that variation is not
# something the analysis can absorb.

# One option per corpus category, in the same order, plus the kinds
# people watch that the corpus does not hold. A participant who watches
# only the latter is worth knowing about; the list would be dishonest
# without them.
#
# The one-to-one part is what makes the answer usable. The question is
# here so the analysis can ask whether someone rated the categories they
# already watch differently from the ones they do not, and that join only
# works if every category a participant can be shown is also something
# they can say they watch. It has drifted twice as the categories
# changed, so any change to the categories must change this list too.
VIDEO_TYPE_OPTIONS = [
    "Lessons and lectures",
    "Sports",
    "Product reviews",
    "Talks, interviews and podcasts",
    "Tutorials, how-to and recipes",
    "Documentaries and news",
    "Vlogs and influencers",
    # Not in the corpus, which excludes anything under two minutes.
    "Short clips (Shorts, Reels, TikTok)",
    "Something else",
]

VIDEO_SOURCE_OPTIONS = [
    "YouTube",
    "TikTok, Instagram or another short-video app",
    "University platform or lecture recordings",
    "Streaming services (Netflix, ARD and ZDF Mediathek, ...)",
    "Online course platforms (Coursera, Udemy, ...)",
    "News or broadcaster websites",
    "Somewhere else",
]

BACKGROUND_QUESTIONS = [
    ("video_freq",
     "How often do you watch online videos?",
     ["Almost every day", "A few times a week", "A few times a month",
      "Rarely", "Never"],
     "Any kind counts: YouTube, a short-video app, a streaming service, "
     "a recorded lecture.",
     "one"),
    ("video_types",
     "Which kinds of video do you watch regularly?",
     VIDEO_TYPE_OPTIONS,
     "Select all that apply.",
     "many"),
    ("video_sources",
     "Where do you usually watch them?",
     VIDEO_SOURCE_OPTIONS,
     "Select all that apply.",
     "many"),
    ("find_habit",
     "When you need one specific detail from a long video, what do you "
     "usually do first?",
     ["Drag along the timeline to look for it",
      "Use chapters or a transcript",
      "Search for the answer somewhere else",
      "Watch the video again from the start",
      "Give up on finding it"],
     "The thing you actually do, not the thing that would work best.",
     "one"),
    ("ai_freq",
     "How often do you use an AI assistant such as ChatGPT or Gemini?",
     ["Almost every day", "A few times a week", "A few times a month",
      "Rarely", "Never"],
     "",
     "one"),
    ("ai_trust",
     "In general, how much do you trust answers written by an AI assistant?",
     ["1 — not at all", "2 — slightly", "3 — moderately",
      "4 — mostly", "5 — completely"],
     "",
     "one"),
]

# Four options, at the supervisor's request. "Diverse" is the third legal
# gender in Germany, where the study runs, and "Prefer not to say" is an
# answer in its own right rather than a blank: a blank cannot tell
# declining from forgetting, and the difference matters when reporting
# who took part.
GENDER_OPTIONS = ["Male", "Female", "Diverse", "Prefer not to say"]
