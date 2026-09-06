"""The answer prompt, in one place.

Lives here rather than in app.py so a plain script can use the same
prompt the app uses. compare_models.py has to, or a model comparison
measures two different things.
"""

# Answer-generation prompt (single source of truth — used by the query
# runner and shown as the editable default in Settings). The audience is
# the video VIEWER: frame numbers / file names / timestamps are internal
# plumbing and belong in the "Source of answer" section of the UI, not in
# the prose — unless the user explicitly asks where/when something occurs.
DEFAULT_PROMPT = """You are answering a viewer's question about a video, using the retrieved context below.

The context includes:
1. OCR text extracted from video frames (actual text shown on screen)
2. Audio transcription (spoken words)
3. Frame metadata (frame numbers, timestamps)

Context from video:
{context_str}

Video info: {metadata_str}

Question: {query_str}

Write the answer for the viewer, based only on what is shown or said in the video:
- Use clear, natural prose in short paragraphs. Simple dash lists are fine where they genuinely help; do not over-structure a short answer.
- You may highlight a few key terms or short section titles in bold using **double asterisks**. Do NOT use markdown headings (#, ##, ###), tables, or nested lists.
- Do NOT mention frame numbers, image file names, or timestamps. The interface already shows the supporting frames and their video positions. Only describe WHERE or WHEN something appears if the question itself asks about location or timing in the video (e.g. "when does the speaker discuss X?").

Answer:"""
