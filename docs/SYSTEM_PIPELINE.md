# How "What's in That Video" works

This guide follows **one video** and **one question** from the beginning to the end. Every step has a small picture and a short explanation. The example is the lecture *Cybersecurity Fundamentals* from the category *Lessons and lectures*.

> Want every detail, with file names and line numbers? See the [technical version](SYSTEM_PIPELINE_TECHNICAL.html). You do not need it to understand the system.

**Colours in the pictures**

```mermaid
flowchart LR
    S["A step the system does"]:::step
    D[("Something that is stored")]:::store
    X{{"An outside AI service"}}:::ext
    C{"A decision"}:::choice
    P(["A person or the screen"]):::person
    classDef step fill:#E8F0FE,stroke:#1A73E8,color:#0B2E59
    classDef store fill:#FEF7E0,stroke:#B06000,color:#4A2C00
    classDef ext fill:#FCE8E6,stroke:#C5221F,color:#5C0B07
    classDef choice fill:#E6F4EA,stroke:#137333,color:#0B3D1C
    classDef person fill:#F3E8FD,stroke:#8430CE,color:#3B0F66
```

---

## The whole system in one picture

### Figure 1. Two phases: prepare each video once, then answer every question

```mermaid
flowchart LR
    subgraph PREP["① PREPARE: once per video, before the study"]
        direction TB
        A1[("Video file")]:::store
        A2["1. Pick the important frames"]:::step
        A3["2. Do not keep the same frame twice"]:::step
        A4["3. Read the text on screen"]:::step
        A5["4. Write down what is said"]:::step
        A6["5. Build a moment for each frame"]:::step
        A7[("6. Store the moments as numbers")]:::store
        A1 --> A2 --> A3 --> A4 --> A5 --> A6 --> A7
    end
    subgraph ASK["② ANSWER: every time someone asks"]
        direction TB
        B1(["Question"]):::person
        B2["1. Find the 5 closest moments"]:::step
        B3["2. Two AI judges check them"]:::step
        B4{"3. Is anything<br/>really relevant?"}:::choice
        B5["4. Pick up to 3 different frames"]:::step
        B6["5. Write the answer"]:::step
        B7(["6. Show the answer, frames<br/>and Play buttons"]):::person
        B1 --> B2 --> B3 --> B4
        B4 -->|"yes"| B5 --> B6
        B4 -->|"no: show no frame"| B6
        B6 --> B7
    end
    PREP ==> ASK
    classDef step fill:#E8F0FE,stroke:#1A73E8,color:#0B2E59
    classDef store fill:#FEF7E0,stroke:#B06000,color:#4A2C00
    classDef choice fill:#E6F4EA,stroke:#137333,color:#0B3D1C
    classDef person fill:#F3E8FD,stroke:#8430CE,color:#3B0F66
```

The system has two separate phases.

- **Prepare** (left) runs once for every video, long before anyone asks a question. It is slow, because it reads the text on many frames and listens to the whole soundtrack. The result is one folder per video.
- **Answer** (right) runs every time a participant asks something. It takes about 7 to 9 seconds. It only *searches* what the prepare phase stored. It never looks at the video file again, except to play it.

**The one idea to remember:** the system does not search frames on their own. It searches **moments**. A moment is a frame together with the text on that frame and the words spoken around the time it was on screen. That is how a question about something *said* finds the frame that was *visible* while it was said.

---

## Part 1. Preparing a video (once, before the study)

### Step 1. Pick the important frames

#### Figure 2. Which pictures are worth keeping?

```mermaid
flowchart TB
    V["Next picture of the video<br/>(about 30 per second)"]:::step
    Q1{"Did the picture<br/>change a lot?"}:::choice
    Q2{"Did the words<br/>on screen change?"}:::choice
    Q3{"2 seconds without<br/>a new frame?"}:::choice
    K["Keep it as a candidate<br/>(then go to Step 2)"]:::step
    N["Skip it"]:::step
    V --> Q1
    Q1 -->|"yes"| K
    Q1 -->|"no"| Q2
    Q2 -->|"yes"| K
    Q2 -->|"no"| Q3
    Q3 -->|"yes"| K
    Q3 -->|"no"| N
    classDef step fill:#E8F0FE,stroke:#1A73E8,color:#0B2E59
    classDef choice fill:#E6F4EA,stroke:#137333,color:#0B3D1C
```

A video is a long row of still pictures, about 30 per second. The 15-minute lecture has **27,043** of them. Most of them look the same as the one before, so the system keeps a picture only when something changes:

- **the picture changes a lot**, for example a new slide or a camera cut,
- **the words on screen change**, for example a new bullet point appears (the system reads the screen about once per second to notice this),
- **2 seconds pass** without a new frame, as a safety net for slow changes.

Out of 27,043 pictures, the lecture kept **85 frames**.

*In the code:* `processors/video_processor.py` (the loop over all pictures) and `processors/frame_extractor.py` (the "did it change?" measurements).

### Step 2. Do not keep the same frame twice

#### Figure 3. The agenda slide appears three times, but is stored once

```mermaid
flowchart LR
    T1(["0:39 agenda slide"]):::person
    T2(["1:00 agenda slide again"]):::person
    T3(["4:32 agenda slide again"]):::person
    F[("Frame 12, stored once<br/>on screen at 0:39, 1:00 and 4:32")]:::store
    T1 -->|"new: saved"| F
    T2 -->|"same: only the time is noted"| F
    T3 -->|"same: only the time is noted"| F
    classDef store fill:#FEF7E0,stroke:#B06000,color:#4A2C00
    classDef person fill:#F3E8FD,stroke:#8430CE,color:#3B0F66
```

Before a candidate is saved, the system checks whether it already has the same content. For this it gives every frame a **fingerprint** (a *perceptual hash*): a short code that describes the rough shape of the picture. Two pictures of the same slide get the same, or almost the same, fingerprint.

- **Fingerprint almost the same** → it is a repeat. Nothing new is saved. The system only notes the time: "this content was on screen again at 4:32". These noted times are called **spans**.
- **Fingerprint somewhat different** → this can be a new slide, or the same scene with a hand moving through it. Here the **words on screen** decide: same words means a repeat, different words means new content.
- **Fingerprint very different** → new content, saved as a new frame.

**Why the spans matter:** later, everything said at 0:39, at 1:00 and at 4:32 is attached to the one stored agenda frame. Nothing that was said is lost by removing the repeats.

*In the code:* `processors/video_processor.py` (the repeat check) and `processors/frame_extractor.py` (fingerprints).

> How the fingerprint is made, step by step, with pictures: see [How perceptual hashing works](PERCEPTUAL_HASHING.html).

### Step 3. Read the text on screen

#### Figure 4. Text recognition

```mermaid
flowchart LR
    F[("Frame 44<br/>(a slide)")]:::store
    O{{"EasyOCR<br/>reads the text"}}:::ext
    T[("CIA Triad Broken Down,<br/>Confidentiality, Integrity,<br/>Web Penetration, ...")]:::store
    F --> O --> T
    classDef store fill:#FEF7E0,stroke:#B06000,color:#4A2C00
    classDef ext fill:#FCE8E6,stroke:#C5221F,color:#5C0B07
```

**EasyOCR** reads every word it can find on each kept frame. It runs on the computer itself, not on the internet. Dark screens, such as code editors, are made lighter and read a second time. In the lecture, 80 of the 85 frames contain text.

*In the code:* `processors/ocr_processor.py`.

### Step 4. Write down what is said

#### Figure 5. Speech recognition

```mermaid
flowchart LR
    A[("Soundtrack<br/>of the video")]:::store
    W{{"Whisper<br/>speech to text"}}:::ext
    S[("156 short sentences, each with a start and end time,<br/>e.g. 8:40 to 8:47: 'Now integrity attacks on integrity<br/>include penetrating a web server ...'")]:::store
    A --> W --> S
    classDef store fill:#FEF7E0,stroke:#B06000,color:#4A2C00
    classDef ext fill:#FCE8E6,stroke:#C5221F,color:#5C0B07
```

**Whisper** listens to the soundtrack and writes down the speech in English. It also runs on the computer itself. The important part is that every piece of speech gets a **start time and an end time**. The lecture produced 156 such pieces.

*In the code:* `processors/video_processor.py`, and the results are saved as `transcription_segments.json`.

### Step 5. Build a "moment" for each frame (the key idea)

#### Figure 6. A moment joins three things

```mermaid
flowchart LR
    F[("The frame<br/>frame 44, on screen 8:46 to 9:02")]:::store
    T[("Its text on screen<br/>'CIA Triad Broken Down,<br/>Integrity, Web Penetration ...'")]:::store
    S[("What was said from 8 s before<br/>to 8 s after it was on screen<br/>'... attacks on integrity include<br/>penetrating a web server ...'")]:::store
    M["ONE MOMENT<br/>frame + screen text + speech"]:::step
    F --> M
    T --> M
    S --> M
    classDef step fill:#E8F0FE,stroke:#1A73E8,color:#0B2E59
    classDef store fill:#FEF7E0,stroke:#B06000,color:#4A2C00
```

For every kept frame, the system writes one small text, the **moment**. It contains:

1. which frame it is and when it was on screen,
2. the text read from the frame (Step 3),
3. every sentence spoken from **8 seconds before** to **8 seconds after** the frame's content was on screen (Step 4). For a repeated slide (Step 2), this covers all the times it was on screen.

This is what makes the system work for speech. The lecture's answer about integrity attacks is **spoken**, not written on the slide. Because the speech is part of frame 44's moment, a search for it finds frame 44.

*In the code:* `rag/indexer.py`.

### Step 6. Store the moments as numbers

#### Figure 7. From a moment to numbers to the database

```mermaid
flowchart LR
    M["Moment of frame 44"]:::step
    G{{"Gemini embedding model<br/>(on the internet)"}}:::ext
    N["3,072 numbers that<br/>describe the meaning"]:::step
    C[("Chroma database<br/>inside the video's folder")]:::store
    M --> G --> N --> C
    classDef step fill:#E8F0FE,stroke:#1A73E8,color:#0B2E59
    classDef store fill:#FEF7E0,stroke:#B06000,color:#4A2C00
    classDef ext fill:#FCE8E6,stroke:#C5221F,color:#5C0B07
```

Computers cannot compare meanings directly, so every moment is turned into a list of **3,072 numbers**, called an **embedding**. Think of it like a map position: texts with a similar meaning get positions close to each other. Google's **gemini-embedding-2** model computes these numbers, and they are stored in **Chroma**, a small database inside the video's folder.

The frame pictures were turned into numbers too. But because of two faults in how the library saves and searches them (Problem 1 below), the picture search never found anything, not even right after a video was processed. In practice, the search used the moments' text.

*In the code:* `rag/embeddings.py` (the Gemini model) and `rag/indexer.py` (building and saving).

### What one video's folder contains

#### Figure 8. Everything the answer phase needs is in one folder

```mermaid
flowchart LR
    R[("demo_data / lecture_slides /<br/>cybersecurity_fundamentals ...")]:::store
    R --> V["video.mp4<br/>the video, for playing"]:::step
    R --> F["frames/<br/>the 85 kept frames as pictures"]:::step
    R --> M["frame_metadata.json<br/>times, spans, fingerprints, screen text"]:::step
    R --> T["transcription files<br/>the speech with times"]:::step
    R --> C["chroma_db/<br/>the moments as numbers"]:::step
    R --> I["index_store/<br/>the moment texts and other saved data"]:::step
    classDef step fill:#E8F0FE,stroke:#1A73E8,color:#0B2E59
    classDef store fill:#FEF7E0,stroke:#B06000,color:#4A2C00
```

All 105 study videos were prepared this way by one script, `prepare_demo.py`, and saved in `demo_data/`.

---

## Part 2. Answering a question (every time someone asks)

We follow a real question through the system: **"Which example does the presenter give of an attack on integrity?"**

### Figure 9. The answer phase as a funnel, with the real numbers

```mermaid
flowchart TB
    A[("All 85 moments of the video")]:::store
    B["Step 1: the 5 closest moments<br/>frames 44, 43, 38, 36, 47"]:::step
    C["Step 2a: Judge 1 reads them<br/>scores 9, 8, 3, 3, 4 → keeps 44 and 43"]:::step
    D["Step 2b: Judge 2 looks at the pictures<br/>scores 9 and 2 → keeps 44"]:::step
    E{"Step 3: Judge 1's best score<br/>is 9. Higher than 4?"}:::choice
    F["Step 4: frame 44 (up to 3 allowed)"]:::step
    G["Step 5: gpt-5.4 writes the answer"]:::step
    H(["Step 6: answer + frame 44<br/>+ 'Play from 0:08:46'"]):::person
    A --> B --> C --> D --> E
    E -->|"yes, so show frames"| F --> G --> H
    classDef step fill:#E8F0FE,stroke:#1A73E8,color:#0B2E59
    classDef store fill:#FEF7E0,stroke:#B06000,color:#4A2C00
    classDef choice fill:#E6F4EA,stroke:#137333,color:#0B3D1C
    classDef person fill:#F3E8FD,stroke:#8430CE,color:#3B0F66
```

Each step makes the list shorter, until only the frames that really support the answer are left.

### Step 1. Find the 5 closest moments

The question is turned into 3,072 numbers by the same Gemini model (Part 1, Step 6). Chroma then finds the **5 moments whose numbers are closest** to the question. Each gets a similarity score. Here the best was frame 44 with 0.62. A small bonus is added when words of the question, such as "attack" or "integrity", appear in the moment.

*In the code:* `rag/retriever.py`, which uses the Chroma database of the video.

### Step 2. Two AI judges check the 5 moments

Closeness in numbers does not prove that a moment really answers the question. So two "judges", both the AI model **gpt-5.4** from OpenAI, check the candidates:

- **Judge 1 reads the text** of each moment and gives a score from 0 to 10. 8 to 10 means "exactly about the question", 4 to 7 means "related", 0 to 3 means "a different topic". Here: frame 44 got 9, frame 43 got 8, the others 3, 3 and 4.
- **Judge 2 looks at the pictures** of the remaining frames and scores them the same way. Here: frame 44 got 9, frame 43 got 2.

After each judge, the system keeps only the frames that score **close to the best one** (at most 2 points lower, and at least 5). The answer to the same question is remembered for the rest of the session, so asking it again shows the same frames.

*In the code:* `rag/retriever.py`.

### Step 3. Should the system refuse?

#### Figure 10. The refusal rule

```mermaid
flowchart LR
    S["Judge 1's best score"]:::step
    Q{"4 or lower?"}:::choice
    R(["Refuse: show no frame,<br/>'No matching moment in this video'"]):::person
    K(["Continue: choose frames to show"]):::person
    S --> Q
    Q -->|"yes"| R
    Q -->|"no"| K
    classDef step fill:#E8F0FE,stroke:#1A73E8,color:#0B2E59
    classDef choice fill:#E6F4EA,stroke:#137333,color:#0B3D1C
    classDef person fill:#F3E8FD,stroke:#8430CE,color:#3B0F66
```

A search always returns *something*, even when the video never talks about the question. Showing those frames would be misleading. So if Judge 1's best score is **4 or lower**, the system shows **no frame** and a notice instead.

An answer is still written, from the text of the 5 moments (and the transcript, see Problem 2). So **a refusal hides the frames, not necessarily the answer**. In the study, a cricket question was refused by mistake, yet the answer "New Zealand set 241 runs" was right. The 241 is only on the scoreboard at 2:55: it is not in the 5 moments, not in the transcript and not in the video info. So the AI took it from its own knowledge of this famous match (the file name tells it which match). That is why participants rated such refusals as correct: the text was right, only the frames were missing, and nobody could see that the answer did not come from the video.

Only Judge 1 decides this, because tests before the study showed that Judge 2 (pictures) could not tell answerable from unanswerable questions. The limit is 4 rather than 5 so that real questions are not refused by mistake. Here the best score was 9, so the system continues.

*In the code:* `rag/retriever.py`.

### Step 4. Pick up to 3 different frames

#### Figure 11. Frames that add nothing new are skipped

```mermaid
flowchart LR
    C1["Candidate 1: frame 44<br/>at 8:46"]:::step
    C2["Candidate 2: frame 43<br/>at 8:43"]:::step
    Q{"Looks like a chosen frame,<br/>or less than 10 s from one?"}:::choice
    Y(["Chosen"]):::person
    N(["Skipped"]):::person
    C1 -->|"first one"| Y
    C2 --> Q
    Q -->|"yes: 3 s apart, same slide"| N
    Q -->|"no"| Y
    classDef step fill:#E8F0FE,stroke:#1A73E8,color:#0B2E59
    classDef choice fill:#E6F4EA,stroke:#137333,color:#0B3D1C
    classDef person fill:#F3E8FD,stroke:#8430CE,color:#3B0F66
```

The system shows **at most 3 frames**. It walks through the candidates from best to worst and skips one if:

- its fingerprint is close to a frame already chosen (it **looks the same**), or
- its content appeared **less than 10 seconds** from a frame already chosen (it tells the viewer nothing new).

In the example, Judge 2 had already removed frame 43. Had it not, this step would have skipped it: it is the same slide, 3 seconds earlier.

*In the code:* `rag/retriever.py`.

### Step 5. Write the answer

#### Figure 12. What the answer model receives

```mermaid
flowchart LR
    Q(["The question"]):::person
    M[("The text of the 5 moments<br/>from Step 1")]:::store
    F[("The chosen frames<br/>as pictures")]:::store
    T[("The whole transcript<br/>of the video (Problem 2)")]:::store
    G{{"gpt-5.4 (OpenAI)<br/>or gpt-5.4-mini if no frame"}}:::ext
    A(["A short answer<br/>in plain sentences"]):::person
    Q --> G
    M --> G
    F --> G
    T --> G
    G --> A
    classDef store fill:#FEF7E0,stroke:#B06000,color:#4A2C00
    classDef ext fill:#FCE8E6,stroke:#C5221F,color:#5C0B07
    classDef person fill:#F3E8FD,stroke:#8430CE,color:#3B0F66
```

The answer model gets the question, the text of the 5 moments, and the chosen frames as pictures. It is told to answer **only from what is shown or said in the video**, in short, plain sentences, without frame numbers or timestamps. When no frame is shown, the smaller model gpt-5.4-mini writes the answer.

The prompt also contains the **whole transcript** of the video (Problem 2 below), so the model can use any spoken sentence, not only the 5 moments.

The real answer in the example:

> The presenter gives a few **integrity attack** examples.
>
> She says attacks on integrity include:
> - **penetrating a web server** to embed malware into web pages and corrupt the system
> - **maliciously accessing a financial server** to falsify financial records
> - a hacker **turning your machine into a zombie computer** so they can control it without you knowing
>
> So one clear example is **breaking into a financial server to falsify financial records**.

*In the code:* `rag/generator.py` and the instructions in `rag/prompts.py`.

### Step 6. Show the answer, and play the moment

#### Figure 13. What happens on the screen

```mermaid
flowchart TB
    A(["The answer appears"]):::person
    E(["'Where this came from': up to 3 frame cards,<br/>each with its time, e.g. 0:08:46"]):::person
    P(["The participant clicks 'Play from 0:08:46'"]):::person
    L["The system finds the sentence being spoken at 8:46<br/>and starts at its beginning: 8:40<br/>(between 1.5 and 8 seconds earlier)"]:::step
    V(["The video plays inside the card"]):::person
    R(["The participant rates the answer"]):::person
    D[("Everything is recorded<br/>for the study")]:::store
    A --> E --> P --> L --> V
    E --> R --> D
    P --> D
    classDef step fill:#E8F0FE,stroke:#1A73E8,color:#0B2E59
    classDef store fill:#FEF7E0,stroke:#B06000,color:#4A2C00
    classDef person fill:#F3E8FD,stroke:#8430CE,color:#3B0F66
```

The answer comes first, the evidence frames below it. Each frame card shows when its content first appeared and has a **Play** button. Playback does not start exactly at 8:46, because that would cut into the middle of a sentence. It starts where the sentence being spoken at that second begins, here at 8:40, never more than 8 seconds earlier.

When no frame is shown, a notice says *"No matching moment in this video"* instead.

Every answer, every frame shown, every rating and every Play click is saved in `study_logs/study.db`, with a second copy in `study_events.jsonl`.

*In the code:* `app.py` (the screen and the Play button) and `utils/study_logger.py` (the recording).

---

## Part 3. A second example: why a frame can appear for an unanswerable question

The suggested question **"How much does the Edureka cybersecurity certification cost?"** was written so that the video cannot answer it. The video never mentions a price.

#### Figure 14. One point above the refusal limit

```mermaid
flowchart TB
    Q(["Price question"]):::person
    J["Judge 1: the agenda slide mentions<br/>'Cybersecurity Certification Training',<br/>so it scores 5 (related)"]:::step
    C{"5 is higher than 4"}:::choice
    S(["Frame 12 (agenda slide) is shown"]):::person
    A(["Answer: 'The video does not<br/>mention the price'"]):::person
    Q --> J --> C --> S --> A
    classDef step fill:#E8F0FE,stroke:#1A73E8,color:#0B2E59
    classDef choice fill:#E6F4EA,stroke:#137333,color:#0B3D1C
    classDef person fill:#F3E8FD,stroke:#8430CE,color:#3B0F66
```

The answer text is correct: it says the price is not mentioned. But because Judge 1 gave the agenda slide a 5, one point above the limit, the system still showed that slide as evidence. This is the cost of setting the limit low enough that real questions are not refused by mistake. In the study, the system refused 18 of 22 unanswerable suggestions and 1 of 32 answerable ones.

---

## Part 4. The four problems, in plain words

| | What happens | What it means for the thesis |
|---|---|---|
| **1. Picture numbers not used** | The frame pictures were turned into numbers and saved, but the picture search never found anything. The saved numbers were not loaded when a video was opened, and even when they are loaded, the library cannot find them, because with Chroma it does not record which entries exist. | The search in the study used the moments' **text** (screen text + speech) only. The pictures were still used by Judge 2 and by the answer model. The thesis must describe it that way. It may also help explain why Sports, where much is only *shown*, had among the most refusals. A test on two refused Sports questions: a working picture search would have found the cricket scoreboard ("241") and answered with it, but not the Götze caption. |
| **2. Whole transcript in the prompt** | The answer model always received the full transcript, not only the 5 moments. | Answers can use any spoken sentence of the video, not only the 5 moments. The description of answer generation needs one more sentence. |
| **3. A failure can look like a refusal** | If something breaks during the search, the system shows no frame, and the study log records that as a refusal. | One refusal in the data (2.68 seconds, far faster than all others) is probably such a failure. It should be marked in the refusal check. All other numbers stay as they are. |
| **4. Some slides saved several times** | A small loop in Step 2 saved the same slide again every 3 seconds in some cases (frames 45 to 51 in this lecture). | Step 4 (pick different frames) removed these copies before participants saw them, so no reported number changes. It becomes a measured recommendation for RQ2. |

The [technical version](SYSTEM_PIPELINE_TECHNICAL.html#8-weak-points-duplicate-frames-bugs-and-dead-code) has the evidence for each problem.

---

## Part 5. Which file does what, and when

| Step | File | When it runs |
|---|---|---|
| Prepare all videos | `prepare_demo.py` | once, by hand, before the study |
| Pick frames, skip repeats | `processors/video_processor.py`, `processors/frame_extractor.py` | prepare phase |
| Read screen text | `processors/ocr_processor.py` | prepare phase |
| Write down speech | `processors/video_processor.py` (Whisper) | prepare phase |
| Save and load the video folder | `demo_manager.py` | saving in the prepare phase, loading when a video is opened |
| Build moments, store numbers | `rag/indexer.py`, `rag/embeddings.py` | prepare phase; opening a video loads them |
| Find, judge, refuse, pick frames | `rag/retriever.py` | every question |
| Write the answer | `rag/generator.py`, `rag/prompts.py` | every question |
| Show it, play it, collect ratings | `app.py` | every question |
| Record for the study | `utils/study_logger.py`, `utils/study_db.py` | every question, rating and click |

---

## Small dictionary

| Word | Meaning |
|---|---|
| **Frame** | one still picture from the video |
| **Key frame** | a frame the system decided to keep (Step 1) |
| **Fingerprint (pHash)** | a short code describing the rough shape of a frame, used to spot repeats |
| **Span** | a stretch of time during which a frame's content was on screen |
| **OCR** | reading text from a picture (EasyOCR) |
| **Transcript** | the written-down speech, with times (Whisper) |
| **Moment** | a frame + its screen text + the speech around it, the thing the system searches |
| **Embedding** | a list of numbers that describes meaning; similar meaning gives similar numbers |
| **Chroma** | the small database that stores the moments' numbers for each video |
| **Judge** | an AI model (gpt-5.4) that scores how well each candidate fits the question, from 0 to 10 |
| **Refusal** | showing no frame because nothing in the video seems to answer the question |
| **Prompt** | everything that is sent to the answer model: instructions, question, moments, pictures |
