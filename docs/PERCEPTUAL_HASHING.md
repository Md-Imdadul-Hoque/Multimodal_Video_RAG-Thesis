# How perceptual hashing works

This guide explains perceptual hashing from the beginning to the end. It covers what a perceptual hash is, how the hash used by the system (pHash) is made, step by step, how two hashes are compared, what the hash notices and what it misses, and where the system uses it.

Every picture comes from `docs/make_phash_figures.py`. The slides in the pictures are drawn by that script, so the guide contains no frame of any real video and can be published with the code. The hash, however, is the system's own code (`compute_phash` in `processors/frame_extractor.py`), so every bit you see is a bit the pipeline would compute. Only Part 7 uses the real corpus, and it reads nothing but the stored hashes.

> Where this fits: in the [simple pipeline guide](SYSTEM_PIPELINE.html#step-2-do-not-keep-the-same-frame-twice) this is Step 2, "Do not keep the same frame twice". The [technical reference](SYSTEM_PIPELINE_TECHNICAL.html#3b-duplicate-detection-and-on-screen-spans) has the code details in section 3b.

**Shapes in the diagrams.** Blue boxes are steps the system does, yellow cylinders are things it stores, green diamonds are decisions, and purple rounded boxes stand for a frame, a person or the screen.

## Contents

1. [The idea in one picture](#part-1-the-idea-in-one-picture)
2. [Five kinds of perceptual hash](#part-2-five-kinds-of-perceptual-hash)
3. [pHash in six steps](#part-3-phash-in-six-steps)
4. [Comparing two hashes](#part-4-comparing-two-hashes)
5. [What pHash notices and what it misses](#part-5-what-phash-notices-and-what-it-misses)
6. [How the system uses pHash, from video to screen](#part-6-how-the-system-uses-phash-from-video-to-screen)
7. [What this looks like in the 105 videos](#part-7-what-this-looks-like-in-the-105-videos)
8. [All numbers in one place](#part-8-all-numbers-in-one-place)
9. [Small dictionary](#part-9-small-dictionary)

---

## Part 1. The idea in one picture

A video has tens of thousands of frames, and most of them repeat what came just before. While a video is prepared, the system must answer one question again and again: *have I seen this picture already?* Comparing two frames pixel by pixel does not work. Compression, grain or a slightly different brightness changes almost every pixel, while a person still sees the same slide.

A **perceptual hash** solves this. It turns a picture into a short fingerprint, here **64 bits**, and pictures that look alike get fingerprints that are alike. Comparing two pictures then means comparing two short fingerprints, which takes almost no time.

### Figure 1. A normal hash and a perceptual hash

![The same slide three times, with SHA-256 and pHash below each copy](images/phash/fig01_crypto_vs_perceptual.png)

- A normal hash such as **SHA-256** is built to change completely when anything changes. Making a single pixel one step brighter turns `84d0639d…` into `0b42630d…`. Saving the slide as a JPEG turns it into `f9446712…`. A normal hash can only say "byte for byte identical" or "not identical".
- The **perceptual hash** is `ca35254a35569ab7` for all three copies, because all three still look the same.

**The one idea to remember:** a perceptual hash describes the *coarse layout* of a picture, where it is light and where it is dark, and nothing finer.

### Figure 2. The two places where the system uses the hash

```mermaid
flowchart TB
    subgraph PREP["When a video is prepared"]
        direction LR
        T(["A frame that<br/>may be new"]):::person --> H["Compute<br/>its pHash"]:::step
        H --> C{"Seen before<br/>in this video?"}:::choice
        C -->|"yes"| M["Merge: add the time<br/>to the old frame"]:::step
        C -->|"no"| K[("Keep it and<br/>store its hash")]:::store
    end
    subgraph SHOW["Every time an answer is shown"]
        direction LR
        D{"Two frames to show<br/>look the same?"}:::choice
        D -->|"yes"| S["Show only one"]:::step
        D -->|"no"| B(["Show both"]):::person
    end
    PREP --> SHOW
    classDef step fill:#E8F0FE,stroke:#1A73E8,color:#0B2E59
    classDef store fill:#FEF7E0,stroke:#B06000,color:#4A2C00
    classDef choice fill:#E6F4EA,stroke:#137333,color:#0B3D1C
    classDef person fill:#F3E8FD,stroke:#8430CE,color:#3B0F66
```

The hash is used twice. When a video is prepared, it stops the system from storing the same picture again ([Part 6a](#6a-when-a-video-is-prepared-do-not-store-the-same-picture-twice)). Every time an answer is shown, it stops the system from showing two frames that look the same ([Part 6b](#6b-when-an-answer-is-shown-do-not-show-two-frames-that-look-the-same)).

---

## Part 2. Five kinds of perceptual hash

There is a whole family of perceptual hashes. They all start the same way, by throwing away colour and detail, and they differ in what they measure afterwards.

| Hash | How it is made | Size | What it is known for |
|---|---|---|---|
| **aHash**, average hash | grey, shrink to 8 × 8 pixels, a pixel brighter than the average of all 64 becomes 1 | 64 bits | the simplest and fastest; very coarse, so different pictures with a similar light and dark layout collide |
| **dHash**, difference hash | grey, shrink to 9 × 8 pixels, each pair of neighbours in a row gives one bit: is the right one brighter? | 64 bits | fast; follows edges and gradients rather than brightness |
| **pHash**, DCT hash (used here) | grey, shrink to 32 × 32, describe the picture as a mix of patterns (the DCT), keep the 64 coarsest amounts, an amount above their median becomes 1 | 64 bits | robust to compression, resizing, brightness and blur; widely used and well studied, for example in Zauner's benchmark (2010) |
| **wHash**, wavelet hash | like pHash, but with a wavelet transform instead of the DCT | 64 bits | similar behaviour to pHash |
| **PDQ**, released by Facebook in 2019 | a larger DCT hash with a quality score | 256 bits | built for matching at very large scale |

A different approach altogether is a **learned embedding**, for example from CLIP. A neural network turns the picture into a long vector that captures its *meaning*, so two photos of different dogs can come out close. It is much slower, and it reads dense text poorly, so two different slides with the same layout look alike to it. The thesis discusses this alternative in Chapter 4 (*Three cheap signals rather than a learned image model*).

**Why pHash here:** it runs in real time on a normal processor, it ignores what a viewer ignores (Part 5), and published benchmarks give thresholds to start from (Zauner 2010). Part 5 also measures aHash and dHash on the same test pictures.

---

## Part 3. pHash in six steps

pHash turns any frame into 64 bits in six steps. It makes the frame grey, shrinks it to 32 × 32 pixels, describes it as a mix of patterns (the DCT), keeps the 64 coarsest amounts, turns each amount into a bit by comparing it with their median, and writes the bits as 16 characters.

### Figure 3. The six steps on the example slide

![The slide, its grey version, the 32 by 32 version, the DCT amounts, the kept 8 by 8 corner and the 64 bits](images/phash/fig02_steps_overview.png)

This is the whole method. The rest of Part 3 explains each step. The code is six lines long, in `processors/frame_extractor.py`:

```python
size = hash_size * highfreq_factor                  # 8 × 4 = 32
gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)      # step 1
resized = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)   # step 2
dct = cv2.dct(np.float32(resized))                  # step 3
dct_low = dct[:hash_size, :hash_size]               # step 4
return (dct_low > np.median(dct_low)).flatten()     # step 5
```

Step 6 is `phash_to_hex` in the same file.

### Step 1. Make it grey

Colour is thrown away. OpenCV mixes the three colour channels into one brightness value per pixel, with green weighted most, because the eye is most sensitive to it (0.299 × red + 0.587 × green + 0.114 × blue). From here on, only light and dark matter. Two slides that differ only in colour therefore get the same hash. The system covers colour with a separate signal, the colour histogram ([Part 6a](#6a-when-a-video-is-prepared-do-not-store-the-same-picture-twice)).

### Step 2. Shrink it to 32 × 32 pixels

The grey picture is shrunk to 32 × 32 = 1,024 pixels. Each new pixel is the **average** of the block of original pixels it covers (`INTER_AREA`). In a full HD frame, one new pixel stands for a block of 60 × 34 pixels. Averaging removes grain, compression artefacts and fine detail such as single letters. The picture is squashed into a square, which does not matter, because every frame is squashed in the same way.

### Figure 4. Step 1 and step 2

![The grey slide at full size and the same slide at 32 by 32 pixels](images/phash/fig03_grey_and_32x32.png)

The text is already unreadable at 32 × 32. What survives is the dark title bar, three grey lines where the bullets are, and the three bars of the chart.

### Step 3. Describe the picture as a mix of patterns (the DCT)

This is the only step that needs a new idea. Any 32 × 32 picture can be rebuilt **exactly** by adding up 1,024 fixed patterns, each with its own amount. The **DCT** (discrete cosine transform) is the calculation that finds the 1,024 amounts. The same idea is at the heart of JPEG compression.

### Figure 5. The 64 simplest patterns

![An 8 by 8 grid of stripe and checkerboard patterns, from a flat square at the top left to fine checks at the bottom right](images/phash/fig04_dct_patterns.png)

- The pattern at the top left (**0, 0**, framed in orange) is flat. Its amount is the overall brightness of the picture.
- Moving right, the patterns change more often from left to right. Pattern (0, 1) is light on the left and dark on the right.
- Moving down, they change more often from top to bottom. Pattern (1, 0) is light at the top and dark at the bottom.
- An amount can be **negative**, which means the pattern is used the other way round, with light and dark swapped.

### Figure 6. The amounts for the example slide

![Left, a heat map of all 1,024 amounts with the top left 8 by 8 corner framed. Right, the 64 kept amounts as numbers, those above the median in blue](images/phash/fig05_dct_amounts.png)

The big amounts gather in the top-left corner, because a slide consists of large areas. Two numbers on the right tell the slide's story:

- **6,578** is the amount of the flat pattern: 32 times the average brightness of 205.6 (of 255). The slide is mostly light.
- **−1,253**, just below it, is the amount of pattern (1, 0), "light at the top, dark at the bottom". It is strongly negative, so the slide is *dark* at the top and light below. That is the title bar.

Fine detail, such as the letters, lives in the patterns towards the bottom right, and their amounts are small.

### Step 4. Keep only the lowest 8 × 8

The 64 amounts in the top-left corner describe the coarse layout. The other 960 are dropped. They hold the fine detail that changes with compression, grain and small edits.

### Figure 7. All the hash knows about the slide

![The 32 by 32 slide, the same picture rebuilt from only the 64 kept amounts, and that blurred picture stretched back to the slide's shape](images/phash/fig07_what_the_hash_keeps.png)

Rebuilding the picture from only the 64 kept amounts gives the blurred picture in the middle. **This blur is everything the hash knows about the slide**: a dark band at the top, light below, and a darker area where the chart is. It explains most of Part 5. A new line of text is invisible in this blur, and a hand that covers part of the slide is a large new shape in it.

### Step 5. Turn the 64 amounts into 64 bits

The system takes the **median** of the 64 amounts, the value with half of them above and half below. For the slide it is −0.9. Every amount above the median becomes **1**, every other one becomes **0**. In Figure 6 the blue cells became 1 and the grey cells 0.

Two consequences matter later:

- **Every hash has exactly 32 ones and 32 zeros**, because exactly half of the amounts lie above their median. This holds for 99.9 % of the 43,144 hashes in the corpus. The exceptions are nearly flat frames, such as black ones.
- **Brightness and contrast do not change the hash.** A brighter picture raises only the amount of the flat pattern, and that amount is above the median anyway. More or less contrast multiplies every amount by the same factor, which leaves their order, and so every bit, as it was.

### Step 6. Write the 64 bits as 16 characters

### Figure 8. From bits to the stored hash

![The 8 by 8 grid of bits next to the bits of each row and their two hexadecimal characters](images/phash/fig06_bits_to_hex.png)

The 64 bits are read row by row. Every 4 bits become one hexadecimal character (0 to 9, then a to f), so every row of 8 bits gives two characters and the whole hash 16. The slide's hash is `ca35254a35569ab7`. For every kept frame, this string is stored in `frame_metadata.json` under `"phash"`.

> **Variants.** The original pHash library, the one Zauner benchmarked, also smooths the picture before shrinking it and leaves out the first row and column of amounts. The Python library *imagehash* keeps them, like this system. The idea is the same; the exact bits differ between implementations, so hashes from different programs must not be mixed.

---

## Part 4. Comparing two hashes

Two hashes are compared by their **Hamming distance**, the number of positions at which their bits differ. Put the two grids side by side, mark every cell where they differ, and count the marks. 0 means the same coarse picture, 64 means every bit differs.

### Figure 9. Counting the bits that differ

![Two rows. Top, the slide and the slide with a new bullet, with 0 bits that differ. Bottom, the slide and the slide with a hand in front, with 20 bits that differ, marked in red](images/phash/fig08_hamming_distance.png)

- **Top row:** a fourth bullet was added to the slide. Not one bit changes. The hash cannot see the new line at all.
- **Bottom row:** a hand moves in front of the same slide. 20 of the 64 bits change, almost a third.

That is the central difficulty of the whole design, and Part 5 returns to it.

**Distances are always even.** Every hash has 32 ones, so whenever a 1 turns into a 0, a 0 somewhere else must turn into a 1. A distance of 4 therefore means that two of the 32 ones moved to other places. In the corpus only 0.04 % of the distances are odd, all of them involving one of the rare frames without exactly 32 ones.

**What is a big distance?** Two unrelated pictures differ in about half of their bits. For random pairs of frames from different videos the median is exactly 32 (Part 7). Against that, 4 bits is very close and 20 bits means "partly alike".

### Figure 10. What a distance means to the system when it prepares a video

```mermaid
flowchart LR
    D["Distance between a new frame<br/>and the closest kept frame"]:::step --> Q{"How many of the<br/>64 bits differ?"}:::choice
    Q -->|"0 to 4"| S["The same picture:<br/>merge"]:::step
    Q -->|"5 to 28"| G["The gray zone:<br/>the hash cannot decide,<br/>the text and the colour decide"]:::step
    Q -->|"29 to 64"| N[("A different picture:<br/>keep it")]:::store
    classDef step fill:#E8F0FE,stroke:#1A73E8,color:#0B2E59
    classDef store fill:#FEF7E0,stroke:#B06000,color:#4A2C00
    classDef choice fill:#E6F4EA,stroke:#137333,color:#0B3D1C
```

Comparing is fast. The system compares a new frame with **every** kept frame of the video at once, as one array operation. Against the 1,723 kept frames of the largest video in the corpus, that takes about half a millisecond (0.47 ms measured).

---

## Part 5. What pHash notices and what it misses

The example slide was changed in twelve ways, and each copy was hashed with the system's code. aHash and dHash were computed on the same pictures for comparison.

### Figure 11. Twelve changes to the same slide

![Twelve copies of the slide, each changed in one way, with the number of bits that changed below each](images/phash/fig09_what_survives.png)

| Change | pHash | aHash | dHash | pHash says |
|---|---|---|---|---|
| JPEG at quality 10 | 0 | 0 | 1 | the same picture |
| Half the size | 0 | 0 | 1 | the same picture |
| Brighter, less contrast | 0 | 0 | 0 | the same picture |
| Blurred | 0 | 0 | 0 | the same picture |
| Grainy | 0 | 0 | 2 | the same picture |
| Edges cut off by 5 % | 20 | 12 | 12 | a new picture |
| Moved 30 pixels to the right | 12 | 3 | 13 | a new picture |
| Turned by 5 degrees | 14 | 4 | 15 | a new picture |
| Mirrored | 32 | 14 | 34 | a new picture |
| One word changed | 0 | 0 | 0 | the same picture |
| One bullet added | 0 | 0 | 2 | the same picture |
| A hand in front | 20 | 2 | 1 | a new picture |

"The same picture" means 4 bits or fewer, the system's limit for a duplicate. Four lessons follow.

1. **It ignores what a viewer ignores.** Heavy compression, half the size, other brightness, blur and grain change nothing. A repeated slide is recognised, however the video encoder treated it.
2. **It notices when the layout moves.** Cutting off 5 % of the edges, moving the picture by 30 pixels or turning it by 5 degrees changes 12 to 20 bits, and a mirror image is as far away as an unrelated picture. To the hash, a camera that pans or zooms produces new pictures.
3. **It cannot read.** A changed word and a whole new bullet change nothing. A new headline in a news banner is invisible to it too. This is why the system also compares the **text** on screen.
4. **It overreacts to motion.** A hand in front of an unchanged slide changes 20 bits, as much as cutting off the edges.

The other two hashes behave differently. aHash, the coarsest, barely notices the hand (2 bits), but it also barely notices a different slide (3 bits in Figure 12), so it would merge two different slides. dHash happened to separate the hand (1 bit) from the different slide (12 bits) in this drawing. One drawn example is no basis for changing the method, and the system's thresholds were measured for pHash.

### Figure 12. Motion or a new slide? The hash cannot tell

![The slide, the slide with a hand in front, a different slide with the same colours, and a landscape, with the bits that differ, the colour correlation and the text below each](images/phash/fig10_motion_or_new_slide.png)

| Compared with the slide | pHash bits | Colour correlation | Text on screen |
|---|---|---|---|
| Same slide, a hand in front | 20 | 0.995 | the same |
| Same slide, the hand somewhere else | 20 | 0.991 | the same |
| A different slide, same colours | 20 | 1.000 | changed |
| A different scene | 32 | −0.006 | none |

This is the reason for the gray zone. The hand and the new slide are equally far from the slide, 20 bits each. Their colours do not separate them either, 0.995 against 1.000. Colour only recognises a completely different scene. The **on-screen text** is the one signal that differs: unchanged under the hand, changed on the new slide.

The thesis measured the same on the project's own synthetic test videos (Chapter 4, Table 4.1). A hand moving across a scene flipped 18 to 30 bits, and a different slide with the same colours 20 to 32. The ranges overlap, so no limit on the hash alone can keep both cases right.

---

## Part 6. How the system uses pHash, from video to screen

### 6a. When a video is prepared: do not store the same picture twice

A frame becomes a **candidate** when something may have changed: the colours changed (a cut), many pixels changed (motion), the text on screen changed (checked once a second), or 2 seconds passed without a candidate (the heartbeat). Every candidate then goes through this test.

### Figure 13. The duplicate test for every candidate

```mermaid
%%{init: {"flowchart": {"rankSpacing": 28, "nodeSpacing": 30}}}%%
flowchart TB
    N(["A candidate frame. Compute its pHash, compare it with<br/>EVERY kept frame of the video, take the closest<br/>one (on a tie, the oldest)"]):::person --> T1{"4 bits<br/>or fewer?"}:::choice
    T1 -->|"no"| T2{"28 bits or fewer,<br/>OCR on?"}:::choice
    T2 -->|"yes"| GZ["The gray-zone test<br/>(Figure 14)"]:::step
    T1 -->|"yes"| BN{"Banner rule:<br/>new text?"}:::choice
    GZ -->|"a duplicate"| BN
    BN -->|"no"| MERGE["Merge it into the matched frame:<br/>record the time in its spans"]:::step
    BN -->|"yes: a new headline"| KEEP[("Keep it as a new frame")]:::store
    T2 -->|"no"| KEEP
    GZ -->|"not a duplicate"| KEEP
    classDef step fill:#E8F0FE,stroke:#1A73E8,color:#0B2E59
    classDef store fill:#FEF7E0,stroke:#B06000,color:#4A2C00
    classDef choice fill:#E6F4EA,stroke:#137333,color:#0B3D1C
    classDef person fill:#F3E8FD,stroke:#8430CE,color:#3B0F66
```

### Figure 14. The gray-zone test, 5 to 28 bits

```mermaid
%%{init: {"flowchart": {"rankSpacing": 28, "nodeSpacing": 30}}}%%
flowchart TB
    G(["5 to 28 bits from the closest kept frame"]):::person --> COL{"Colour<br/>0.80 or more?"}:::choice
    COL -->|"no"| NOT["Not a duplicate"]:::step
    COL -->|"yes"| TXT{"Text on the<br/>two frames?"}:::choice
    TXT -->|"both, and it agrees"| DUP["A duplicate"]:::step
    TXT -->|"only one, or it differs"| NOT
    TXT -->|"neither"| STRICT{"Colour<br/>0.98 or more?"}:::choice
    STRICT -->|"yes"| DUP
    STRICT -->|"no"| NOT
    classDef step fill:#E8F0FE,stroke:#1A73E8,color:#0B2E59
    classDef choice fill:#E6F4EA,stroke:#137333,color:#0B3D1C
    classDef person fill:#F3E8FD,stroke:#8430CE,color:#3B0F66
```

In plain words:

1. **Compare with every kept frame, not only the last one.** A slide that comes back after another slide is still recognised.
2. **4 bits or fewer: the same picture.** Four bits absorb compression noise on content that does not change.
3. **5 to 28 bits: the gray zone.** Here the hash cannot decide (Figure 12), so the text decides wherever there is text (Figure 14). If both frames carry text and it agrees (a word similarity of 0.6 or more), the candidate is a duplicate, provided the colours do not contradict it (a correlation of at least 0.80). If neither frame carries text, colour is the only evidence and has to reach 0.98 on its own. Anything else is kept. Without OCR, the gray zone is switched off.
4. **The banner rule.** A candidate that was triggered by a text change, and whose text differs from the frame it resembles, is kept even when the hash calls it a duplicate. Figure 9 shows why: a new line of text changes no bits at all.
5. **A duplicate is merged, not thrown away.** Its time is added to the matched frame's **spans**, the list of intervals during which that content was on screen. If the last interval ended at most 4 seconds earlier, it is stretched, otherwise a new interval opens. That is how a slide shown twice keeps both showings, and later the speech of both (thesis, Chapter 4, Span-Preserving Deduplication).

### 6b. When an answer is shown: do not show two frames that look the same

The judges rank the candidate frames, and the system then picks up to three of them, best first.

### Figure 15. Choosing the frames to show

```mermaid
%%{init: {"flowchart": {"rankSpacing": 28, "nodeSpacing": 30}}}%%
flowchart TB
    P(["The next frame, best ranked first"]):::person --> D0{"Starts within<br/>10 s of a<br/>chosen one?"}:::choice
    D0 -->|"no"| D1{"Looks like a<br/>chosen frame?"}:::choice
    D1 -->|"no"| TAKE["Choose it. Stop at three, then<br/>show the answer with them"]:::step
    D0 -->|"yes"| SKIP["Skip it"]:::step
    D1 -->|"yes: 10 bits or fewer, or 28 bits<br/>with colour 0.98 and the same text"| SKIP
    SKIP -.->|"next frame"| P
    TAKE -.->|"fewer than three: next frame"| P
    classDef step fill:#E8F0FE,stroke:#1A73E8,color:#0B2E59
    classDef choice fill:#E6F4EA,stroke:#137333,color:#0B3D1C
    classDef person fill:#F3E8FD,stroke:#8430CE,color:#3B0F66
```

The test is looser here than during preparation, 10 bits instead of 4, because a wrong skip does no harm: the next distinct frame simply moves up. The time rule catches what no hash can. Three frames from one second of a fast animation can be completely different pictures, yet they tell the viewer nothing new.

In the study, no two frames shown together were within 10 bits of each other. Participants still called 13 of 60 answers with several frames duplicates. Those frames were not closer by hash than the others (25.7 against 26.3 bits), but they were closer in time, a median of 19 against 69 seconds (thesis, Chapter 6). To people, *duplicate* means "the same moment", not "the same pixels".

### 6c. A known fault: the same slide stored again

The review of the code after the study found a loop in the test of Figure 13. It appears on slides whose bullet points appear one after another.

### Figure 16. How one slide was stored seven times

```mermaid
%%{init: {"flowchart": {"rankSpacing": 28, "nodeSpacing": 30}}}%%
flowchart TB
    S1[("Frames 41, 43 and 45 are kept,<br/>all with the same hash")]:::store
    S1 --> S2["A heartbeat candidate is 0 bits from all three.<br/>On a tie the oldest wins: frame 41"]:::step
    S2 --> S3["It is merged into frame 41. The text that later frames<br/>are compared with becomes frame 41's text,<br/>which lacks the newer bullets"]:::step
    S3 --> S4{"A second later, the text check:<br/>the screen against frame 41's text"}:::choice
    S4 -->|"different (0.34)"| S5["A text-change candidate. The hash matches frame 41 again,<br/>the banner rule sees different text:<br/>stored as a NEW frame"]:::step
    S5 -->|"next heartbeat"| S2
    classDef step fill:#E8F0FE,stroke:#1A73E8,color:#0B2E59
    classDef store fill:#FEF7E0,stroke:#B06000,color:#4A2C00
    classDef choice fill:#E6F4EA,stroke:#137333,color:#0B3D1C
```

In the cybersecurity lecture this stored frames 45 to 51, seven copies of one slide, one every 2.9 seconds. Across the corpus, 676 of the 43,144 kept frames (1.6 %, in 70 videos) lie within 4 bits of an earlier frame whose text also agrees, and 379 of them carry practically the same text. They were never shown together, because the test of Figure 15 removes them, but they take places among the retrieved candidates that other moments could have had. The fix is thesis recommendation 4: compare a candidate with every close frame and merge it into the one whose text agrees, and keep the candidate's own text for the next comparison. It is not applied, because the study must describe the system the participants used.

---

## Part 7. What this looks like in the 105 videos

This chart uses the real corpus. It reads only the hashes stored in `frame_metadata.json`, 43,144 of them.

### Figure 17. Hamming distances in the corpus

![Two bar charts of Hamming distances. Top, each kept frame against the closest earlier kept frame of its video, peaking at 18 to 20 bits. Bottom, random pairs of frames from different videos, peaking at 32 bits](images/phash/fig11_distances_in_the_corpus.png)

| Distance | Kept frame and the closest earlier frame of its video | Two frames from different videos |
|---|---|---|
| 0 to 4 bits | 13.3 % (5,716 frames) | 1 pair of 200,000 |
| 5 to 10 bits | 21.1 % | none |
| 11 to 28 bits | 65.3 % | 27.1 % |
| 29 to 64 bits | 0.3 % | 72.9 % |
| median | 16 bits | 32 bits |

How to read it:

- **Top:** almost every kept frame lies within the gray zone of an earlier frame of its video. For 86 % of the frames, the hash alone could not decide, and the text and the colour did. That is the gray zone at work.
- **The 5,716 frames at 4 bits or fewer** have a near-identical earlier picture and were kept by the banner rule, because their text differed. Most of them carry text that differs from every close earlier frame, as subtitles, tickers and slide builds do. The 676 of Part 6c are the exception: their text matches a close earlier frame, and they were kept only because the test compared them with a different one.
- **Bottom:** two frames from different videos differ in 32 bits on average, the mark of two unrelated pictures. Only one pair of 200,000 came within 4 bits. But 27.1 % of these unrelated pairs fall inside the gray zone, which is why the gray zone never merges on the hash alone.

---

## Part 8. All numbers in one place

| What | Value | Where in the code |
|---|---|---|
| Size before the DCT | 32 × 32, grey, averaged (`INTER_AREA`) | `compute_phash`, `processors/frame_extractor.py` |
| Amounts kept | the lowest 8 × 8 = 64, including the flat one | `compute_phash` |
| A bit is 1 when | its amount lies above the median of the 64 | `compute_phash` |
| Stored as | 16 hexadecimal characters, `"phash"` in `frame_metadata.json` | `phash_to_hex`, `processors/video_processor.py` |
| Compared with | every kept frame of the video; on a tie, the oldest | `nearest_hash` |
| The same picture, preparing | 4 bits or fewer | `dedup_hash_threshold = 4` |
| Gray zone, preparing | up to 28 bits (4 + 24), only with OCR | `GRAY_ZONE_BITS = 24` |
| Colour must not contradict | correlation of at least 0.80 | `GRAY_ZONE_HIST_FLOOR` |
| Colour alone, when neither frame has text | correlation of at least 0.98 | `GRAY_ZONE_HIST_CORREL` |
| Texts agree | word similarity of at least 0.6 | `ocr_text_change_threshold` |
| Colour histogram | HSV, 8 bins per channel, correlation | `compact_histogram` |
| New span after a gap of | more than 4 s (twice the 2 s heartbeat) | `span_merge_gap_sec` |
| The same picture, showing | 10 bits or fewer | `DISPLAY_DEDUP_HAMMING`, `rag/retriever.py` |
| Gray zone, showing | up to 28 bits, colour 0.98 and the same text | `DISPLAY_GRAY_HAMMING`, `DISPLAY_GRAY_HIST_CORREL` |
| Frames shown at least this far apart | 10 s | `MIN_DISPLAY_SEPARATION_SEC` |

---

## Part 9. Small dictionary

| Word | Meaning |
|---|---|
| Bit | one yes or no, written 1 or 0 |
| Hash | a short fingerprint computed from data |
| Cryptographic hash | a hash that changes completely when anything changes, such as SHA-256 |
| Perceptual hash | a hash that stays similar when a picture still looks similar |
| pHash | the perceptual hash built on the DCT, used by this system |
| DCT | discrete cosine transform: describes a picture as amounts of 1,024 fixed patterns |
| Low frequencies | the coarse patterns at the top left of the DCT, large areas of light and dark |
| Median | the middle value, with half of the values above it and half below |
| Hamming distance | the number of bits in which two hashes differ, from 0 to 64 |
| Hexadecimal | writing numbers with 0 to 9 and a to f, 4 bits per character |
| Candidate | a frame that may show something new and is therefore tested |
| Heartbeat | the rule that makes a frame a candidate after 2 s without one |
| Gray zone | 5 to 28 bits, where the hash cannot decide and the text and the colour do |
| Banner rule | a frame triggered by new text is kept, even if the hash calls it a duplicate |
| Span | an interval during which a kept frame's content was on screen |
| Colour correlation | how alike two colour histograms are, from −1 to 1, ignoring where the colours sit |

**Further reading.** Christoph Zauner, *Implementation and Benchmarking of Perceptual Image Hash Functions*, master's thesis, Upper Austria University of Applied Sciences, Hagenberg, 2010 (cited in the thesis). Neal Krawetz explains aHash and pHash in plain words in "Looks Like It" (2011) and dHash in "Kind of Like That" (2013), both on his blog *The Hacker Factor*. The Python library *imagehash* implements aHash, dHash, pHash and wHash.
