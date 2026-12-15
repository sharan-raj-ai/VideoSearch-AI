# Event search: "take me to when the door opened"

Date: 2026-12-15 · Status: draft, awaiting approval

## 1. Intent

VideoSearch AI should answer natural-language questions about **events** in a video, not only scenes:
"when did the intruder break in", "take me to where the cat jumps out the window", "when was the door
opened". The user jumps straight to that moment.

Why: this is the owner's portfolio project. Each person runs it locally with their own free Groq and Jina
keys and their own footage: mostly CCTV clips, but they will also try phone videos. The public demo is a
screen recording made by the owner, linked from the README. There is no hosted instance. Event search with an honest "not found" is what sets this apart
from the usual "search frames by similarity" demo.

### What's wrong today (measured, not assumed)

- Each frame is embedded alone, so a search can find a state ("door open") but not the moment it changed.
- The near-duplicate filter (`select_distinct_frames`, dhash ≤ 6 of 64) drops small changes. On a
  synthetic static scene, a 45×30 px cat on a sill scored 1 and a door ajar scored 6, so both were
  **dropped**. On static footage only one frame per 10 s survives, so short events are never indexed.
- Scores are relative (best = 1.0), so the app always returns a confident #1 even when nothing happened.
- The reranker only reads text, and visual moments have none unless captions are on. The caption model
  (`meta-llama/llama-4-scout-17b-16e-instruct`) was retired by Groq in July 2026.

## 2. Goals, non-goals, anti-goals

**Goals**
- Event questions return the right moment as a time range, with the jump point within ±2 s of the event.
- When the event isn't in the video, the answer says so ("not found"), and may list possible matches.
- Works on fixed-camera CCTV (often silent, night/IR, small distant subjects) **and** handheld phone video.
  The app detects which one it got.
- Runs entirely on free tiers: one Groq key and one Jina key, as today. No paid API, no GPU.
- A clip under 10 minutes is searchable within a few minutes of upload (target ≤ 3 min, limited by
  free-tier rate limits). A question is answered in ≤ 8 s including the double-check.

**Non-goals**
- Long recordings (hours). They must not crash, but may be slow or truncated by the budget cap (§4.6).
- Live streams, multi-camera, user accounts, a hosted or shared instance, per-user quotas. One person,
  one machine, their own keys.
- Object tracking or counting ("how many people came in").
- Wall-clock times read from the CCTV overlay. Answers are in video time. (Possible later.)

**Anti-goals** (failure even if it "works")
- Confident wrong answers. A rejected candidate must never be presented as the answer.
- Quietly draining a user's Jina grant. The free tokens are a one-time grant per key that doesn't refill,
  so the app must spend them sparingly and log what it spends.
- Requiring a paid key, or the demo breaking because a preview model was renamed. Every AI step except
  the core embedding must degrade gracefully.

## 3. Approaches considered

| | Approach | Trade-off | Outcome |
|---|---|---|---|
| A | Find activity at upload, have a vision model describe each stretch, search the descriptions | Fast, cheap queries; misses anything the description left out | Kept as the base |
| B | Send the whole video plus each question to Gemini | Simplest and good at vague questions, but the free tier allows few calls a day, it adds a third provider, timestamps drift, and it reads as a thin wrapper | Rejected |
| C | **A, plus an AI double-check of the top matches at query time** | Most accurate, honest "not found"; 2–5 s slower per question, more to build | **Chosen by the owner** |
| – | Embed short video clips with Jina's video input | Unknown token cost per clip against a grant that never refills | Dropped |

## 4. Design

### 4.1 Indexing pipeline (per video, in the RQ worker)

1. **Probe**: unchanged.
2. **Sample frames** at 2 fps (`ANALYSIS_FPS`), saved at 640 px wide under
   `data/frames/{video_id}/`. These frames are kept: the double-check reuses them, and they're deleted
   with the video. A 10-minute clip is about 1,200 small JPEGs (~50 MB).
3. **Detect camera type** from a downscaled grayscale diff of consecutive frames (numpy, local, free).
   Most frame pairs nearly unchanged → `static`; otherwise `moving`. Stored in the video's stats.
4. **Find event windows** (local, no API calls):
   - *static*: compare each frame against a running background (median of recent frames), after blurring
     to suppress IR noise and compression artefacts. A frame is "active" when the changed area passes a
     small threshold, small enough to catch the cat case (start around 0.2 % of the frame and tune on the
     synthetic tests). Merge active frames closer than 2 s, pad each window by 1 s on each side, and split
     windows longer than 8 s into ≤ 8 s pieces. Also add one "context" window every 60 s of
     inactivity, so "what does the room look like" questions still have something to match.
   - *moving*: split at shot changes (a large jump in histogram or dhash distance), then split shots into
     ≤ 6 s windows.
5. **Describe each window**: send 3 frames (first, peak activity, last), labelled with their timestamps,
   to the Groq vision model with a prompt asking for one or two sentences on what *happens*: actions,
   changes, people, animals, vehicles, doors and windows, and readable on-screen text. If the call fails,
   keep the window without a description (it's still found by image similarity) and log a warning.
6. **Embed**: one text embedding of the description, and one image embedding of the peak frame. That's
   two Jina inputs per window, not one per frame.
7. **Speech**: unchanged (Whisper chunks and segments). It matters for phone videos; CCTV is usually silent.
8. **Store** one Qdrant point per window (§4.4) plus speech segments as today.

### 4.2 Search pipeline

1. **Rewrite the query** (one Groq text call, optional, on by default): turn the question into 2–3 short
   visual descriptions. For example, "when did the intruder break in" becomes "a person forcing open a
   door", "someone climbing in through a window", "a person entering at night". If it fails, use the
   original query alone.
2. **Retrieve**: for the original query and each rewrite, run the existing hybrid retrieval (dense + BM25,
   fused in Qdrant), then combine the lists with RRF. The `fusion.rrf` helper already exists and is
   currently unused.
3. **Rerank** text-bearing candidates with the Jina reranker, as today. Every event window now has text.
4. **Double-check** the top `VERIFY_TOP_N` (default 3) distinct candidates **in one Groq vision call**. For
   each candidate, build one contact-sheet image: up to 8 stored frames covering the window ± 1 s, in a grid,
   each stamped with its timestamp. Send the question and the 3 sheets. Ask for strict JSON per candidate:
   `{"candidate": n, "match": true|false, "timestamp": seconds|null, "explanation": "..."}`.
   One call per question keeps the free-tier request rate down. If the model's image limit is lower than
   the candidate count, verify as many as fit.
5. **Assemble the answer**:
   - `confirmed` results first, ordered by retrieval rank, using the model's timestamp (snapped to the
     nearest frame in the sheet, clamped to the window) as the jump point.
   - If nothing is confirmed: `found = false`. The rejected candidates are returned as `possible`, in a
     section the UI collapses.
   - If the double-check is off or fails (timeout, malformed JSON after one retry, model unavailable), the
     results are `unverified` and `found` is decided by the reranker's absolute score against a
     threshold (`UNVERIFIED_MIN_SCORE`, tuned on the eval set).
6. **Cache** each answer in Redis by (video_id, normalised query, mode) for 24 h, so re-asking a question
   (common while exploring a clip) costs no API calls.

Search modes stay selectable for the evaluation: `dense`, `hybrid`, `rerank`, plus the new default
`verify`.

### 4.3 API changes

- `SearchResult` gains `start`, `end` (the window), `timestamp` (jump point), and
  `verification: "confirmed" | "possible" | "unverified"`, plus `explanation: str | null`.
  `type` becomes `"event" | "speech"`.
- `SearchResponse` gains `found: bool`.
- `/status` stats gain `camera: "static" | "moving"`, `events_found`, and `api_calls` (Groq and Jina
  counts, plus estimated Jina tokens).
- A query that's blank after trimming returns a 422 validation error.
- The Qdrant collection becomes `video_moments_v3`. Videos indexed by older versions must be re-uploaded;
  this is a demo app, so no migration.

### 4.4 Stored point (Qdrant payload)

`video_id, kind ("event" | "speech"), start, end, peak, text (description or transcript), thumbnail,
camera`. Vectors: `dense` (the description text embedding, or the transcript embedding), `image` (the
peak-frame embedding, events only), and `bm25` (sparse). Retrieval prefetches both dense vectors plus
BM25 and fuses all three.

### 4.5 Frontend

- Each result shows its time range, a **Confirmed** or **Possible match** badge, and the one-line
  explanation. Clicking it jumps to the exact second, including clicking the same result twice (fixes the
  current re-seek bug).
- When nothing is found: "Not found in this video", with "Closest possibilities" collapsed underneath.
- The processing screen shows real stages ("Detecting activity", "Describing events 12/40"…) and, when
  done, "Fixed camera detected · 23 events found".
- The search suggestions become event examples ("someone opens the door", "a car arrives").
- A one-line privacy note at upload: footage is sent to Groq and Jina for analysis.

### 4.6 Free-tier budget

- Per 10-minute clip: at most `MAX_EVENTS_PER_VIDEO` (default 80) windows. Past that, the lowest-activity
  neighbouring windows are merged. Estimate for a busy clip: ~80 Groq vision calls, ~160 Jina inputs, plus
  Whisper chunks.
- Per question: at most 1 rewrite call, 1–4 embedding calls, 1 rerank call, 1 vision call. Cached repeats
  cost 0.
- Groq calls go through a simple in-process rate limiter, on top of the existing 429 backoff. The worker
  (indexing) and the API (search) are separate processes, so each gets its own share of the budget
  (`GROQ_INDEX_RPM`, `GROQ_SEARCH_RPM`). Because it's single-user, nothing needs to be shared through Redis. Live search uses a short retry budget (2 attempts, ≤ 5 s); indexing keeps the long one.
- Every model ID is an environment variable. At build time, check Groq's current vision and text model
  IDs against its models API, since the vision model is listed as "preview".

### 4.7 Evaluation

- `eval/queries.json` supports **negative** cases (`"relevant": []`: the event isn't in the video).
- New metrics: precision of `found=true` answers, the false-alarm rate on negatives, and the median error
  between the jump point and the labelled event start. These are reported for all four modes.
- The owner labels a small set: about 5 CCTV clips and 3 phone clips, roughly 30 queries including
  negatives. The README's empty results table gets filled from it.

## 5. Phase 0: fixes from the 2026-12-15 review (before the feature)

These are small and independent, and they make CI green before the feature work starts:

- A pytest `pythonpath` config, so `pytest -q` works in CI.
- Upgrade Next.js to the latest patched 16.x, and fix the other `npm audit` findings.
- Pin backend dependencies (move to `pyproject.toml` with a lock file).
- Remove stale copy: "Gemini AI", "Semantic Video Search", the boilerplate frontend README, unused SVGs.
- 503 instead of 500 when Redis is down.
- Deleting a video cancels its job and removes its status record and stored frames.
- A failed job shows a retry/upload-again action, and polling stops on 404.
- Real upload progress (XHR), and the size limit read from the backend.
- Bind Redis and Qdrant to `127.0.0.1` in docker-compose.
- `job_queue.py` tests.
- Fix the frontend lint warnings, the `NaN%` progress bar, and add `aria-label`s.

## 6. Constraints

- Only Groq and Jina keys, both free. Local processing uses FFmpeg, Pillow and numpy only. OpenCV stays
  out unless a step turns out to need it.
- Python 3.11+, FastAPI, RQ, Qdrant, Next.js. This is an evolution of the existing code, not a rewrite.
- Tests need no keys and no network: fake AI provider, in-memory Qdrant, synthetic test videos made with
  FFmpeg/Pillow, including "object appears at t=12 s" and "door region changes at t=20 s".
- No git commit or push without the owner's explicit go-ahead.

## 7. Decisions made after the builder review (builder calls, owner may override)

1. **Speech results are not visually double-checked.** The vision call only receives `event` candidates.
   Speech candidates are judged by the Jina reranker's absolute score against `SPEECH_MIN_SCORE` and get
   `verification: "unverified"`. `found` is true if any event is `confirmed` **or** any speech result
   passes its threshold. `VERIFY_TOP_N` counts event candidates only.
2. **Budget cap = stop, and say so; windows never grow.** Windows stay ≤ 8 s (the ±2 s goal depends on it).
   `MAX_EVENTS_PER_VIDEO` (default 80) is a fixed total, not per minute. Windows are processed in time order.
   Once the cap is reached, indexing stops describing new windows. The video's stats record
   `indexed_until` (seconds), the status screen shows "Indexed 0:00–12:30 of 45:00", and a `found=false`
   answer says "not found in 0:00–12:30" rather than "not in this video". `SearchResponse` gains
   `indexed_until: float | null`.
3. **`found` per mode:** `dense` and `hybrid` are baselines and always report `found = (results non-empty)`.
   Found-precision and the false-alarm rate are reported for `rerank` and `verify` only. Recall@k, MRR and
   jump-point error are reported for all four.
4. **The first plan task is a vision-model spike.** With the owner's real Groq key, confirm a current
   free Groq vision model that accepts ≥ 3 images per request, returns usable JSON, and accepts the
   contact-sheet size (shrink sheets until it does). If none works, stop and bring it back to the owner
   before building §4.1 step 5 or §4.2 step 4.
5. **Phase 0 ships first, as its own change**, so CI is green before feature work. The Next.js upgrade
   stays within 16.x (latest patched release); breaking frontend changes are out of scope. Deleting a
   video's stored frames is added in the feature work, since `data/frames/` doesn't exist before it.

6. **Single-user, local deployment (owner's decision).** No shared rate limiting, no upload quotas, and no
   handling of daily limits beyond clear error messages: when Groq or Jina reports a daily or quota limit,
   the job fails with "Groq daily limit reached, try again tomorrow or use another key", not a generic
   error. The README gets a short screen-recorded demo (GIF or video link) near the top.

## 8. Left to the builder

The exact motion and shot thresholds (tune on synthetic and real clips), the contact-sheet layout, the
prompt wording, and the rate-limiter implementation. Also whether reranking and verification share one
candidate list or the reranker trims it first.
