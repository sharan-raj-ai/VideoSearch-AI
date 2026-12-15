# Event Search Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let a user ask for events ("when was the door opened") in their own CCTV or phone clip and jump to the confirmed moment, or get an honest "not found", using only free Groq and Jina keys.

**Architecture:**
- **Indexing:** frames are sampled at 2 fps and kept on disk. Local numpy code classifies the camera as static or moving and cuts the video into event windows of 8 s or less. Groq vision describes each window, and Jina embeds the description and the peak frame.
- **Search:** the question is rewritten into visual paraphrases. Each paraphrase gets hybrid retrieval (text-dense + image-dense + BM25), and the lists are fused with RRF. Jina reranks the text, then one Groq vision call double-checks the top 3 event windows using timestamped contact sheets.

**Tech Stack:** Python 3.11+, FastAPI, RQ/Redis, Qdrant (`qdrant-client`), numpy, Pillow, FFmpeg, httpx + tenacity · Next.js 16, Vitest.

**Spec:** `docs/superpowers/specs/2026-12-15-event-search-design.md`. Read it first. Section numbers (§) below refer to it.

**Prerequisite:** `docs/superpowers/plans/2026-12-15-phase0-hardening.md` is complete: uv, pyproject and fakeredis are set up, the Vitest suite exists, and CI is green.

## Global Constraints

- **Git:** work happens on the local branch `feature/event-search`. The owner approved local commits (2026-12-15), so a "Checkpoint" step means: commit the task's changes on this branch. **Never push**; pushing needs the owner's explicit go-ahead.
- Only Groq and Jina keys, both free tier. Local processing uses FFmpeg, Pillow and numpy only, with no OpenCV and no GPU.
- Tests need no API keys and no network: the `FakeAI` provider, in-memory Qdrant, `httpx.MockTransport`, fakeredis, and synthetic videos made with Pillow + FFmpeg.
- Every model ID is an environment variable. Every AI step except embedding degrades gracefully: describe → no description; rewrite → original query only; verify → `unverified`.
- Fixed copy:
  - `"Groq daily limit reached, try again tomorrow or use another key"`
  - `"Jina free token balance used up, create a new free key at https://jina.ai"`
  - `"Not found in this video"`
  - `"Not found in {start}–{end}"` (partial coverage, as `m:ss`)
  - `"Footage is sent to Groq and Jina for analysis."`
- Settings (in `src/config.py`, defaults as listed):

  | Setting | Default |
  |---|---|
  | `ANALYSIS_FPS` | 2.0 |
  | `ANALYSIS_FRAME_WIDTH` | 640 |
  | `MOTION_PIXEL_DELTA` | 25 |
  | `MOTION_AREA_THRESHOLD` | 0.002 |
  | `WINDOW_MERGE_GAP` | 2.0 |
  | `WINDOW_PAD` | 1.0 |
  | `STATIC_MAX_WINDOW` | 8.0 |
  | `MOVING_MAX_WINDOW` | 6.0 |
  | `CONTEXT_EVERY` | 60.0 |
  | `SHOT_CUT_THRESHOLD` | 0.5 |
  | `MAX_EVENTS_PER_VIDEO` | 80 |
  | `GROQ_VISION_MODEL` | from Task 1 |
  | `GROQ_TEXT_MODEL` | `openai/gpt-oss-20b` (confirm in Task 1) |
  | `ENABLE_QUERY_REWRITE` | true |
  | `ENABLE_VERIFICATION` | true |
  | `VERIFY_TOP_N` | 3 |
  | `SHEET_MAX_FRAMES` | 8 |
  | `SPEECH_MIN_SCORE` | 0.3 |
  | `UNVERIFIED_MIN_SCORE` | 0.3 |
  | `GROQ_INDEX_RPM` | 20 |
  | `GROQ_SEARCH_RPM` | 10 |
  | `ANSWER_CACHE_TTL` | 86400 |
  | `COLLECTION_NAME` | `video_moments_v3` |

  Remove `FRAME_DEDUP_THRESHOLD`, `FRAME_MAX_GAP_SECONDS`, `FRAME_EXTRACTION_FPS`, `ENABLE_FRAME_CAPTIONS` and `CAPTION_MODEL`.

## Review Focus

1. **A clip with no motion at all** (an empty room). Only context windows are produced. Any event query returns `found=false` without crashing. (Task 3)
2. **A very short clip** (under 1 s, a single frame). Windows are clamped to `[0, duration]`, and the contact sheet works with one frame. (Tasks 3 and 5)
3. **Noisy night/IR footage**, where sensor noise changes every frame slightly. Noise alone must not mark frames as active. (Task 3)
4. **The vision model returns broken output**: malformed JSON, fewer verdicts than candidates, or a timestamp outside the window. The call is retried once, then results fall back to `unverified`, and timestamps are clamped. (Tasks 5 and 8)
5. **Portrait phone video** (1080×1920). Frames, contact sheets and thumbnails keep their aspect ratio, and the sheet stays under 4 MB as base64. (Tasks 2 and 5)

---

### Task 1: Model check (a gate: stop if it fails)

**Files:**
- Create: `backend/src/doctor.py`, run as `uv run python -m src.doctor`
- Test: `backend/tests/test_doctor.py`

**Interfaces:**
- Produces:
  - `check_models(settings, http: httpx.Client) -> list[CheckResult]`
  - `@dataclass CheckResult(name: str, ok: bool, detail: str)`
  - The checks: Groq key valid; `GROQ_TEXT_MODEL` listed in `GET https://api.groq.com/openai/v1/models`; `GROQ_VISION_MODEL` accepts 3 images (each a 1280×720 JPEG) in one request with `response_format={"type": "json_object"}` and returns parseable JSON; Jina embedding and rerank each return 200.
  - The command prints one ✓/✗ line per check and exits with code 1 if any check fails. It's also documented in the README as "check your keys".

- [ ] **Step 1: Write tests** using `httpx.MockTransport`: all endpoints OK gives every `ok`; Groq returns 404 for the vision model gives `ok=False` with the model name in `detail`; a missing key gives `ok=False` with `"GROQ_API_KEY is not set"`.
- [ ] **Step 2: Run them.** Expected: they fail. Then implement, and run until they pass.
- [ ] **Step 3: Owner run.** Ask the owner to run `! cd backend && uv run python -m src.doctor` with their real keys. List the vision-capable models from the `/models` output (fields `id` and capabilities, or the vision model named in Groq's docs) and choose the default `GROQ_VISION_MODEL`.
- [ ] **Step 4: Gate.**
  - If no free Groq model passes the 3-image JSON check, **stop** and report to the owner (§7.4).
  - If one passes with fewer images, set `VERIFY_TOP_N` to that number and note it.
  - Record the result in the config defaults.
- [ ] **Step 5: Checkpoint.**

### Task 2: Settings, frame storage, rate limiting, and quota errors

**Files:**
- Modify: `backend/src/config.py`, `backend/src/video_processor.py`, `backend/src/ai_service.py`, `backend/.env.example`
- Create: `backend/src/ratelimit.py`
- Test: `backend/tests/test_pipeline.py`, `backend/tests/test_ai_service.py`, `backend/tests/test_ratelimit.py`

**Interfaces:**
- Produces:
  - `Settings` holds every setting in the Global Constraints, and `Settings.frames_dir(video_id) -> Path` returns `data/frames/{video_id}`.
  - `VideoProcessor.extract_frames(video_path, out_dir) -> list[tuple[float, str]]`: samples at `ANALYSIS_FPS` and scales to `ANALYSIS_FRAME_WIDTH` wide while keeping the aspect ratio (`scale=W:-2`). Timestamps are `(index - 1) / fps`.
  - `frames_between(frames_dir: Path, start: float, end: float, fps: float) -> list[tuple[float, str]]`: reads the frame index back from the file name.
  - `RateLimiter(rpm: int)` with `.acquire() -> None`. It blocks until a slot is free, is thread-safe, and takes an injectable `clock` and `sleep` for tests.
  - `QuotaExceededError(AIServiceError)`. It's raised, without retrying, when Groq returns 429 with `"per day"` in the error message, or when Jina returns 402, or 403 with `"balance"` in the body. The message is the fixed copy for that provider.
  - `AIService(settings, client, *, groq_rpm: int, fast_retry: bool = False)`. `fast_retry` uses 2 attempts and at most 5 s, for the API process.
  - `AIService.usage() -> dict[str, int]` returns the counters `groq_vision`, `groq_text`, `groq_whisper`, `jina_embed_inputs`, `jina_rerank`, and `jina_tokens` (summed from `usage.total_tokens` in Jina responses).
  - Delete `select_distinct_frames`, `dhash` and `hamming`, and their tests.

- [ ] **Step 1: Write the failing tests.**
  - `test_extract_frames_2fps_keeps_aspect`: a 3 s synthetic portrait video (360×640) gives 6 frames at `[0.0, 0.5, …, 2.5]`, each 640 px wide and roughly 1138 px tall.
  - `test_frames_between_inclusive`.
  - `test_rate_limiter_spaces_calls`: with `rpm=60` and a fake clock, the 61st `acquire` within 60 s sleeps.
  - `test_groq_daily_limit_raises_quota_error_without_retry`: a mock 429 with body `{"error": {"message": "Rate limit reached ... requests per day (RPD) ..."}}` raises `QuotaExceededError` with the exact Groq copy, after exactly 1 HTTP call.
  - `test_groq_per_minute_429_still_retries`.
  - `test_jina_402_raises_quota_error`.
  - `test_usage_counts_jina_tokens`.
- [ ] **Step 2: Run them.** Expected: they fail.
- [ ] **Step 3: Implement.** Keep the existing `_is_retryable`, but check for quota errors first.
- [ ] **Step 4: Verify.** `uv run pytest -q`. Expected: everything passes.
- [ ] **Step 5: Checkpoint.**

### Task 3: Activity detection for static cameras

**Files:**
- Create: `backend/src/activity.py`, `backend/tests/test_activity.py`, `backend/tests/synthetic.py` (helpers that build synthetic videos and frames)

**Interfaces:**
- Produces:
  - `@dataclass Window(start: float, end: float, peak: float, activity: float, context: bool = False)`
  - `load_gray(path: str) -> np.ndarray`: 160×90 grayscale float32, with a 3×3 box blur.
  - `classify_camera(grays: list[np.ndarray], pixel_delta: int) -> Literal["static", "moving"]`: a pair of consecutive frames counts as "moving" when more than 10 % of pixels change by more than `pixel_delta`. The video is `static` if at least 70 % of pairs are not moving.
  - `static_windows(times: list[float], grays: list[np.ndarray], duration: float, s: Settings) -> list[Window]`
  - `synthetic.make_frames(tmp, n, size, events: list[tuple[float, Callable[[ImageDraw], None]]], noise: int = 0, fps=2.0) -> list[tuple[float, str]]` and `synthetic.make_video(...)` (the same frames encoded with FFmpeg).

  The algorithm, which the tests alone don't fully determine:
  ```
  bg = running median of the previous min(10, i) frames (frame 0 has bg = itself)
  change[i] = mean(|gray[i] - bg| > pixel_delta)
  active[i] = change[i] >= MOTION_AREA_THRESHOLD
  runs of active frames → merge runs with gap < WINDOW_MERGE_GAP → pad by WINDOW_PAD
    → clamp to [0, duration] → split into pieces <= STATIC_MAX_WINDOW
  peak = time of max change in the piece; activity = that max
  for each stretch of >= CONTEXT_EVERY s with no window: add Window(t, t, t, 0.0, context=True)
    every CONTEXT_EVERY s (first one at the stretch start)
  ```

- [ ] **Step 1: Write the failing tests** with a 768×432 textured background.
  - `test_cat_on_sill_is_detected`: a 45×30 px dark ellipse visible from t = 12.0 to 13.0 in a 30 s clip gives exactly one non-context window containing 12.0–13.0, with `peak` in [12.0, 13.0]. This is the case the old dedup dropped.
  - `test_door_ajar_detected`: a 25×260 dark strip from t = 20 s onward gives a window starting between 18.5 and 20.0.
  - `test_ir_noise_not_active`: noise ±12 on every frame and no event give zero non-context windows.
  - `test_no_motion_gives_only_context_windows`: a 150 s static clip gives context windows at about 0, 60 and 120, all with `context=True`.
  - `test_long_activity_split_into_8s_pieces`: 20 s of continuous motion gives pieces of 8 s or less that cover it without gaps.
  - `test_single_frame_clip`: duration 0.4 and one frame gives exactly one context window at 0.0, with no errors.
  - `test_classify_static_vs_moving`: the background with a small event gives `static`; a sequence of frames each shifted by 20 px gives `moving`.
- [ ] **Step 2: Run them.** Expected: they fail.
- [ ] **Step 3: Implement.** Tune the thresholds only within the spec's intent. If a default must change, update the Global Constraints table and tell the owner.
- [ ] **Step 4: Verify.** `uv run pytest tests/test_activity.py -q`. Expected: everything passes.
- [ ] **Step 5: Checkpoint.**

### Task 4: Moving-camera windows and the budget cap

**Files:**
- Modify: `backend/src/activity.py`, `backend/tests/test_activity.py`

**Interfaces:**
- Produces:
  - `moving_windows(times, grays, duration, s) -> list[Window]`: a cut happens where the L1 distance between consecutive 32-bin normalised histograms is above `SHOT_CUT_THRESHOLD`. Each shot is split into pieces of `MOVING_MAX_WINDOW` or less, with `peak` at the middle of each piece.
  - `apply_budget(windows: list[Window], max_events: int, duration: float) -> tuple[list[Window], float]` keeps windows in time order up to `max_events`. It returns `(kept, indexed_until)`, where `indexed_until` is the `end` of the last kept window if anything was dropped, and `duration` otherwise.
  - `find_windows(frames: list[tuple[float, str]], duration: float, s: Settings) -> tuple[Literal["static","moving"], list[Window], float]`: classifies the camera, builds the windows, and applies the budget.
- [ ] **Step 1: Write the failing tests.**
  - `test_shot_cut_splits`: 6 s of a dark scene, then 6 s of a bright scene, with frames shifted by 20 px, gives a cut at about 6.0 and no window spanning it.
  - `test_moving_pieces_max_6s`.
  - `test_budget_truncates_in_time_order`: 100 windows with `max_events=80` gives 80 windows and `indexed_until == windows[79].end`.
  - `test_budget_no_truncation_returns_duration`.
- [ ] **Step 2: Run, implement, and verify** with `uv run pytest tests/test_activity.py -q`. Expected: everything passes.
- [ ] **Step 3: Checkpoint.**

### Task 5: Contact sheets and the vision/text AI methods

**Files:**
- Create: `backend/src/contact_sheet.py`, `backend/src/verify.py`, `backend/tests/test_contact_sheet.py`, `backend/tests/test_verify.py`
- Modify: `backend/src/ai_service.py` (methods and the `AIProvider` protocol), `backend/tests/conftest.py` (`FakeAI`), `backend/tests/test_ai_service.py`

**Interfaces:**
- Produces:
  - `make_contact_sheet(frames: list[tuple[float, str]], dest: Path, max_frames: int) -> Path`. If there are more than `max_frames` frames, it picks evenly spaced ones. Cells are 320 px wide and keep the aspect ratio, in a grid of 4 columns (or fewer if there are fewer frames). Each cell is stamped with `"{i+1} · {m:ss.s}"` in its top-left corner, white text on a black box. The output is a JPEG at quality 80 and must be under 3 MB.
  - `@dataclass Verdict(candidate: int, match: bool, timestamp: float | None, explanation: str)`
  - `parse_verdicts(raw: str, n: int) -> list[Verdict] | None`: returns `None` if the JSON is malformed or contains none of candidates `1..n`. Candidates that are missing come back as `match=False`. It accepts either `{"verdicts": [...]}` or a bare list.
  - `AIProvider` gains:
    - `describe_window(frames: list[tuple[float, str]]) -> str` (3 images)
    - `rewrite_query(query: str) -> list[str]` (2–3 paraphrases; an empty list on failure)
    - `verify(question: str, sheets: list[str]) -> str` (returns the raw text; the caller parses it)
  - Prompts live as module constants in `ai_service.py`. `VERIFY_PROMPT` must say: candidates are numbered 1..n in image order; frames are labelled with their time; answer only with JSON `{"verdicts": [{"candidate", "match", "timestamp", "explanation"}]}`; `timestamp` is the label time of the frame where the event happens; mark `match=false` when unsure.
  - `FakeAI` gains `descriptions: dict[float, str]` (keyed by peak time), `rewrites: dict[str, list[str]]`, `verify_reply: str | Exception`, and per-method call counters.
- [ ] **Step 1: Write the failing tests.**
  - `test_sheet_single_frame`.
  - `test_sheet_portrait_under_limit`: 8 portrait frames at 640×1138 give a file under 3 MB, and the decoded width is 1280 or less.
  - `test_sheet_samples_evenly`: 20 frames with `max_frames=8` gives 8 stamped cells (count the cells from the image size).
  - `parse_verdicts` cases: valid; malformed JSON gives `None`; a missing candidate gives `match=False`; a bare list is accepted.
  - The AI service through MockTransport:
    - `describe_window` sends 3 `image_url` parts and returns the stripped text;
    - `rewrite_query` parses a JSON list and returns `[]` on a 500 error;
    - `verify` sends `len(sheets)` images and `response_format=json_object`.
- [ ] **Step 2: Run, implement, and verify.** `uv run pytest -q`. Expected: everything passes.
- [ ] **Step 3: Checkpoint.**

### Task 6: Vector store v3 and multi-vector retrieval

**Files:**
- Modify: `backend/src/vector_db.py`, `backend/tests/test_search.py`, `backend/tests/test_api.py` (the fixtures use the new `Moment`)

**Interfaces:**
- Produces:
  - `Moment(video_id, kind: Literal["event","speech"], start, end, peak, text: str | None, text_vector: list[float] | None, image_vector: list[float] | None, thumbnail: str | None, camera: str | None, id=uuid4)`. Its payload holds `video_id, kind, start, end, peak, text, thumbnail, camera`. Vectors are named `dense` (from text_vector), `image` and `bm25` (from text); any of them may be absent.
  - `VectorDB.candidates(video_id, query_vector, sparse_query, limit, *, use_sparse: bool) -> list[dict]`: prefetches `dense`, `image`, and `bm25` (when `use_sparse` is true and there are indices), fused with server-side RRF. Each prefetch is filtered to the video, and BM25 uses `score_threshold=1e-6`, as today.
  - The collection has two dense vectors of size `embedding_dimension` (cosine), plus the sparse `bm25` with IDF. It keeps the keyword payload indexes on `video_id` and `kind`.
- [ ] **Step 1: Write the failing tests.**
  - `test_event_found_by_image_vector_only`: an event with no text, whose image vector equals the query vector, is retrieved.
  - `test_event_found_by_bm25_on_description`.
  - `test_other_video_never_returned`.
  - `test_delete_video_removes_all_kinds`.
- [ ] **Step 2: Run, implement, and verify.** Expected: everything passes.
- [ ] **Step 3: Checkpoint.**

### Task 7: Indexing pipeline

**Files:**
- Modify: `backend/src/worker.py`, `backend/src/main.py` (DELETE also removes `frames_dir`), `backend/tests/test_pipeline.py`

**Interfaces:**
- Consumes: `extract_frames`, `find_windows`, `frames_between`, `describe_window`, `embed_texts`, `embed_images`, `Moment`, `VectorDB.upsert`, `AIService.usage()`.
- Produces: `process_video` builds `AIService(groq_rpm=GROQ_INDEX_RPM)`, with the long retry policy. `index_video(...)` keeps its signature and returns stats `{"camera": str, "events_found": int, "speech_segments": int, "indexed_until": float, "duration": float, "frames_sampled": int, "api_calls": dict[str, int]}`. `JobStatusResponse.stats` becomes `dict[str, Any] | None`.

  The steps and their progress stages, in order:

  | Progress | Stage |
  |---|---|
  | 0.05 | `"probing"` |
  | 0.10 | `"sampling frames"` |
  | 0.15 | `"detecting activity"` |
  | 0.15 → 0.75 | `"describing events {i}/{n}"` |
  | 0.80 | `"transcribing audio"` |
  | 1.0 | `"completed"` |

  - For each window: pick 3 frames (start, peak, end; deduplicated, so a context window sends 1 frame) and call `describe_window`. On an `AIServiceError` other than `QuotaExceededError`, keep the window without a description and log a warning. On `QuotaExceededError`, let it propagate: the job fails with that message.
  - Batch embeddings: descriptions with `embed_texts`, and peak frames with `embed_images`, in batches of `embedding_batch_size`. Upsert after each batch.
  - The frames in `frames_dir` are **kept**. Only `temp/{video_id}/audio` is cleaned up.
- [ ] **Step 1: Write the failing tests** (`FakeAI` plus synthetic videos made with FFmpeg).
  - `test_index_static_clip_finds_event`: a 20 s clip with an object appearing at t = 8 s gives `camera == "static"`, at least one event point with `start <= 8 <= end`, and that event's text equals the FakeAI description.
  - `test_describe_failure_keeps_window`.
  - `test_quota_error_fails_job_with_message`.
  - `test_frames_kept_after_indexing`.
  - `test_delete_removes_frames_dir`.
  - `test_stats_contains_api_calls`.
- [ ] **Step 2: Run, implement, and verify.** `uv run pytest -q`. Expected: everything passes.
- [ ] **Step 3: Checkpoint.**

### Task 8: Search: rewrite, fuse, rerank, double-check, assemble

**Files:**
- Modify: `backend/src/search.py`, `backend/src/verify.py`
- Test: `backend/tests/test_search.py`, `backend/tests/test_verify.py`

**Interfaces:**
- Consumes: `VectorDB.candidates`, `fusion.rrf` and `order_by_score`, `AIProvider.rewrite_query` / `rerank` / `verify`, `make_contact_sheet`, `frames_between`, `parse_verdicts`.
- Produces:
  - `Hit(kind, start, end, timestamp, text, thumbnail, verification: Literal["confirmed","possible","unverified"], explanation: str | None, score: float)`
  - `SearchOutcome(hits: list[Hit], found: bool, indexed_until: float | None, degraded: bool)`
  - `search_video(query, video_id, top_k, db, ai, settings, mode="verify", indexed_until=None) -> SearchOutcome`

  What each mode does:

  | Mode | Rewrite | Sparse | Rerank | Verify | `found` |
  |---|---|---|---|---|---|
  | `dense` | no | no | no | no | `len(hits) > 0` |
  | `hybrid` | no | yes | no | no | `len(hits) > 0` |
  | `rerank` | yes | yes | yes | no | event rerank score ≥ `UNVERIFIED_MIN_SCORE`, or speech ≥ `SPEECH_MIN_SCORE` |
  | `verify` | yes | yes | yes | top `VERIFY_TOP_N` events | any `confirmed`, or speech ≥ `SPEECH_MIN_SCORE`; if verification failed, the `rerank` rule |

  Assembly:
  - Fuse the candidate lists for `[query, *rewrites]` with `rrf`.
  - Reranking keeps image-only events in their slots, as today's `_rerank_text_slots` does, but it now also returns `scores: dict[id, float]`.
  - Dedupe within 2 s per kind.
  - Verify: build one sheet per candidate from `frames_between(window ± 1 s)`, make one `ai.verify` call, and on `parse_verdicts` returning `None` retry once, then fall back (`degraded=True`).
  - A confirmed timestamp snaps to the nearest sheet frame and is clamped to `[start, end]`.
  - Order: confirmed events, then speech results that pass the threshold, then the rest (`possible` if they were verified and rejected, otherwise `unverified`), cut to `top_k`.
  - `score` keeps today's rank-relative meaning.

- [ ] **Step 1: Write the failing tests** (`FakeAI`, in-memory DB, and a frames dir with synthetic frames).
  - `test_rewrite_recovers_abstract_query`: the query "intruder" matches nothing directly, the FakeAI rewrite maps it to "person forces door", and the event with that description comes back first.
  - `test_verify_confirms_and_sets_timestamp`: the reply confirms candidate 1 at 12.5. The hit is `confirmed`, `timestamp == 12.5`, and `found` is true.
  - `test_verify_rejects_all_not_found`: every verdict is `match=false`. `found` is false and the hits are all `possible`.
  - `test_verify_timestamp_outside_window_clamped`.
  - `test_verify_malformed_twice_degrades`: there are exactly 2 verify calls, `degraded` is true, the hits are `unverified`, and `found` follows the rerank rule.
  - `test_verify_disabled_uses_rerank_threshold`.
  - `test_speech_not_sent_to_verify_and_passes_threshold`: a speech candidate with rerank score 0.8 is never in the verify call and makes `found` true.
  - `test_dense_mode_found_iff_hits`.
  - `test_static_no_motion_clip_not_found`: only context windows exist and verify rejects them, so `found` is false.
- [ ] **Step 2: Run, implement, and verify.** `uv run pytest -q`. Expected: everything passes.
- [ ] **Step 3: Checkpoint.**

### Task 9: API, answer cache, and status

**Files:**
- Create: `backend/src/cache.py`
- Modify: `backend/src/main.py`, `backend/src/models.py`, `backend/tests/test_api.py`

**Interfaces:**
- Produces:
  - `AnswerCache(redis)` with `.get(video_id, mode, top_k, query) -> dict | None`, `.put(..., value: dict, ttl)` and `.drop_video(video_id)`. The key is `answer:{video_id}:{mode}:{top_k}:{sha1(" ".join(query.lower().split()))}`. Degraded outcomes are never cached.
  - `SearchMode` gains `"verify"`, which is the default when `ENABLE_VERIFICATION` is on (otherwise `"rerank"`).
  - `SearchResult`: `kind: "event"|"speech"`, `start`, `end`, `timestamp`, `score`, `verification`, `explanation`, `thumbnail_url`, `text`.
  - `SearchResponse`: `query`, `video_id`, `mode`, `found`, `indexed_until`, `duration`, `results`, `total_results`.
  - `/search` reads `indexed_until` from the job stats and returns it **only when indexing was truncated** (`indexed_until < duration`); otherwise it's `null`. The response also gains `duration: float | null`. The API process builds `AIService(fast_retry=True, groq_rpm=GROQ_SEARCH_RPM)`. `QuotaExceededError` maps to 429 with the fixed copy. DELETE calls `cache.drop_video`.
- [ ] **Step 1: Write the failing tests.**
  - `test_search_response_shape` (every field present).
  - `test_repeat_query_served_from_cache` (FakeAI's verify is called once across two identical requests, including ones differing only in case or whitespace).
  - `test_degraded_not_cached`.
  - `test_delete_drops_cache`.
  - `test_quota_error_is_429_with_copy`.
  - `test_status_exposes_camera_events_indexed_until`.
- [ ] **Step 2: Run, implement, and verify.** Expected: everything passes.
- [ ] **Step 3: Checkpoint.**

### Task 10: Evaluation

**Files:**
- Modify: `backend/src/evaluation.py`, `backend/eval/run_eval.py`, `backend/eval/queries.example.json`, `backend/tests/test_evaluation.py`

**Interfaces:**
- Produces:
  - `found_precision(outcomes: list[tuple[bool, bool]]) -> float`, where each pair is `(found, has_relevant)`. It's the share of `found=True` answers whose top hit is relevant; the caller passes `has_relevant = top hit is relevant`.
  - `false_alarm_rate(found_on_negatives: list[bool]) -> float`
  - `median_jump_error(errors: list[float]) -> float | None`: the error is `|timestamp - nearest window start|` for relevant top hits.
  - `run_eval` runs all four modes and prints the columns `Mode | Recall@1 | Recall@5 | MRR | Jump error | Found precision | False alarms | Median latency`, with "–" in the found columns for `dense` and `hybrid`.
  - The example file has one negative case (`"relevant": []`).
- [ ] **Step 1: Write the failing tests** for each metric, including empty inputs (0.0 or `None`, never a `ZeroDivisionError`), and the recall functions ignoring negative cases.
- [ ] **Step 2: Run, implement, and verify.** Expected: everything passes.
- [ ] **Step 3: Checkpoint.**

### Task 11: Frontend

**Files:**
- Modify: `frontend/src/types/api.ts`, `frontend/src/components/{SearchResults,ProcessingStatus,SearchBar,VideoUploader}.tsx`, `frontend/src/app/page.tsx`
- Test: `frontend/src/components/__tests__/{SearchResults,ProcessingStatus}.test.tsx`

**Interfaces:**
- Consumes: the API shapes from Task 9 and the stage strings from Task 7.
- Produces:
  - `SearchResults` props are `{ response: SearchResponse; onSeek: (t: number) => void }`.
  - It renders the confirmed and passing results as a list. Each row shows the time range `m:ss–m:ss`, a "Confirmed" (green), "Possible match" or "Unverified" badge, the explanation or text, and the thumbnail.
  - When `found` is false: a heading with the fixed "Not found" copy (the partial form `Not found in 0:00–{indexed_until}` when `indexed_until` is not null), and a collapsed `<details>` element "Closest possibilities" holding the rest.
  - `ProcessingStatus` shows the backend `stage` string verbatim as the current step, and on completion `"{Fixed camera|Moving camera} detected · {n} events found"`, plus `"Indexed {0:00–m:ss} of {m:ss}"` when truncated.
  - The suggestions become `["someone opens the door", "a person walks in", "a car arrives", "lights turn on"]`.
  - `VideoUploader` shows the fixed privacy line under the dropzone.
- [ ] **Step 1: Write the failing tests.**
  - Confirmed results render the badge and the range, and clicking calls `onSeek(timestamp)`.
  - `found=false` renders "Not found in this video", with possibilities inside a closed `<details>`.
  - The partial-coverage copy.
  - The completion summary line.
- [ ] **Step 2: Run, implement, and verify.** `npm test`, `npm run lint`, `npm run build`. Expected: everything passes.
- [ ] **Step 3: Checkpoint.**

### Task 12: Docs, real-key end-to-end check, and the demo

**Files:**
- Modify: `README.md`, `backend/.env.example`, `docker-compose.yml` (only if the env vars changed)

- [ ] **Step 1: Update the README.**
  - Rewrite the mermaid diagram (motion detection → describe → embed; rewrite → hybrid → rerank → double-check).
  - Update "Design choices" with the new reasoning, and "Limitations" with the single-user design, free-tier daily limits, and the one-time Jina grant.
  - Add `python -m src.doctor` to the quick start, the privacy note, the new eval table columns, and the test count.
  - Add a placeholder `![Demo](docs/demo.gif)` near the top for the owner's recording.
- [ ] **Step 2: Verify everything.** Run `uv run ruff check . && uv run ruff format --check . && uv run pytest -q`, then `npm run lint && npm test && npm run build`. Expected: everything passes.
- [ ] **Step 3: End-to-end with real keys** (the owner runs it). Start `docker compose up --build`, upload a short CCTV clip and a phone clip, and ask 3 event questions and 1 question whose answer isn't there. Report what came back, how long it took, and the `api_calls` from the stats.
- [ ] **Step 4: Ask the owner to label clips** for `eval/queries.json` (about 30 queries over 5 CCTV and 3 phone clips, including negatives). Run `uv run python -m eval.run_eval eval/queries.json`, paste the table into the README, and tune `UNVERIFIED_MIN_SCORE` and `SPEECH_MIN_SCORE` if the false-alarm rate is above 10 %.
- [ ] **Step 5: Checkpoint.** Show the owner the full feature summary and ask before committing or pushing.
