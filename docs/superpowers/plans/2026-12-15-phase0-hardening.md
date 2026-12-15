# Phase 0: Hardening Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix every issue in the 2026-12-15 review that the spec lists in §5, so CI is green and the repo is credible before the event-search work starts.

**Architecture:** Targeted fixes to the existing FastAPI backend, Next.js frontend, Docker and CI files. There are no new features. Packaging moves to `pyproject.toml` with a `uv.lock`, and the frontend gets a small Vitest suite.

**Tech Stack:** Python 3.11+, FastAPI, RQ/Redis, Qdrant, pytest, fakeredis, uv · Next.js 16.x, React 19, Vitest, Testing Library.

**Spec:** `docs/superpowers/specs/2026-12-15-event-search-design.md` (§5 and §7.5)

## Global Constraints

- **Git:** work happens on the local branch `feature/event-search`. The owner approved local commits (2026-12-15), so a "Checkpoint" step means: commit the task's changes on this branch. **Never push**; pushing needs the owner's explicit go-ahead.
- Next.js stays on 16.x: the latest patched release, with no breaking frontend changes (§7.5).
- Tests need no API keys and no network.
- Python 3.11 is the minimum version, and CI tests on 3.11 and 3.12.
- `ruff check`, `ruff format --check`, `pytest -q`, `npm run lint`, `npm test` and `npm run build` must all pass at the end of every task.

## Review Focus

1. **Redis stops while the API is running**, not just at startup. `/upload` and `/status` should return 503 "Job queue unavailable", not a 500. (Test in Task 2.)
2. **A video is deleted while its job is still queued.** The job must not run afterwards and leave orphaned points behind. (Test in Task 3.)
3. **The upload is rejected by the server partway through** (413). The progress bar resets and the server's message is shown. (Test in Task 5.)
4. **The status endpoint returns 404**, for example because the job record expired or the video was deleted. Polling stops and the user can start over. (Test in Task 5.)
5. **The same search result is clicked twice.** The second click seeks again. (Test in Task 5.)

---

### Task 1: Packaging, pinned dependencies, and a working pytest

**Files:**
- Create: `backend/pyproject.toml`, `backend/uv.lock` (generated)
- Delete: `backend/requirements.txt`, `backend/requirements-dev.txt`, `backend/ruff.toml` (moved into pyproject)
- Modify: `backend/Dockerfile`, `.github/workflows/ci.yml`, `README.md` (dev setup and test commands)

**Interfaces:**
- Produces: `uv sync` installs everything. The `[tool.pytest.ini_options]` section has `pythonpath = ["."]` and `testpaths = ["tests"]`. The `dev` dependency group contains `pytest`, `ruff`, `fakeredis` and `pytest-cov`.

- [ ] **Step 1: Prove the failure.** Run `cd backend && pytest -q`. Expected: `ModuleNotFoundError: No module named 'src'`.
- [ ] **Step 2: Write `pyproject.toml`.**
  - `[project]` `name = "videosearch-ai"`, `requires-python = ">=3.11"`.
  - Dependencies: today's list with upper bounds on the next major version (for example `rq>=2,<4` and `redis>=5,<9`; check them against the versions that currently resolve: fastapi 0.168, rq 3.1, redis 8.2, starlette 1.10). Add `numpy>=2,<3`, which Phase 1 needs, now so the lock only changes once.
  - Move ruff's settings in unchanged under `[tool.ruff]` and `[tool.ruff.lint]`.
  - Add the pytest options from the Interfaces block.
- [ ] **Step 3: Lock.** Install uv (`pip install uv`, or the official installer if the owner prefers), then run `uv lock`. Expected: `uv.lock` is created.
- [ ] **Step 4: Verify.** Run `uv run pytest -q`. Expected: `38 passed`. Also check `uv run ruff check . && uv run ruff format --check .`.
- [ ] **Step 5: Docker and CI.**
  - Dockerfile: copy `pyproject.toml` and `uv.lock`, run `uv sync --frozen --no-dev`, and put `/app/.venv/bin` on `PATH`. The `CMD` stays the same.
  - CI: replace setup-python and pip with `astral-sh/setup-uv`, run the backend job on Python `["3.11", "3.12"]`, and use `uv run ruff check .`, `uv run ruff format --check .` and `uv run pytest -q`.
  - Add a `docker` job that runs `docker compose build`.
- [ ] **Step 6: Verify the Docker build.** Run `docker compose build api`. Expected: success. If Docker isn't available locally, say so and rely on CI.
- [ ] **Step 7: Checkpoint.** Ask the owner before committing.

### Task 2: Backend API correctness (503, 422, 404)

**Files:**
- Modify: `backend/src/main.py`, `backend/src/models.py`
- Test: `backend/tests/test_api.py`

**Interfaces:**
- Produces:
  - `SearchRequest.query` is stripped, and a blank query raises a validation error (Pydantic `field_validator`).
  - `JobQueueError` and `redis.RedisError` raised from `job_queue_dep` or from queue methods become HTTP 503 with detail `"Job queue unavailable"`.
  - `/search` on a video with no indexed points returns 404 `"Video not found or not indexed yet"`.

- [ ] **Step 1: Write the failing tests.**
  ```python
  def test_search_blank_query_is_422(client):
      assert client.post("/search", json={"video_id": VIDEO, "query": "   "}).status_code == 422

  def test_search_unknown_video_is_404(client):
      r = client.post("/search", json={"video_id": "11111111-1111-1111-1111-111111111111", "query": "launch"})
      assert r.status_code == 404

  def test_upload_when_redis_down_is_503(client):
      def boom(): raise JobQueueError("down")
      main.app.dependency_overrides[main.job_queue_dep] = boom
      r = client.post("/upload", files={"file": ("clip.mp4", b"\x00" * 10, "video/mp4")})
      assert r.status_code == 503 and r.json()["detail"] == "Job queue unavailable"

  def test_status_when_redis_errors_midway_is_503(client):
      client.queue.get_job_status = lambda vid: (_ for _ in ()).throw(redis.ConnectionError())
      assert client.get(f"/status/{VIDEO}").status_code == 503
  ```
- [ ] **Step 2: Run them.** `uv run pytest tests/test_api.py -q`. Expected: 4 failures.
- [ ] **Step 3: Implement.**
  - Add the validator on `SearchRequest.query`.
  - Register exception handlers for `JobQueueError` and `redis.RedisError` that return the 503 above.
  - In `search`, use `db.count(video_id) == 0` to return the 404.
- [ ] **Step 4: Verify.** `uv run pytest -q`. Expected: everything passes.
- [ ] **Step 5: Checkpoint.**

### Task 3: Job queue tests, and cancelling on delete

**Files:**
- Modify: `backend/src/job_queue.py`, `backend/src/main.py`
- Create: `backend/tests/test_job_queue.py`

**Interfaces:**
- Produces:
  - `JobQueue.cancel(video_id: str) -> None`: cancels and deletes the RQ job `video_{id}` if it exists, and deletes the `job_metadata:{id}` key. It's idempotent.
  - `DELETE /video/{id}` calls `queue.cancel(id)` **before** deleting points and files. Its response adds `"job_cancelled": bool`.
  - `process_video` exits early, without indexing, if the job metadata is missing (the video was deleted while queued).

- [ ] **Step 1: Write the failing tests.** Use `JobQueue(conn=fakeredis.FakeRedis())`.
  - `test_enqueue_creates_pending_metadata`: status is `"pending"`, stage is `"queued"`, and `job_id == "video_<id>"`.
  - `test_progress_then_complete`: after `update_job_progress(id, 0.5, "x")`, the status is `"processing"` with progress `0.5`. After `mark_job_complete(id, {"frames_indexed": 3})`, the status is `"completed"`, progress is `1.0`, and the stats round-trip.
  - `test_failed_message_truncated_to_500`.
  - `test_health_check_false_when_ping_raises`.
  - `test_cancel_removes_job_and_metadata`: after `cancel`, `get_job_status(id) is None` and `Job.exists("video_<id>")` is false. Calling `cancel` again doesn't raise.
  - In `test_api.py`, `test_delete_cancels_job` (FakeQueue records `cancel` calls), and in `test_pipeline.py`, `test_process_video_skips_when_metadata_missing`.
- [ ] **Step 2: Run them.** Expected: they fail. `cancel` doesn't exist yet, and the skip isn't implemented.
- [ ] **Step 3: Implement** `cancel`, the delete wiring, and the early exit in `process_video`, which logs `"Video {id} was deleted before indexing; skipping"` and returns `{}`.
- [ ] **Step 4: Verify.** `uv run pytest -q --cov=src`. Expected: everything passes, and `job_queue.py` coverage is at least 80%.
- [ ] **Step 5: Checkpoint.**

### Task 4: Frontend dependencies, security, and lint

**Files:**
- Modify: `frontend/package.json`, `frontend/package-lock.json`, `frontend/src/app/layout.tsx`, `frontend/src/components/SearchResults.tsx`, `docker-compose.yml`
- Delete: `frontend/public/{next,vercel,file,globe,window}.svg`

- [ ] **Step 1: Upgrade.** Set `next` and `eslint-config-next` to the latest 16.x release, then run `npm install` and `npm audit fix`, without `--force`.
- [ ] **Step 2: Verify the audit.** `npm audit --omit=dev`. Expected: `found 0 vulnerabilities`. If anything remains that needs a major upgrade, list it for the owner instead of forcing it.
- [ ] **Step 3: Fix the lint warnings.**
  - Load JetBrains Mono with `next/font/google` as the CSS variable `--font-mono`, and remove the `<link>` tags.
  - Replace `<img>` with `next/image` `<Image unoptimized width={96} height={56} …>`.
- [ ] **Step 4: Bind ports to localhost.** In `docker-compose.yml`, change the `qdrant` and `redis` ports to `"127.0.0.1:6333:6333"` and `"127.0.0.1:6380:6379"`.
- [ ] **Step 5: Verify.** `npm run lint`: 0 problems. `npm run build`: success.
- [ ] **Step 6: Checkpoint.**

### Task 5: Frontend bug fixes, with tests

**Files:**
- Create: `frontend/vitest.config.ts`, `frontend/src/test/setup.ts`, `frontend/src/components/__tests__/{VideoPlayer,ProcessingStatus,VideoUploader}.test.tsx`
- Modify: `frontend/package.json` (dev dependencies `vitest`, `@vitejs/plugin-react`, `jsdom`, `@testing-library/react`, `@testing-library/jest-dom`; script `"test": "vitest run"`), `.github/workflows/ci.yml` (add `npm test`), `frontend/src/lib/api.ts`, `frontend/src/types/api.ts`, `frontend/src/app/page.tsx`, the components, `frontend/src/app/layout.tsx`, `frontend/README.md`, `backend/src/models.py`, `backend/src/main.py`

**Interfaces:**
- Produces:
  - `type SeekRequest = { time: number; nonce: number }`. `VideoPlayer` takes `seekTo: SeekRequest | null`.
  - `api.uploadVideo(file: File, onProgress?: (fraction: number) => void): Promise<UploadResponse>`, implemented with `XMLHttpRequest` and `upload.onprogress`.
  - `HealthResponse.max_upload_mb: number`, on both the backend model and the TypeScript type. `VideoUploader` reads it from `api.health()` and falls back to 500.
  - `ProcessingStatus` takes an `onRestart: () => void` prop.

- [ ] **Step 1: Write the failing tests.**
  - `VideoPlayer`: rendering with `{time: 8, nonce: 1}` and then `{time: 8, nonce: 2}` sets `video.currentTime = 8` twice (spy on the setter). With `duration = 0`, the range input's background style doesn't contain `NaN`.
  - `ProcessingStatus` (fake timers, mocked `api.getJobStatus`):
    - status `failed` shows the error and a button named "Upload another video" that calls `onRestart`, and polling stops.
    - a rejected promise with `APIError(404)` shows "This video is no longer available" and stops polling (no further calls after 10 s).
  - `VideoUploader` (mocked XHR):
    - `upload.onprogress` with 50/100 shows "50% complete".
    - a 413 response shows the server's `detail` and resets progress.
    - a file larger than `max_upload_mb` is rejected with "File size must be under {N} MB".
  - Backend: `test_health_reports_max_upload_mb` asserts `/health` returns `max_upload_mb == settings.max_video_size_mb`.
- [ ] **Step 2: Run them.** `npm test` and `uv run pytest -q`. Expected: the new tests fail.
- [ ] **Step 3: Implement** the interfaces above. Also:
  - `VideoPlayer.togglePlay` relies on the `onPlay`/`onPause` handlers only and catches the `play()` rejection.
  - Add `aria-label`s: "Play" or "Pause" on the play buttons, "Search query" on the search input, and "Seek" on the range input.
  - Correct the copy:
    - the page title becomes `"VideoSearch AI | Search inside your videos"`;
    - the footer reads `Next.js • FastAPI • Jina AI • Groq • Qdrant`;
    - the header comments in `lib/api.ts` and `types/api.ts` say "VideoSearch AI";
    - rewrite `frontend/README.md` as five lines pointing to the root README.
- [ ] **Step 4: Verify.** `npm test`, `npm run lint`, `npm run build` and `uv run pytest -q` all pass. Then run `grep -rn "Gemini\|Semantic Video" frontend/src`: expected no output.
- [ ] **Step 5: Checkpoint.** Show the owner the full Phase 0 change summary and ask before committing.
