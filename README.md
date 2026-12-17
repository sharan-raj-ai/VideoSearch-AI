# VideoSearch AI

I built VideoSearch AI so you can ask for an event in your own CCTV or phone clip, for example *"when was the door opened"*, and jump straight to the confirmed moment, or get an honest "Not found in this video".

It finds events (what **happens** on screen) and speech (what is **said**). I cut each video into short event windows, describe each one with a vision model, search them with hybrid retrieval and a reranker, and then have the vision model double-check the best candidates before the app says "found". I kept the whole thing on **free-tier APIs**: bring your own Groq and Jina keys and you can try it at no cost.

<!-- Demo: add a screen recording at docs/demo.gif, then uncomment the next line.
![Demo](docs/demo.gif)
-->

[![CI](https://github.com/sharan-raj-ai/VideoSearch-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/sharan-raj-ai/VideoSearch-AI/actions/workflows/ci.yml)
![License](https://img.shields.io/badge/license-MIT-blue)

## How it works

```mermaid
flowchart LR
    subgraph Indexing["Indexing (background worker)"]
        V[Video] --> F[FFmpeg: frames at 2 fps<br/>kept on disk]
        F --> C[Static or moving camera?<br/>numpy, local]
        C --> M[Event windows<br/>motion vs background, or shot cuts]
        M --> D[Groq vision describes 4 windows per call<br/>3 frames each, one grid image]
        D --> E[Jina embeds the description<br/>and the peak frame]
        V --> A[FFmpeg: audio chunks]
        A --> W[Groq Whisper<br/>timestamped speech]
        W --> E2[Jina text embeddings + BM25]
        E --> Q[(Qdrant)]
        E2 --> Q
    end
    subgraph Search
        U[Question] --> RW[Groq text model<br/>rewrites it as visual descriptions]
        RW --> H[Hybrid retrieval in Qdrant<br/>text vector + image vector + BM25, fused with RRF]
        H --> R[Jina reranker]
        R --> VF[One Groq vision call double-checks<br/>the top 3 events on timestamped contact sheets]
        VF --> T[confirmed / possible / unverified<br/>found / not found]
    end
    Q -.-> H
```

**Why I built it this way**

- **Event windows, not one frame per second.** I sample frames at 2 fps and keep them on disk. A local numpy step decides whether the camera is static or moving. For a static (CCTV) camera, each frame is compared with a running background after blurring, so IR sensor noise doesn't count as activity. Windows are at most 8 s. For moving (phone) video it splits at shot cuts into windows of at most 6 s. Quiet stretches still get a periodic "context" window, so "what does the room look like" has something to match. This step costs no API calls.
- **Describe, then embed twice.** The vision model sees 3 frames per window (first, peak activity, last) and writes a sentence or two about what happens. To fit the free tier, up to 4 windows go into one grid image per call, one row per window. Jina embeds that description and the peak frame, so a window is findable by meaning, by look and by exact words.
- **Query rewriting.** A small Groq text model turns "when did the intruder break in" into a few visual paraphrases ("a person forcing open a door"). If it fails, the original question is used alone.
- **Hybrid retrieval.** Each query runs text-vector, image-vector and BM25 search, and Qdrant fuses them with Reciprocal Rank Fusion. The lists from the paraphrases are fused the same way. Then a Jina cross-encoder reranks the candidates.
- **Double-check before saying "found".** Retrieval alone always returns something, so I don't trust it on its own. One Groq vision call looks at contact sheets (frames in a grid, each stamped with its timestamp) of the top 3 events and says whether each one really matches and at which second. Confirmed results come first and are marked **Confirmed**. If nothing is confirmed the answer is "Not found in this video", with the rejected candidates tucked under "possible". If the double-check is off or fails, results are `unverified` and `found` falls back to a reranker score threshold. Speech results are not visually checked.
- **Cost control.** One Groq vision call per 4 windows at indexing and one per question (the candidates are stacked into one image). Windows are capped per video, and answers are cached in Redis once indexing is complete, so asking the same question again costs no API calls. Groq calls go through a simple rate limiter.
- **Everything is configurable.** I made every model ID and threshold an environment variable. Each AI step except embedding degrades gracefully: no description, original query only, or `unverified`.

## Quick start

### 1. Get two free API keys
| Provider | Used for | Where |
| --- | --- | --- |
| Groq | Vision (describe and double-check), query rewriting, Whisper transcription | https://console.groq.com/keys |
| Jina AI | Multimodal embeddings and reranking | https://jina.ai (a free key is shown on the page) |

```bash
cp backend/.env.example backend/.env
# then set GROQ_API_KEY and JINA_API_KEY in backend/.env
```

Check your keys and the configured models before you start:

```bash
cd backend && uv run python -m src.doctor
```

(`uv run python -m src.doctor --list-models` prints every active Groq model id, in case a model gets renamed.)

### 2a. Run everything with Docker
```bash
docker compose up --build
```
Open http://localhost:3000. The API docs are at http://localhost:8000/docs.

### 2b. Or run locally (for development)
Requires Python 3.11+, Node 20+ and FFmpeg.
```bash
docker compose up -d qdrant redis          # infrastructure only

cd backend
uv sync                                    # installs runtime + dev deps into .venv (install uv: https://docs.astral.sh/uv/)
uv run uvicorn src.main:app --reload       # terminal 1
uv run rq worker videos --url redis://localhost:6380/0   # terminal 2

cd ../frontend
npm install && npm run dev                 # terminal 3, http://localhost:3000
```

`GET /health` reports whether Qdrant and Redis are reachable and which API keys are missing.

**Privacy:** Footage is sent to Groq and Jina for analysis.

## API

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/upload` | Upload a video (mp4, mov, mkv, webm, avi). Indexing starts in the background. |
| `GET` | `/status/{video_id}` | Indexing progress and stage, plus final stats (camera type, events found and how many of them got a description, how far it indexed, API call counts). When descriptions were lost to free-tier limits the UI shows "N of M events described" and suggests running again later. |
| `POST` | `/search` | `{"video_id", "query", "top_k", "mode"}`. `mode` is `dense`, `hybrid`, `rerank` or `verify` (the default when verification is enabled). |
| `GET` | `/video/{video_id}` | Stream the video. |
| `DELETE` | `/video/{video_id}` | Delete the video, its thumbnails and its index entries; also cancels any queued or running indexing job (response includes `job_cancelled`). |

The response has `found` (true or false), `indexed_until` (set only when indexing stopped early) and results with `start`, `end`, a jump `timestamp`, `verification` (`confirmed`, `possible` or `unverified`) and a one-line `explanation`.

Scores are **relative**: the best hit is 1.0 and the rest decay by rank. They let you compare results within one search, not across searches.

## Evaluation

I want retrieval quality measured, not assumed. Label queries against your indexed videos, including negatives (`"relevant": []`, for events that are not in the video), then compare the four modes:

```bash
cd backend
cp eval/queries.example.json eval/queries.json   # fill in video IDs, queries and [start, end] windows
uv run python -m eval.run_eval eval/queries.json
```

The script prints the results as a Markdown table. A hit counts if its timestamp falls inside a labelled window, with ±2 s tolerance. Found precision and false alarms are reported for `rerank` and `verify` only, because `dense` and `hybrid` always return their top results; found precision shows – when a mode never answered found. The script waits for the Groq rate limit instead of giving up, and **Degraded** counts searches where an AI step (query rewrite, rerank or the double-check) failed and the answer fell back, so a non-zero value means that row is not measuring the full mode.

Jump error is the median distance in seconds between the jump point and the labelled event start.

I haven't published results yet. I'll add them here once I've run the evaluation on my own labelled set of CCTV and phone clips.

<!-- Results: uncomment and fill in after running the evaluation.
| Mode | Recall@1 | Recall@5 | MRR | Jump error | Found precision | False alarms | Median latency | Degraded |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dense | – | – | – | – | – | – | – | – |
| hybrid | – | – | – | – | – | – | – | – |
| rerank | – | – | – | – | – | – | – | – |
| verify | – | – | – | – | – | – | – | – |
-->

## Testing

```bash
cd backend
uv run pytest -q   # 232 tests: event windows, retrieval and fusion, verification, API, provider clients, full FFmpeg pipeline
uv run ruff check . && uv run ruff format --check .

cd ../frontend
npm test           # 20 component tests (Vitest + Testing Library)
```

The tests use an in-memory Qdrant, a deterministic fake AI provider, synthetic videos made with Pillow and FFmpeg and a mocked HTTP transport, so they need no API keys or network. CI runs them along with the frontend tests, lint and build on every push.

## Configuration

Everything is set through environment variables. See [`backend/.env.example`](backend/.env.example). Model names are configurable, so if a provider renames a model you can update it there. Blank values in `.env` fall back to the defaults. `GROQ_REASONING_FORMAT` (default `hidden`) is sent only on the vision-model calls (describe and double-check) so reasoning models keep their `<think>` text out of the reply; set it to `none` if your vision model rejects the field (`python -m src.doctor` shows this). Any leftover `<think>` blocks are stripped anyway. `GROQ_VISION_REASONING_EFFORT` (default `none`) turns thinking off on the vision model so replies are not left empty; set it to `omit` if `python -m src.doctor` says the vision model rejects it.

## Project layout

```
backend/
  src/
    main.py            FastAPI app
    worker.py          indexing pipeline (RQ job)
    activity.py        camera type and event-window detection (numpy)
    search.py          query rewrite, hybrid retrieval, reranking, verification
    fusion.py          Reciprocal Rank Fusion
    verify.py          double-check with the vision model
    contact_sheet.py   timestamped frame grids for the double-check
    vector_db.py       Qdrant schema and queries
    ai_service.py      Jina + Groq clients (retries, batching)
    ratelimit.py       Groq request rate limiter
    cache.py           Redis answer cache
    doctor.py          API key and model check
    video_processor.py FFmpeg frame and audio extraction
    sparse.py          BM25 encoder (no model download)
    evaluation.py      Recall, MRR, jump error, found precision, false alarms
  eval/                evaluation script and example queries
  tests/
frontend/              Next.js + TypeScript UI
docker-compose.yml     API, worker, frontend, Qdrant, Redis
```

## Limitations

- **Single user, local, your own keys.** Uploads go to local disk, and there's no authentication, quota or shared rate limiting. I built it for personal or demo use, not multi-tenant hosting.
- **Free-tier limits.** Groq has daily limits, and when you hit one the job or search fails with a clear message ("Groq daily limit reached, try again tomorrow or use another key"). Groq's free vision limit is about 7,000 input tokens per minute and 100 requests per day; the app packs 4 events into each image and waits when Groq asks it to, so a short clip takes a few minutes to index and roughly 1 to 2 videos a day fit the free quota. Jina's free tokens are a one-time grant per key, not a daily allowance; when they run out you see "Jina free token balance used up, create a new free key at https://jina.ai".
- **Short clips first.** Indexing is capped at 80 event windows per video (`MAX_EVENTS_PER_VIDEO`). Past that it stops and the app reports how far it indexed. A "not found" answer then says "Not found in 0:00–12:30" instead of claiming the event isn't anywhere in the video.
- **Small, distant subjects can be missed.** CCTV night and IR footage works, but a tiny subject far from the camera may not change enough pixels to open an event window.
- **Re-upload after upgrading.** The collection is `video_moments_v3`; videos indexed by older versions must be uploaded again.
- **English stopwords.** The keyword search tokenises any language, but the stopword list is English only.

## License

MIT. See [LICENSE](LICENSE).
