import pytest
from fastapi.testclient import TestClient

from src import main
from src.config import get_settings
from src.vector_db import Moment

VIDEO = "55555555-5555-5555-5555-555555555555"


class FakeQueue:
    def __init__(self):
        self.jobs = {}

    def enqueue_video_processing(self, video_id, path):
        self.jobs[video_id] = {
            "job_id": f"video_{video_id}",
            "status": "pending",
            "progress": 0.0,
            "stage": "queued",
            "path": path,
        }
        return f"video_{video_id}"

    def get_job_status(self, video_id):
        return self.jobs.get(video_id)

    def health_check(self):
        return True


@pytest.fixture
def client(settings, db, ai, vec):
    queue = FakeQueue()
    db.upsert(
        [
            Moment(
                video_id=VIDEO,
                type="audio",
                timestamp=8.0,
                end=11.0,
                text="the launch date is in March",
                embedding=vec("the launch date is in March"),
            )
        ]
    )
    main.app.dependency_overrides = {
        get_settings: lambda: settings,
        main.vector_db_dep: lambda: db,
        main.ai_dep: lambda: ai,
        main.job_queue_dep: lambda: queue,
    }
    with TestClient(main.app) as test_client:
        test_client.queue = queue
        yield test_client
    main.app.dependency_overrides = {}


def test_upload_rejects_unsupported_format(client):
    response = client.post("/upload", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert response.status_code == 400


def test_upload_saves_file_and_queues_job(client, settings):
    response = client.post("/upload", files={"file": ("clip.mp4", b"\x00" * 2048, "video/mp4")})
    assert response.status_code == 200
    video_id = response.json()["video_id"]
    assert video_id in client.queue.jobs
    assert list(settings.upload_dir.glob(f"{video_id}_clip.mp4"))


def test_upload_enforces_size_limit(client, settings):
    settings.max_video_size_mb = 1
    response = client.post("/upload", files={"file": ("big.mp4", b"\x00" * (2 * 1024 * 1024), "video/mp4")})
    assert response.status_code == 413
    assert not list(settings.upload_dir.glob("*big.mp4"))


def test_status_rejects_malformed_id(client):
    assert client.get("/status/../../etc").status_code == 404
    assert client.get("/status/not-a-uuid").status_code == 404


def test_search_returns_hybrid_results(client):
    response = client.post("/search", json={"video_id": VIDEO, "query": "launch March", "mode": "hybrid"})
    assert response.status_code == 200
    body = response.json()
    assert body["mode"] == "hybrid"
    assert body["results"][0]["timestamp"] == 8.0
    assert body["results"][0]["transcript_snippet"] == "the launch date is in March"


def test_search_validates_input(client):
    assert client.post("/search", json={"video_id": VIDEO, "query": ""}).status_code == 422
    assert client.post("/search", json={"video_id": VIDEO, "query": "x", "mode": "magic"}).status_code == 422


def test_health_reports_missing_keys(client, settings):
    settings.jina_api_key = ""
    body = client.get("/health").json()
    assert body["status"] == "degraded"
    assert body["missing_api_keys"] == ["JINA_API_KEY"]
