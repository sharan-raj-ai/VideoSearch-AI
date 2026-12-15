from src.evaluation import (
    EvalCase,
    EvalRow,
    false_alarm_rate,
    first_relevant_rank,
    format_table,
    found_precision,
    found_precision_if_answered,
    is_relevant,
    jump_error,
    median_jump_error,
    mrr,
    positive_ranks,
    recall_at_k,
)


def test_relevance_window_with_tolerance():
    assert is_relevant(41.0, [(42.0, 55.0)], tolerance=2.0)
    assert not is_relevant(39.0, [(42.0, 55.0)], tolerance=2.0)


def test_first_relevant_rank():
    assert first_relevant_rank([5.0, 50.0, 60.0], [(42.0, 55.0)], 0) == 2
    assert first_relevant_rank([5.0], [(42.0, 55.0)], 0) is None


def test_recall_and_mrr():
    ranks = [1, 3, None, 2]
    assert recall_at_k(ranks, 1) == 0.25
    assert recall_at_k(ranks, 5) == 0.75
    assert abs(mrr(ranks) - (1 + 1 / 3 + 0 + 1 / 2) / 4) < 1e-9
    assert recall_at_k([], 5) == 0.0


def test_found_precision():
    assert found_precision([(True, True), (True, False), (False, False), (False, True)]) == 0.5
    assert found_precision([(False, True)]) == 0.0
    assert found_precision([]) == 0.0


def test_false_alarm_rate():
    assert false_alarm_rate([True, False, False, False]) == 0.25
    assert false_alarm_rate([]) == 0.0


def test_median_jump_error():
    assert median_jump_error([1.0, 3.0, 2.0]) == 2.0
    assert median_jump_error([1.0, 3.0]) == 2.0
    assert median_jump_error([]) is None


def test_jump_error_uses_nearest_window_start():
    assert jump_error(50.0, [(12.0, 18.0), (45.0, 60.0)]) == 5.0
    assert jump_error(10.0, [(12.0, 18.0), (45.0, 60.0)]) == 2.0


def test_recall_and_mrr_ignore_negative_cases():
    # None for a negative case must not be passed in: callers use positive_ranks
    cases = [
        EvalCase("v", "a", [(1.0, 2.0)]),
        EvalCase("v", "b", []),
        EvalCase("v", "c", [(5.0, 6.0)]),
    ]
    ranks = [1, None, None]
    assert positive_ranks(cases, ranks) == [1, None]
    assert recall_at_k(positive_ranks(cases, ranks), 1) == 0.5


def test_format_table_dashes_for_missing_values():
    rows = [
        EvalRow("dense", 0.5, 1.0, 0.7, None, None, None, 0.123, 0),
        EvalRow("verify", 0.5, 1.0, 0.7, 2.0, 0.75, 0.0, 1.5, 3),
    ]
    lines = format_table(rows).splitlines()
    assert lines[0] == (
        "| Mode | Recall@1 | Recall@5 | MRR | Jump error | Found precision | False alarms | Median latency | Degraded |"
    )
    assert lines[2] == "| dense | 0.50 | 1.00 | 0.70 | – | – | – | 123 ms | 0 |"
    assert lines[3] == "| verify | 0.50 | 1.00 | 0.70 | 2.0 s | 0.75 | 0.00 | 1500 ms | 3 |"


def test_found_precision_is_none_when_mode_never_answered_found():
    assert found_precision_if_answered([(False, True), (False, False)]) is None
    assert found_precision_if_answered([]) is None
    assert found_precision_if_answered([(True, True), (False, False)]) == 1.0
    assert found_precision([(False, True)]) == 0.0  # the metric itself keeps 0.0


def test_run_eval_uses_waiting_limiter_and_counts_degraded(monkeypatch):
    """The eval must wait on the Groq limiter, not give up (fast_retry) and silently measure a degraded mode."""
    from eval import run_eval
    from src.ai_service import AIService
    from src.config import Settings

    settings = Settings(groq_api_key="x", jina_api_key="x", groq_search_rpm=7, _env_file=None)
    service = run_eval.build_ai(settings)
    assert isinstance(service, AIService)
    assert service._groq_max_wait is None  # waits for a slot instead of raising RateLimitBusy
    assert service.http.timeout.read == 120.0
