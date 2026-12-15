from src.fusion import order_by_score, rrf
from src.sparse import encode_document, encode_query, tokenize
from src.utils import format_timestamp, get_safe_filename


def test_tokenize_lowercases_and_drops_stopwords():
    assert tokenize("The Revenue grew in Q3!") == ["revenue", "grew", "q3"]


def test_query_and_document_share_term_ids():
    q_idx, q_val = encode_query("revenue revenue growth")
    d_idx, _ = encode_document("Our revenue growth was strong")
    assert set(q_idx) <= set(d_idx)
    assert q_val == [1.0, 1.0]  # unique terms, weight 1 each


def test_bm25_term_frequency_saturates():
    once = dict(zip(*encode_document("drone")))
    many = dict(zip(*encode_document("drone " * 10)))
    (only_id,) = once
    assert many[only_id] > once[only_id]
    assert many[only_id] < 10 * once[only_id]


def test_empty_text_gives_empty_sparse_vector():
    assert encode_document("the and of") == ([], [])


def test_rrf_rewards_items_ranked_high_in_several_lists():
    scores = rrf([["a", "b", "c"], ["b", "a"], ["b"]])
    assert order_by_score(scores)[0] == "b"
    assert scores["c"] < scores["a"]


def test_safe_filename_blocks_path_traversal():
    assert get_safe_filename("../../etc/passwd") == "passwd"
    assert get_safe_filename("..\\..\\evil.mp4") == "evil.mp4"
    assert get_safe_filename("my video (1).mp4") == "my_video__1_.mp4"


def test_format_timestamp():
    assert format_timestamp(75) == "01:15"
    assert format_timestamp(3725) == "01:02:05"
