from docsqa.bm25 import BM25, tokenize


def test_tokenize_drops_stopwords_and_folds_plurals() -> None:
    assert tokenize("What are the Refunds for orders?") == ["refund", "order"]
    assert tokenize("class access") == ["class", "access"]


def test_rare_terms_outrank_common_ones() -> None:
    corpus = [
        tokenize("shipping takes three days"),
        tokenize("shipping is free over fifty dollars"),
        tokenize("refunds within thirty days"),
    ]
    index = BM25(corpus)

    top = index.top(tokenize("refund days"), k=3)
    assert top[0][0] == 2
    assert all(score > 0 for _, score in top)


def test_no_overlap_returns_nothing() -> None:
    index = BM25([tokenize("alpha beta"), tokenize("gamma")])
    assert index.top(tokenize("delta"), k=5) == []


def test_empty_corpus() -> None:
    index = BM25([])
    assert len(index) == 0
    assert index.top(["x"], k=3) == []
