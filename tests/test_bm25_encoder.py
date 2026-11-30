import pytest

from src.index.encoder.bm25enc import BM25Encoder


@pytest.mark.parametrize(
    ("text", "expected_present", "expected_absent"),
    [
        (
            "Spinmatron-2737 reaches 50% capacity in LV tier.",
            ["spinmatron-2737", "50%", "lv", "tier"],
            ["in"],
        ),
        (
            "Dungeonchest.xml is managed by TooMuchLoot.",
            ["dungeonchest.xml", "toomuchloot"],
            ["is", "by"],
        ),
        (
            "Does a Ball of Moss repair a completely broken Tinkers Construct tool?",
            ["ball", "moss", "repair", "tool"],
            ["a", "of", "does"],
        ),
        (
            "   ",
            [],
            [],
        ),
    ],
)
def test_tokenize_preserves_gtnh_terms_and_filters_stopwords(
    text: str,
    expected_present: list[str],
    expected_absent: list[str],
) -> None:
    encoder = BM25Encoder()
    tokens = encoder.tokenize(text)
    for token in expected_present:
        assert token in tokens
    for token in expected_absent:
        assert token not in tokens


@pytest.mark.parametrize(
    ("form_a", "form_b"),
    [
        ("bee", "bees"),
        ("boiler", "boilers"),
        ("repair", "repaired"),
        ("repair", "repairing"),
        ("produces", "producing"),
        ("smelts", "smelting"),
        ("TFFT", "TFFT"),
        ("LV", "LV"),
    ],
)
def test_snowball_stemming_aligns_word_forms(form_a: str, form_b: str) -> None:
    encoder = BM25Encoder(use_stemming=True)
    tokens_a = encoder.tokenize(form_a)
    tokens_b = encoder.tokenize(form_b)
    assert tokens_a == tokens_b
    assert encoder.encode_query(form_a).indices == encoder.encode_query(form_b).indices


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("boilers repairing", ["boilers", "repairing"]),
        ("bees producing iron", ["bees", "producing", "iron"]),
    ],
)
def test_tokenize_without_stemming(text: str, expected: list[str]) -> None:
    encoder = BM25Encoder(use_stemming=False)
    assert encoder.tokenize(text) == expected


@pytest.mark.parametrize(
    "token",
    ["spinmatron-2737", "50%", "dungeonchest.xml", "moss", "lv", "boiler"],
)
def test_hash_token_deterministic_and_positive(token: str) -> None:
    h1 = BM25Encoder.hash_token(token)
    h2 = BM25Encoder.hash_token(token)
    assert h1 == h2
    assert 0 <= h1 <= 0x7FFFFFFF


@pytest.mark.parametrize(
    ("doc_text", "query_text"),
    [
        (
            "The Bacterial Vat output hatch should stay at 50% capacity for maximum growth.",
            "50% capacity Bacterial Vat",
        ),
        (
            "Coal Boilers convert water into steam. High Pressure Coal Boilers produce more steam.",
            "coal boiler producing steam",
        ),
        (
            "The ball of moss gives a tinker tool self-repair, but cannot repair broken tools.",
            "Ball of Moss repairing broken tool",
        ),
    ],
)
def test_encode_document_and_query_alignment(doc_text: str, query_text: str) -> None:
    encoder = BM25Encoder()
    doc_vec = encoder.encode_document(doc_text)
    query_vec = encoder.encode_query(query_text)

    assert len(doc_vec.indices) == len(doc_vec.values) > 0
    assert doc_vec.indices == sorted(doc_vec.indices)
    assert all(v > 0.0 for v in doc_vec.values)

    assert len(query_vec.indices) == len(query_vec.values) > 0
    assert query_vec.indices == sorted(query_vec.indices)
    assert all(v == 1.0 for v in query_vec.values)

    # Every non-stopword query stem should overlap with the document vector
    overlap = set(query_vec.indices) & set(doc_vec.indices)
    assert len(overlap) >= 2


@pytest.mark.parametrize(
    ("text", "expected_empty"),
    [
        ("", True),
        ("the and of in", True),
        ("steam boiler", False),
    ],
)
def test_encode_empty_and_stopword_only_inputs(text: str, expected_empty: bool) -> None:
    encoder = BM25Encoder()
    doc_vec = encoder.encode_document(text)
    query_vec = encoder.encode_query(text)
    if expected_empty:
        assert doc_vec.indices == [] and doc_vec.values == []
        assert query_vec.indices == [] and query_vec.values == []
    else:
        assert len(doc_vec.indices) > 0
        assert len(query_vec.indices) > 0


def test_encode_document_tf_saturation_and_length_norm() -> None:
    encoder = BM25Encoder(k1=1.2, b=0.75, avgdl=10.0)

    short_once = encoder.encode_document("moss repair tool")
    short_repeated = encoder.encode_document("moss moss moss repair tool")
    long_once = encoder.encode_document("moss repair tool " + " ".join(f"filler{i}" for i in range(30)))

    moss_idx = encoder.hash_token(encoder.tokenize("moss")[0])
    w_once = dict(zip(short_once.indices, short_once.values, strict=True))[moss_idx]
    w_repeated = dict(zip(short_repeated.indices, short_repeated.values, strict=True))[moss_idx]
    w_long = dict(zip(long_once.indices, long_once.values, strict=True))[moss_idx]

    # Higher TF increases weight, but sublinearly (saturation)
    assert w_repeated > w_once
    assert w_repeated < 3.0 * w_once
    # Longer document gets penalized relative to shorter document with same TF
    assert w_once > w_long


def test_encode_documents_batch_matches_single() -> None:
    encoder = BM25Encoder()
    docs = [
        "Steam Age Coal Boiler",
        "Electric Blast Furnace HV muffler",
        "Agrarian Princess bee",
    ]
    batch = encoder.encode_documents(docs)
    singles = [encoder.encode_document(d) for d in docs]
    assert batch == singles
