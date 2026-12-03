"""One contract suite, run against every KeywordIndex (design 22).

Add an index to ``FACTORIES`` and it must pass everything here before it can be swapped in.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest

from ragkit.models import Chunk, Filter
from ragkit.ports import KeywordIndex
from ragkit.stores.keyword.bm25 import Bm25Index

INDEX = "docs@v1"

FACTORIES: dict[str, Callable[[], KeywordIndex]] = {
    "bm25": lambda: Bm25Index(),
}


@pytest.fixture(params=sorted(FACTORIES))
def index(request: pytest.FixtureRequest) -> KeywordIndex:
    return FACTORIES[request.param]()


def chunk(chunk_id: str, text: str, doc_id: str | None = None, **metadata: object) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id=doc_id or f"{chunk_id}-doc",
        text=text,
        embed_text=text,
        start=1,
        end=len(text),
        heading_path=("Leave", "Sick"),
        metadata=dict(metadata),
    )


CORPUS = [
    chunk("c1", "sick leave needs a medical certificate within three days", "d1"),
    chunk("c2", "annual leave is booked through the portal", "d1"),
    chunk("c3", "the medical certificate must come from a registered doctor", "d2"),
    chunk("c4", "expense claims need receipts", "d3"),
    chunk("c5", "certificate certificate certificate", "d3"),
]


async def ids(index: KeywordIndex, query: str, k: int = 10, flt: Filter | None = None) -> list[str]:
    return [r.chunk.chunk_id for r in await index.search(INDEX, query, k, flt)]


# --- search -----------------------------------------------------------------------------------


async def test_search_finds_chunks_containing_the_query_terms(index: KeywordIndex) -> None:
    await index.upsert(INDEX, CORPUS)
    assert set(await ids(index, "medical certificate")) == {"c1", "c3", "c5"}
    assert await ids(index, "portal") == ["c2"]
    assert await ids(index, "nothing like this anywhere") == []


async def test_results_are_scored_descending_with_the_keyword_source(index: KeywordIndex) -> None:
    await index.upsert(INDEX, CORPUS)
    results = await index.search(INDEX, "medical certificate leave", 10)
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)
    assert all(s > 0 for s in scores)
    assert all(r.source == "keyword" for r in results)


async def test_a_chunk_that_matches_more_and_says_less_ranks_higher(index: KeywordIndex) -> None:
    await index.upsert(INDEX, CORPUS)
    ranked = await ids(index, "certificate")
    assert ranked[0] == "c5"  # three occurrences in three words
    assert set(ranked) == {"c1", "c3", "c5"}


async def test_the_returned_chunk_is_the_stored_chunk(index: KeywordIndex) -> None:
    await index.upsert(INDEX, [chunk("c1", "hello world", "d", acl=["hr"], n=3)])
    (hit,) = await index.search(INDEX, "hello", 5)
    assert hit.chunk == chunk("c1", "hello world", "d", acl=["hr"], n=3)


async def test_k_limits_the_results_and_must_be_positive(index: KeywordIndex) -> None:
    await index.upsert(INDEX, CORPUS)
    assert len(await ids(index, "certificate", k=2)) == 2
    with pytest.raises(ValueError, match="k"):
        await index.search(INDEX, "certificate", 0)


async def test_an_empty_query_or_an_unknown_index_gives_nothing(index: KeywordIndex) -> None:
    await index.upsert(INDEX, CORPUS)
    assert await ids(index, "") == []
    assert await ids(index, "   ,  .. ") == []
    assert await index.search("never-built@v1", "certificate", 5) == []


async def test_indexes_are_isolated(index: KeywordIndex) -> None:
    await index.upsert(INDEX, CORPUS[:2])
    await index.upsert("other@v1", [chunk("o1", "parking permits in another index")])
    assert await ids(index, "parking") == []
    assert await ids(index, "certificate") == ["c1"]
    assert [r.chunk.chunk_id for r in await index.search("other@v1", "parking", 5)] == ["o1"]
    assert await index.search("other@v1", "certificate", 5) == []


# --- delete -----------------------------------------------------------------------------------


async def test_delete_by_document_removes_all_its_chunks(index: KeywordIndex) -> None:
    await index.upsert(INDEX, CORPUS)
    await index.delete_doc(INDEX, "d1")  # c1 and c2
    assert set(await ids(index, "leave certificate medical")) == {"c3", "c5"}
    await index.delete_doc(INDEX, "no-such-doc")
    await index.delete_doc("never-built@v1", "d1")
    assert set(await ids(index, "certificate")) == {"c3", "c5"}


async def test_deleting_leaves_the_index_as_if_the_document_was_never_added(
    index: KeywordIndex,
) -> None:
    full = FACTORIES["bm25"]()
    await full.upsert(INDEX, CORPUS)
    await full.delete_doc(INDEX, "d2")  # c3

    never = FACTORIES["bm25"]()
    await never.upsert(INDEX, [c for c in CORPUS if c.doc_id != "d2"])

    for query in ("certificate", "medical certificate leave", "receipts", "the portal"):
        a = await full.search(INDEX, query, 10)
        b = await never.search(INDEX, query, 10)
        assert [r.chunk for r in a] == [r.chunk for r in b]
        assert [r.score for r in a] == pytest.approx([r.score for r in b], rel=1e-9)


# --- upsert ----------------------------------------------------------------------------------


async def test_upserting_the_same_chunk_id_replaces_it(index: KeywordIndex) -> None:
    await index.upsert(INDEX, CORPUS)
    await index.upsert(INDEX, [chunk("c4", "now about parking permits", "d3")])
    assert await ids(index, "receipts") == []
    assert await ids(index, "parking") == ["c4"]
    assert len(await ids(index, "certificate leave claims parking portal", 50)) == 5


async def test_the_same_chunk_id_twice_in_one_upsert_is_rejected(index: KeywordIndex) -> None:
    one = chunk("c1", "alpha")
    with pytest.raises(ValueError, match="duplicate"):
        await index.upsert(INDEX, [one, one])
    assert await ids(index, "alpha") == []


async def test_an_empty_upsert_does_nothing(index: KeywordIndex) -> None:
    await index.upsert(INDEX, [])
    assert await ids(index, "anything") == []


async def test_text_is_matched_without_regard_to_case_or_punctuation(index: KeywordIndex) -> None:
    await index.upsert(INDEX, [chunk("c1", "Medical-Certificate: REQUIRED (after 3 days).")])
    assert await ids(index, "medical certificate required days") == ["c1"]
    assert await ids(index, "MEDICAL") == ["c1"]


# --- filters ----------------------------------------------------------------------------------


async def acl_index(index: KeywordIndex) -> KeywordIndex:
    groups = [["hr"], ["eng"], ["hr", "eng"], ["all-staff"], []]
    await index.upsert(
        INDEX,
        [
            chunk(
                f"c{i}",
                f"certificate number {i} of the policy",
                acl=groups[i % 5],
                kind="policy" if i % 2 else "faq",
            )
            for i in range(30)
        ],
    )
    return index


async def test_acl_any_of_filter_matches_chunks_sharing_a_group(index: KeywordIndex) -> None:
    index = await acl_index(index)
    got = await ids(index, "certificate", 100, Filter(any_of={"acl": ["hr"]}))
    assert set(got) == {f"c{i}" for i in range(30) if i % 5 in (0, 2)}


async def test_missing_or_empty_acl_never_matches(index: KeywordIndex) -> None:
    index = await acl_index(index)
    got = await ids(index, "certificate", 100, Filter(any_of={"acl": ["hr", "eng", "all-staff"]}))
    assert len(got) == 24  # the six chunks with an empty ACL are excluded
    assert await ids(index, "certificate", 100, Filter(any_of={"team": ["x"]})) == []
    assert await ids(index, "certificate", 100, Filter(any_of={"acl": []})) == []


async def test_equals_and_any_of_combine_with_and(index: KeywordIndex) -> None:
    index = await acl_index(index)
    got = await ids(
        index, "certificate", 100, Filter(equals={"kind": "policy"}, any_of={"acl": ["hr"]})
    )
    assert set(got) == {f"c{i}" for i in range(30) if i % 2 and i % 5 in (0, 2)}
    assert await ids(index, "certificate", 100, Filter(equals={"kind": "nope"})) == []


async def test_a_selective_filter_still_returns_k_results(index: KeywordIndex) -> None:
    chunks = [
        chunk(
            f"c{i}",
            f"certificate {'rare' if i % 40 == 3 else 'common'} {i}",
            acl=["rare" if i % 40 == 3 else "common"],
        )
        for i in range(200)
    ]
    await index.upsert(INDEX, chunks)
    got = await ids(index, "certificate", 5, Filter(any_of={"acl": ["rare"]}))
    assert len(got) == 5
    assert set(got) <= {f"c{i}" for i in range(200) if i % 40 == 3}


async def test_no_filter_means_no_restriction(index: KeywordIndex) -> None:
    index = await acl_index(index)
    assert len(await ids(index, "certificate", 100)) == 30
    assert len(await ids(index, "certificate", 100, Filter())) == 30
    assert len(await ids(index, "certificate", 100, None)) == 30


def test_every_index_satisfies_the_port() -> None:
    for name, factory in FACTORIES.items():
        assert isinstance(factory(), KeywordIndex), name
