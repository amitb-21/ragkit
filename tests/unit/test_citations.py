"""Reading citations out of an answer (design 12.2 and 12.4)."""

from __future__ import annotations

import pytest

from ragkit.generate.citations import cited_numbers, parse_answer


def test_adjacent_markers_are_read_in_order() -> None:
    parsed = parse_answer("It is due in three days [1][3].", n_sources=5)
    assert (parsed.cited, parsed.invalid, parsed.not_found) == ((1, 3), (), False)


def test_each_source_is_listed_once_in_order_of_first_use() -> None:
    parsed = parse_answer("A [4]. B [2][4]. C [2, 5].\n- D [ 1 ]", n_sources=5)
    assert parsed.cited == (4, 2, 5, 1)
    assert cited_numbers("A [4]. B [2][4].") == (4, 2)


def test_a_number_that_was_not_provided_is_flagged() -> None:
    parsed = parse_answer("Yes [2]. Also [7] and [0][7].", n_sources=5)
    assert (parsed.cited, parsed.invalid) == ((2,), (7, 0))


def test_with_no_sources_every_citation_is_invalid() -> None:
    assert parse_answer("Yes [1].", n_sources=0).invalid == (1,)


def test_other_brackets_are_not_citations() -> None:
    parsed = parse_answer("See [the docs], [1a] and [] for more.", n_sources=5)
    assert (parsed.cited, parsed.invalid) == ((), ())


def test_brackets_in_code_are_not_citations() -> None:
    answer = "Read `argv[0]` first [2].\n```\nrows[9] = 1\n```\nDone [3]."
    parsed = parse_answer(answer, n_sources=5)
    assert (parsed.cited, parsed.invalid) == ((2, 3), ())


@pytest.mark.parametrize(
    "answer",
    [
        "NOT_FOUND",
        "  NOT_FOUND\n",
        "NOT_FOUND.",
        '"NOT_FOUND"',
        "**NOT_FOUND**",
        "`NOT_FOUND`",
        "NOT_FOUND [1]",
        "NOT_FOUND: the sources only cover Linux.",
        "NOT_FOUND\n\nThe sources only cover Linux [1].",
    ],
)
def test_not_found_is_detected(answer: str) -> None:
    parsed = parse_answer(answer, n_sources=5)
    assert parsed.not_found
    assert (parsed.cited, parsed.invalid) == ((), ())  # an abstention cites nothing


@pytest.mark.parametrize(
    "answer",
    [
        "The server returns NOT_FOUND for a missing key [1].",
        "NOT_FOUND is returned when the key is missing [1].",
        "NOT_FOUND_ERROR means the key is missing [1].",
        "not found [1].",
        "",
    ],
)
def test_an_answer_that_only_mentions_the_word_is_not_an_abstention(answer: str) -> None:
    assert not parse_answer(answer, n_sources=5).not_found


def test_a_negative_source_count_is_refused() -> None:
    with pytest.raises(ValueError, match="n_sources"):
        parse_answer("x", n_sources=-1)
