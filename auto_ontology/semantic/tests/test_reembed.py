# SPDX-FileCopyrightText: Copyright (c) 2026 Bhim Sunny Raj Bolluru
# SPDX-License-Identifier: Apache-2.0

"""Rebuilding one database's semantic vectors."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from auto_ontology.semantic.reembed import (
    GIVE_UP_AFTER,
    ReembedError,
    ReembedResult,
    main,
    reembed_database,
)

_MODULE = "auto_ontology.semantic.reembed"

_TABLES = {
    "t1": (
        [{"id": "term-order", "name": "Order", "synonyms": []}],
        [
            {"id": "a-1", "term_name": "Order", "source_column": "vbeln"},
            {"id": "a-2", "term_name": "Order", "source_column": "auart"},
        ],
    ),
    "t2": (
        [{"id": "term-item", "name": "Item", "synonyms": []}],
        [{"id": "a-3", "term_name": "Item", "source_column": "posnr"}],
    ),
}


def _columns(table_id: str) -> dict:
    return {"columns": [{"id": f"{table_id}-c{i}"} for i in range(2)]}


def _run(embedder: MagicMock, table_ids: list[str] | None = None):
    ids = list(_TABLES) if table_ids is None else table_ids
    with (
        patch(f"{_MODULE}.fetch_semantic_table_ids", return_value=ids),
        patch(f"{_MODULE}.fetch_columns_for_table", side_effect=_columns),
        patch(f"{_MODULE}.clear_values_of_pii_columns", return_value=1) as clear,
        patch(
            f"{_MODULE}.fetch_terms_and_attributes_for_table",
            side_effect=lambda table_id: _TABLES[table_id],
        ),
    ):
        return reembed_database("db", embedder=embedder), clear


def test_every_term_is_embedded_with_its_own_attributes() -> None:
    embedder = MagicMock()
    embedder.embed_term.side_effect = lambda term, attrs: 1 + len(attrs)

    result, _ = _run(embedder)

    assert result == ReembedResult(
        tables=2, terms=2, rows_written=5, failed_terms=0, pii_columns_cleared=1
    )
    calls = {c.args[0]["name"]: c.args[1] for c in embedder.embed_term.call_args_list}
    assert [a["id"] for a in calls["Order"]] == ["a-1", "a-2"]
    assert [a["id"] for a in calls["Item"]] == ["a-3"]


def test_pii_values_are_cleared_for_this_databases_columns_before_embedding() -> None:
    order: list[str] = []
    embedder = MagicMock()
    embedder.embed_term.side_effect = lambda *_: order.append("embed") or 1

    with (
        patch(f"{_MODULE}.fetch_semantic_table_ids", return_value=["t1"]),
        patch(f"{_MODULE}.fetch_columns_for_table", side_effect=_columns),
        patch(
            f"{_MODULE}.clear_values_of_pii_columns",
            side_effect=lambda ids: order.append("clear") or 0,
        ) as clear,
        patch(
            f"{_MODULE}.fetch_terms_and_attributes_for_table",
            side_effect=lambda table_id: _TABLES[table_id],
        ),
    ):
        reembed_database("db", embedder=embedder)

    clear.assert_called_once_with(["t1-c0", "t1-c1"])
    assert order == ["clear", "embed"]


def test_a_database_without_compiled_tables_does_nothing() -> None:
    embedder = MagicMock()
    result, clear = _run(embedder, table_ids=[])

    assert result == ReembedResult(0, 0, 0, 0, 0)
    embedder.embed_term.assert_not_called()
    clear.assert_not_called()


def test_no_endpoint_configured_is_an_error() -> None:
    with (
        patch(f"{_MODULE}.fetch_semantic_table_ids", return_value=["t1"]),
        patch(f"{_MODULE}.fetch_columns_for_table", side_effect=_columns),
        patch(f"{_MODULE}.clear_values_of_pii_columns", return_value=0),
        patch(f"{_MODULE}.build_semantic_embedder", return_value=None),
        pytest.raises(ReembedError, match="No embedding endpoint"),
    ):
        reembed_database("db")


def test_stops_when_the_first_terms_all_fail() -> None:
    tables = {f"t{i}": _TABLES["t1"] for i in range(GIVE_UP_AFTER + 5)}
    embedder = MagicMock()
    embedder.embed_term.side_effect = RuntimeError(
        "DEGRADED function cannot be invoked"
    )

    with (
        patch(f"{_MODULE}.fetch_semantic_table_ids", return_value=list(tables)),
        patch(f"{_MODULE}.fetch_columns_for_table", side_effect=_columns),
        patch(f"{_MODULE}.clear_values_of_pii_columns", return_value=0),
        patch(
            f"{_MODULE}.fetch_terms_and_attributes_for_table",
            side_effect=lambda table_id: tables[table_id],
        ),
        pytest.raises(ReembedError, match="unavailable"),
    ):
        reembed_database("db", embedder=embedder)

    assert embedder.embed_term.call_count == GIVE_UP_AFTER


def test_a_failure_after_some_success_is_counted_not_fatal() -> None:
    embedder = MagicMock()
    embedder.embed_term.side_effect = [3, RuntimeError("timeout")]

    result, _ = _run(embedder)

    assert result.rows_written == 3
    assert result.failed_terms == 1


def test_a_term_that_embeds_to_nothing_counts_as_failed() -> None:
    embedder = MagicMock()
    embedder.embed_term.side_effect = [2, 0]

    result, _ = _run(embedder)

    assert (result.rows_written, result.failed_terms) == (2, 1)


@pytest.mark.parametrize(
    ("outcome", "code"),
    [
        (ReembedResult(1, 1, 2, 0, 0), 0),
        (ReembedResult(2, 2, 2, 1, 0), 2),
        (ReembedError("down"), 1),
    ],
)
def test_exit_code(outcome: object, code: int) -> None:
    kwargs = (
        {"side_effect": outcome}
        if isinstance(outcome, Exception)
        else {"return_value": outcome}
    )
    with (
        patch(f"{_MODULE}.reembed_database", **kwargs),
        patch("auto_ontology.env.load_env"),
        patch("auto_ontology.vdb.postgres.dispose_engine"),
    ):
        assert main(["--database-name", "db"]) == code
