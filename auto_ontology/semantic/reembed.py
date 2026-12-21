# SPDX-FileCopyrightText: Copyright (c) 2026 Bhim Sunny Raj Bolluru
# SPDX-License-Identifier: Apache-2.0

"""Rebuild the semantic vectors of one database, with no LLM calls.

A compile embeds each Term and its ColumnAttributes as it writes them
(:mod:`auto_ontology.semantic.visit_enter`). When the embedding endpoint is
down, the Terms and attributes are still written but their vectors are not,
and nothing tries again: a compile only visits tables without a Term. Search,
chat and semantic FK resolution then cannot find those nodes. This writes the
vectors again for every compiled table of one database::

    uv run python -m auto_ontology.semantic.reembed --database-name <name>

The vectors are upserted by node id, so a run is idempotent and may be repeated
after a partial failure. Values of ``PII``-tagged columns are cleared from the
catalog first (:func:`~auto_ontology.dal.pii.clear_values_of_pii_columns`,
scoped to this database's columns), so no tagged value reaches a vector.

When the first terms all fail, the endpoint is taken to be unavailable and the
run stops instead of working through every table.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections import defaultdict
from dataclasses import dataclass

from auto_ontology.dal.datasources import fetch_columns_for_table
from auto_ontology.dal.pii import clear_values_of_pii_columns
from auto_ontology.dal.terms import (
    fetch_semantic_table_ids,
    fetch_terms_and_attributes_for_table,
)
from auto_ontology.semantic.embed import SemanticEmbedder, build_semantic_embedder

logger = logging.getLogger(__name__)

#: Consecutive failed Terms, with none written yet, after which the endpoint is
#: taken to be down.
GIVE_UP_AFTER = 3


class ReembedError(RuntimeError):
    """The vectors could not be rebuilt at all (no endpoint, or it is down)."""


@dataclass(frozen=True, slots=True)
class ReembedResult:
    tables: int
    terms: int
    rows_written: int
    failed_terms: int
    pii_columns_cleared: int


def _column_ids(table_ids: list[str]) -> list[str]:
    ids: list[str] = []
    for table_id in table_ids:
        table = fetch_columns_for_table(table_id) or {}
        ids.extend(str(c["id"]) for c in table.get("columns") or [] if c.get("id"))
    return ids


def reembed_database(
    database_name: str, embedder: SemanticEmbedder | None = None
) -> ReembedResult:
    """Embed every Term and ColumnAttribute of *database_name* again."""
    table_ids = fetch_semantic_table_ids(database_name)
    if not table_ids:
        logger.info("reembed: %s has no compiled tables", database_name)
        return ReembedResult(0, 0, 0, 0, 0)

    cleared = clear_values_of_pii_columns(_column_ids(table_ids))

    embedder = embedder or build_semantic_embedder(database_name)
    if embedder is None:
        raise ReembedError("No embedding endpoint is configured (EMBED_API_KEY).")

    terms_seen = written = failed = 0
    for table_id in table_ids:
        terms, attrs = fetch_terms_and_attributes_for_table(table_id)
        by_term: dict[str, list[dict]] = defaultdict(list)
        for attr in attrs:
            if attr.get("term_name"):
                by_term[attr["term_name"]].append(attr)
        for term in terms:
            terms_seen += 1
            try:
                rows = embedder.embed_term(term, by_term.get(term["name"], []))
            except Exception as err:
                rows = 0
                logger.warning("reembed: Term %s failed: %s", term.get("name"), err)
            if rows:
                written += rows
            else:
                failed += 1
                if written == 0 and failed >= GIVE_UP_AFTER:
                    raise ReembedError(
                        f"The first {failed} Terms of {database_name} got no vectors; "
                        "the embedding endpoint looks unavailable. Nothing else was tried."
                    )
    result = ReembedResult(len(table_ids), terms_seen, written, failed, cleared)
    logger.info(
        "reembed %s: %d table(s), %d Term(s), %d vector row(s) written, "
        "%d Term(s) failed, %d PII column(s) cleared",
        database_name,
        result.tables,
        result.terms,
        result.rows_written,
        result.failed_terms,
        result.pii_columns_cleared,
    )
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Rebuild the semantic vectors of one database (no LLM calls)"
    )
    parser.add_argument("--database-name", required=True)
    args = parser.parse_args(argv)

    from auto_ontology.env import load_env
    from auto_ontology.vdb.postgres import dispose_engine

    load_env()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    try:
        result = reembed_database(args.database_name)
    except ReembedError as err:
        logger.error("reembed %s: %s", args.database_name, err)
        return 1
    finally:
        dispose_engine()
    return 0 if result.failed_terms == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
