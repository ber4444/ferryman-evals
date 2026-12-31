"""
Add Spider 1.0 *test* questions to the held-out half of the nl2sql golden set.

100 held-out questions could not tell a 2-3 point gain from luck, so this adds
more, from databases neither half used. Like build_nl2sql_golden.py it is a
one-time script, committed so the selection can be repeated and reviewed. It
fetches nothing. Download `spider_data.zip` from https://yale-lily.github.io/spider
(CC BY-SA 4.0), unpack it, then:

    python eval_harness/add_nl2sql_heldout.py --spider <unpacked>/spider_data

The existing questions are kept exactly as they are. Running it again replaces
only the questions it added before.

Spider kept its test split private until 2024. Its databases do not appear in
Spider's training or dev split, so they do not appear in either half here.

Selection has no free choices to tune. Every test question is kept if:

  * its database is not excluded below;
  * its published query passes the same filters as the first 200 questions (it
    runs, its result can tell right from wrong, and the result does not depend
    on row storage order);
  * it is the only question kept for that query. Spider words most queries two
    ways. A model tends to get both right or both wrong, so counting both would
    make the sample look larger than it is.
"""
from __future__ import annotations

import argparse
import json
import random
import sqlite3
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eval_harness import build_nl2sql_golden as build  # noqa: E402
from eval_harness import nl2sql_scorers  # noqa: E402

ID_PREFIX = "spider_test_"
SEED = 20181031

EXCLUDED_DBS = {
    "aan_1": "real paper authors, and a 15 MB dump",
}

PROVENANCE = {
    "source": "Spider 1.0 test (Yu et al., EMNLP 2018)",
    "license": "CC BY-SA 4.0",
    "url": "https://yale-lily.github.io/spider",
    "questionsAndGoldSql": "spider_data.zip test.json",
    "hardness": "Spider eval_hardness, computed from the parsed query in test.json",
    "database": "spider_data.zip test_database/*.sqlite",
}


# --- hardness, ported from taoyds/spider evaluation.py (Apache-2.0) ----------
#
# Spider publishes no label for the test split, only the function that computes
# it from the parsed query.

_LIKE = 9  # index of 'like' in Spider's WHERE_OPS


def _count_agg(units: list) -> int:
    return sum(1 for unit in units if unit[0] != 0)


def hardness(sql: dict) -> str:
    """Spider's eval_hardness: easy, medium, hard or extra."""
    conditions = [*sql["from"]["conds"][::2], *sql["where"][::2], *sql["having"][::2]]
    connectors = [*sql["from"]["conds"][1::2], *sql["where"][1::2], *sql["having"][1::2]]

    clauses = sum(map(bool, (sql["where"], sql["groupBy"], sql["orderBy"], sql["limit"] is not None)))
    clauses += max(len(sql["from"]["table_units"]) - 1, 0)
    clauses += connectors.count("or")
    clauses += sum(1 for c in conditions if c[1] == _LIKE)

    nested = sum(isinstance(value, dict) for c in conditions for value in (c[3], c[4]))
    nested += sum(sql[op] is not None for op in ("intersect", "except", "union"))

    aggregates = _count_agg(sql["select"][1]) + _count_agg(sql["where"][::2])
    aggregates += _count_agg(sql["groupBy"]) + _count_agg(sql["having"])
    if sql["orderBy"]:
        aggregates += _count_agg([u for unit in sql["orderBy"][1] for u in unit[1:3] if u])
    others = sum((aggregates > 1, len(sql["select"][1]) > 1, len(sql["where"]) > 1, len(sql["groupBy"]) > 1))

    if nested == 0:
        if clauses <= 1 and others == 0:
            return "easy"
        if (others <= 2 and clauses <= 1) or (clauses <= 2 and others < 2):
            return "medium"
        if (others > 2 and clauses <= 2) or (2 < clauses <= 3 and others <= 2):
            return "hard"
    elif nested == 1 and clauses <= 1 and others == 0:
        return "hard"
    return "extra"


# --- selection ---------------------------------------------------------------


def query_key(sql: str) -> str:
    """Two questions with the same key have the same answer query."""
    return " ".join(nl2sql_scorers.remove_distinct(nl2sql_scorers.postprocess(sql)).lower().split()).rstrip("; ")


def one_per_query(cases: list[dict], seed: int = SEED) -> list[dict]:
    """Keep one randomly chosen wording of each query in each database."""
    wordings: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for case in cases:
        wordings[case["input"]["db_id"], query_key(case["goldSql"])].append(case)
    rng = random.Random(seed)
    return sorted((rng.choice(group) for group in wordings.values()), key=lambda c: c["id"])


def dump_text(db_id: str, path: Path) -> str:
    """The database as SQL text: its tables as written, then their rows.

    Not `Connection.iterdump()`: newer Python versions refuse book_1 there,
    because one of its foreign keys points at a column that isn't unique.
    """
    lines = [
        f"-- Spider 1.0 test database `{db_id}` (Yu et al., EMNLP 2018), CC BY-SA 4.0.",
        "-- Dumped from the official spider_data.zip, test_database/.",
        "-- Generated by eval_harness/add_nl2sql_heldout.py - do not edit by hand:",
        "-- every gold result in nl2sql_golden.json is pinned to this data.",
        "BEGIN TRANSACTION;",
    ]
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        tables = conn.execute(
            "SELECT name, sql FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY rowid"
        ).fetchall()
        for name, ddl in tables:
            table = _quoted(name)
            lines.append(f"{ddl.strip()};")
            columns = [_quoted(row[1]) for row in conn.execute(f"PRAGMA table_info({table})")]
            values = " || ',' || ".join(f"quote({c})" for c in columns)
            for (row,) in conn.execute(f"SELECT {values} FROM {table} ORDER BY rowid"):
                lines.append(f"INSERT INTO {table} VALUES({row});")
    finally:
        conn.close()
    return "\n".join([*lines, "COMMIT;"]) + "\n"


def _quoted(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def valid_cases(test: list[dict], rejected: Counter) -> list[dict]:
    """The questions whose published query can be scored fairly."""
    cases = []
    reversed_dbs: dict[str, sqlite3.Connection] = {}
    for idx, ex in enumerate(test):
        db_id = ex["db_id"]
        if db_id in EXCLUDED_DBS:
            rejected[f"excluded db {db_id} ({EXCLUDED_DBS[db_id]})"] += 1
            continue
        case = {
            "id": f"{ID_PREFIX}{idx:04d}",
            "input": {"question": ex["question"], "db_id": db_id},
            "goldSql": ex["query"],
            "hardness": hardness(ex["sql"]),
            "split": "heldout",
        }
        gold = nl2sql_scorers.execute_gold(case)
        if not gold.ok:
            rejected["gold SQL fails"] += 1
            continue
        why = build.degenerate(gold.rows)
        if why:
            rejected[f"gold {why}"] += 1
            continue
        if db_id not in reversed_dbs:
            reversed_dbs[db_id] = build.reversed_copy(nl2sql_scorers._connect(db_id))
        if build.order_dependent(case, reversed_dbs[db_id]):
            rejected["gold depends on row storage order"] += 1
            continue
        case["goldRowCount"] = len(gold.rows)
        case["goldResultSha256"] = nl2sql_scorers.result_fingerprint(gold.rows)
        case["provenance"] = {**PROVENANCE, "testIndex": idx}
        cases.append(case)
    return cases


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spider", type=Path, required=True, help="the unpacked spider_data folder")
    ap.add_argument("--golden", type=Path, default=build.DEFAULT_GOLDEN)
    ap.add_argument("--db-dir", type=Path, default=build.DEFAULT_DB_DIR)
    args = ap.parse_args(argv)

    test = json.loads((args.spider / "test.json").read_text())
    existing = [c for c in json.loads(args.golden.read_text()) if not c["id"].startswith(ID_PREFIX)]
    wanted = {ex["db_id"] for ex in test} - set(EXCLUDED_DBS)
    clash = wanted & {c["input"]["db_id"] for c in existing}
    if clash:
        raise SystemExit(f"databases already in the golden set: {sorted(clash)}")

    dumps = {d: dump_text(d, args.spider / "test_database" / d / f"{d}.sqlite") for d in sorted(wanted)}
    rejected: Counter = Counter()
    with tempfile.TemporaryDirectory() as staging:
        for db_id, text in dumps.items():
            (Path(staging) / f"{db_id}.sql").write_text(text, encoding="utf-8")
        # Validate through the scorer's own loader and execution path.
        saved_dir, nl2sql_scorers.DB_DIR = nl2sql_scorers.DB_DIR, Path(staging)
        nl2sql_scorers._connect.cache_clear()
        try:
            valid = valid_cases(test, rejected)
        finally:
            nl2sql_scorers.DB_DIR = saved_dir
            nl2sql_scorers._connect.cache_clear()

    added = one_per_query(valid)
    rejected["another wording of a kept query"] = len(valid) - len(added)
    used = Counter(c["input"]["db_id"] for c in added)
    for db_id in used:
        (args.db_dir / f"{db_id}.sql").write_text(dumps[db_id], encoding="utf-8")
    args.golden.write_text(json.dumps(existing + added, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"{len(test)} test questions -> {len(added)} added, {len(existing)} existing kept")
    for reason, n in rejected.most_common():
        print(f"  rejected {n:4d}: {reason}")
    print(f"  hardness: {dict(Counter(c['hardness'] for c in added))}")
    print(f"  {len(used)} databases: {dict(used)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
