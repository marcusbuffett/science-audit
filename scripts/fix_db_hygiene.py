import argparse
from collections import Counter

from audit_db import ROOT, connect
from audit_queue_cli import VALID_ISSUE_TYPES
from psycopg import sql

SUPPORTING_FINDINGS = {
    11795: "bc10ce5ba4e0ddb721b17dd474795bee",
    11837: "17807b037a6a0c4f26b8eb021cc2ab9a",
    11903: "148f758f829f14aa61b7f71e450d7251",
    11912: "dd50539945026fbe871a5286f188ad2a",
    11957: "a21bee8a68d6733c74d95629b66fc89b",
    12085: "ed9d237a677841e3933a3ec490a689d6",
    12124: "5c7d8b230a120583edbc09f30a876442",
    12316: "940d4d5303a597b0f847a6994b1de002",
    12496: "87f5489bed358350db6471b408875285",
    12510: "0c8d4342ef5afcb3a35f4be4e6f0d095",
    12592: "d31d9ccc0fc50ea3fd5f6323637082fc",
    12632: "29bbbcd85e46ba4b6b2e5493f05d3a00",
    12644: "dd25a9bce5f5bb26c19e88490c128ca8",
    12645: "7db868b0077fb848b9c1c135f055552e",
    12665: "1059e4d58706e0b72e14f52359f0fc84",
    12685: "73a0b2c1e77b9c544dbf3ef273c34500",
    12713: "84506854eb1c144ee5dc38bb97d11bed",
    12735: "39ea07e421e266d701113ad23aec6548",
    12747: "bb098e7a84b6dee87e0e3765da3aaa65",
    12750: "a296015a985e2de7ffb4b129d4e758df",
    12770: "a69958c88ca2f7324e9ca685def0544f",
    12775: "a037755c5d3939fd9ec54cab57b85eae",
    12789: "c551de351848d02dfdd5398561e38e0a",
    12812: "235fb38749e61a8a32f8af2c298d897e",
    12814: "11ed563e7e4b537c86d47c809dadb88e",
    12847: "098e4f5b44e323f5361722e8af02f75f",
}

ALIASES = {
    "image_duplication": "unexplained_image_duplication",
    "image_reuse": "unexplained_image_duplication",
    "data_duplication": "vector_or_data_duplication",
    "source_data_duplication": "vector_or_data_duplication",
    "source_data_duplicate_rows": "vector_or_data_duplication",
    "source_data_duplicate_series": "vector_or_data_duplication",
    "duplicated_data": "vector_or_data_duplication",
    "duplicate_values": "vector_or_data_duplication",
    "statistics": "miscalculation_or_reporting",
    "statistical_analysis": "miscalculation_or_reporting",
    "statistical_errors": "miscalculation_or_reporting",
    "statistical_error": "miscalculation_or_reporting",
    "statistical_reporting_error": "miscalculation_or_reporting",
    "statistical_inconsistency": "miscalculation_or_reporting",
    "statistical_inconsistencies": "miscalculation_or_reporting",
    "mathematical_error": "miscalculation_or_reporting",
    "data_analysis_error": "miscalculation_or_reporting",
    "fabricated_or_synthetic_data": "synthetic_or_prng_data",
}


REVIEWED_DUPLICATIONS = {
    "Data Fabrication & Synthetic Data": {11759},
    "Data inconsistency": {12312},
    "Source Data numerical pattern": {10702},
    "Source data anomaly": {10562},
    "Source data inconsistency": {12537},
    "data_anomalies": {11736},
    "data_fabrication": {11811},
    "data_fabrication_or_duplication": {11698},
    "data_inconsistency": {12798},
    "data_integrity": {
        10449,
        10477,
        10480,
        10482,
        10483,
        10511,
        10515,
        10516,
        10561,
        10566,
        10568,
        10582,
        10661,
        10703,
        10737,
        10865,
        10936,
        11694,
        11827,
    },
    "data_manipulation": {10641},
    "duplication": {10578},
    "source_data": {10536, 10540},
    "source_data_anomaly": {10445, 10468, 10520, 10523, 10550, 10647, 10648, 10682, 10691},
    "source_data_forensics": {10510, 10535, 10564, 10565, 10573, 10585, 10603, 10618, 10622, 10663},
    "source_data_formula": {10630},
    "source_data_integrity": {
        10470,
        10502,
        10509,
        10538,
        10605,
        10606,
        10607,
        10623,
        10659,
        10707,
        10718,
        11782,
    },
    "source_data_manipulation": {10609},
    "source_data_numeric_anomaly": {10472},
    "source_data_numerical": {10581},
    "source_data_repeated_digit_tails": {10803},
    "source_data_replicate_relationships": {10805},
}


def category_for(row):
    if row["issue_type"] != "other":
        return row["issue_type"]
    old = row["category_canonical"]
    if row["id"] in REVIEWED_DUPLICATIONS.get(old, ()):
        return "vector_or_data_duplication"
    if (row["id"], old) in {(12540, "statistical_inconsistency"), (11718, "synthetic_data")}:
        return "impossible_statistics"
    return ALIASES.get(old.strip().lower().replace(" ", "_"))


def fix_findings(conn, apply):
    rows = conn.execute(
        """
        SELECT id, category_canonical, issue_type,
               CASE WHEN effective_verdict = 'confirmed'
                      AND effective_severity = 'critical'
                      AND conclusion_impact = 'undermines_key_figure'
                      AND evidence_json #>> '{reader_brief,scope_tone}' = 'amber'
                    THEN md5(jsonb_build_array(
                        paper_id, lay_title,
                        evidence_json #>> '{reader_brief,scope_verdict}',
                        evidence_json #>> '{reader_brief,scope_explanation}'
                    )::text) END AS scope_signature
        FROM findings
        WHERE category_canonical <> ALL(%s) OR id = ANY(%s)
        ORDER BY id
        """
        + (" FOR UPDATE" if apply else ""),
        (sorted(VALID_ISSUE_TYPES), list(SUPPORTING_FINDINGS)),
    ).fetchall()
    grades = []
    categories = {}
    counts = Counter()
    for row in rows:
        fid = row["id"]
        if fid in SUPPORTING_FINDINGS and SUPPORTING_FINDINGS[fid] == row["scope_signature"]:
            grades.append(fid)
        old = row["category_canonical"]
        if old not in VALID_ISSUE_TYPES:
            new = category_for(row)
            counts[old, new or "(unresolved)"] += 1
            if new:
                categories[fid] = new

    print(f"critical -> high: {len(grades)} {grades}")
    for (old, new), count in sorted(counts.items()):
        print(f"{old!r} -> {new}: {count}")
    print(
        f"Noncanonical: {counts.total()}, normalize: {len(categories)}, unresolved: {counts.total() - len(categories)}"
    )
    if apply and grades:
        conn.execute(
            "UPDATE findings SET effective_severity = 'high', updated_at = now() WHERE id = ANY(%s)",
            (grades,),
        )
    if apply and categories:
        conn.execute(
            """
            UPDATE findings f SET category_canonical = c.category, updated_at = now()
            FROM unnest(%s::bigint[], %s::text[]) AS c(id, category)
            WHERE f.id = c.id
            """,
            (list(categories), list(categories.values())),
        )


def fix_sequences(conn, apply):
    for table in ("findings", "reviews", "scanner_hits"):
        row = conn.execute(
            """
            SELECT column_default, is_identity, pg_get_serial_sequence(table_name, 'id') AS owned
            FROM information_schema.columns
            WHERE table_schema = current_schema() AND table_name = %s AND column_name = 'id'
            """,
            (table,),
        ).fetchone()
        default = row["column_default"]
        if row["is_identity"] == "YES" or (default and default.startswith("nextval(")):
            print(f"{table}.id: {default or 'identity'}, owned: {row['owned']}")
            continue
        if default is not None:
            raise ValueError(f"Unexpected {table}.id default: {default}")
        target = sql.Identifier(table)
        if apply:
            conn.execute(sql.SQL("LOCK TABLE {} IN ACCESS EXCLUSIVE MODE").format(target))
        start = conn.execute(
            sql.SQL("SELECT COALESCE(MAX(id), 0) + 1 AS start FROM {}").format(target)
        ).fetchone()["start"]
        name = row["owned"] or f"{table}_id_seq"
        print(f"{table}.id: attach {name} starting at {start}")
        if not apply:
            continue
        if row["owned"]:
            seq = sql.Identifier(*name.split("."))
            conn.execute(sql.SQL("ALTER SEQUENCE {} RESTART WITH {}").format(seq, start))
        else:
            conn.execute(
                sql.SQL("CREATE SEQUENCE {} START WITH {} OWNED BY {}.id").format(
                    sql.Identifier(name), start, target
                )
            )
        conn.execute(
            sql.SQL("ALTER TABLE {} ALTER COLUMN id SET DEFAULT nextval({}::regclass)").format(target, name)
        )


def seed_cursors(conn, apply):
    exists = conn.execute("SELECT to_regclass('sweep_cursors') IS NOT NULL AS present").fetchone()["present"]
    print("sweep_cursors:", "exists" if exists else "create")
    if apply and not exists:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sweep_cursors (
                sweep_name TEXT NOT NULL,
                item_key TEXT NOT NULL,
                checked_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                PRIMARY KEY (sweep_name, item_key)
            )
            """
        )
    directory = ROOT / "data_tmp" / "cross_paper_450k"
    for path in sorted(directory.glob("v17_checked_*.txt")):
        name = path.stem.removeprefix("v17_checked_")
        keys = sorted({line.strip() for line in path.read_text().splitlines() if line.strip()})
        if apply:
            missing = conn.execute(
                """
                INSERT INTO sweep_cursors (sweep_name, item_key)
                SELECT %s, unnest(%s::text[]) ON CONFLICT DO NOTHING
                """,
                (name, keys),
            ).rowcount
        elif exists:
            missing = (
                len(keys)
                - conn.execute(
                    "SELECT count(*) AS n FROM sweep_cursors WHERE sweep_name = %s AND item_key = ANY(%s)",
                    (name, keys),
                ).fetchone()["n"]
            )
        else:
            missing = len(keys)
        print(f"{name}: {len(keys)} distinct, {missing} new")


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    print("Apply" if args.apply else "Dry run")
    with connect() as conn:
        conn.read_only = not args.apply
        if args.apply:
            conn.execute("SET LOCAL lock_timeout = '5s'")
            conn.execute("SELECT pg_advisory_xact_lock(99001)")
        fix_sequences(conn, args.apply)
        seed_cursors(conn, args.apply)
        fix_findings(conn, args.apply)
    if args.apply:
        print("Committed")


if __name__ == "__main__":
    main()
