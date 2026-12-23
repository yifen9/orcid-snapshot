# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "duckdb>=2.0",
#     "pyarrow>=21",
# ]
# ///
import argparse
import json
import re
import shutil
import sys
import unicodedata
from pathlib import Path

import duckdb
import pyarrow as pa

DATA = Path.home() / "Documents/data/orcid"
FORMAT = dict.fromkeys(
    c for c in range(sys.maxunicode + 1) if unicodedata.category(chr(c)) == "Cf"
)
SPACE = re.compile("[\t\n\v\f\r \x85\xa0  -     　]+")


def canon(text):
    folded = unicodedata.normalize("NFKC", text).casefold().translate(FORMAT)
    return SPACE.sub(" ", folded).strip(" ")


def keys(con, source, name):
    raw = con.sql(f"select distinct raw from {source}").to_arrow_table()
    raw = raw.column(0).to_pylist()
    con.register("pairs", pa.table({"raw": raw, "canonical": [canon(s) for s in raw]}))
    con.execute(f"create table {name} as select * from pairs")
    con.unregister("pairs")
    return len(raw)


def canonical(con, raw, keys_, name, part, extra, column, order):
    part_cols = "".join(f"{p}, " for p in part)
    part_by = ", ".join(["canonical", *part])
    con.execute(
        f"""
        create table {name} as
        with spell as (
            select {part_cols}canonical, raw, sum(mentions) as m
            from {raw} join {keys_} using (raw)
            group by all
        ),
        best as (
            select {part_cols}canonical, raw as text,
                sum(m) over (partition by {part_by}) as mentions,
                row_number() over (partition by {part_by} order by m desc, raw) as r
            from spell
        ),
        extra as (
            select {part_cols}canonical, {extra}
            from {raw} join {keys_} using (raw)
            group by all
        )
        select
            (row_number() over (order by {order}) - 1)::UINTEGER as id,
            {part_cols}canonical, text, mentions::UBIGINT as mentions, {column}
        from best join extra using ({part_by})
        where r = 1
        """
    )


def write(con, sql, path):
    con.execute(f"copy ({sql}) to '{path}' (format parquet, compression zstd)")
    return con.execute(f"select count(*) from '{path}'").fetchall()[0][0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--release", type=Path, default=DATA / "2026-10")
    parser.add_argument(
        "--evidence", type=Path, default=DATA / "openalex-2026-10-14/person_years"
    )
    parser.add_argument("--out", type=Path, default=DATA / "embed/bge-m3/v2/inputs")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--memory", default="8GB")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    spill = args.out / ".spill"
    con = duckdb.connect()
    con.execute(f"set threads = {args.threads}")
    con.execute(f"set memory_limit = '{args.memory}'")
    con.execute(f"set temp_directory = '{spill}'")
    con.execute("set preserve_insertion_order = false")

    def src(table):
        return f"read_parquet('{args.release}/{table}/*.parquet')"

    summary = {}
    con.execute(
        f"create table evidence as select distinct orcid from read_parquet('{args.evidence}/*.parquet')"
    )
    con.execute(
        f"""
        create table affiliation as
        select a.section, a.role_title, a.department, e.orcid is not null as evidence
        from {src("affiliations")} as a left join evidence as e using (orcid)
        where a.role_title is not null or a.department is not null
        """
    )
    con.execute(
        """
        create table role_raw as
        select role_title as raw, section, count(*) as mentions, bool_or(evidence) as labelled
        from affiliation where role_title is not null group by all
        """
    )
    con.execute(
        """
        create table department_raw as
        select department as raw, count(*) as mentions, bool_or(evidence) as labelled
        from affiliation where department is not null group by all
        """
    )
    con.execute("drop table affiliation")

    summary["role_raw"] = keys(con, "role_raw", "role_keys")
    canonical(
        con,
        "role_raw",
        "role_keys",
        "role_titles",
        ["section"],
        "bool_or(labelled) as labelled",
        "labelled",
        "mentions desc, section, canonical",
    )
    summary["role_titles"] = write(
        con,
        "select id, section, canonical, text, mentions, labelled from role_titles order by id",
        args.out / "role_titles.parquet",
    )
    summary["role_title_map"] = write(
        con,
        """
        select r.raw, r.section, n.id as role_id, r.mentions::UBIGINT as mentions
        from role_raw as r join role_keys using (raw) join role_titles as n using (section, canonical)
        order by role_id, raw
        """,
        args.out / "role_title_map.parquet",
    )
    con.execute("drop table role_raw; drop table role_keys; drop table role_titles")

    summary["department_raw"] = keys(con, "department_raw", "department_keys")
    canonical(
        con,
        "department_raw",
        "department_keys",
        "departments",
        [],
        "bool_or(labelled) as labelled",
        "labelled",
        "mentions desc, canonical",
    )
    summary["departments"] = write(
        con,
        "select id, canonical, text, mentions, labelled from departments order by id",
        args.out / "departments.parquet",
    )
    summary["department_map"] = write(
        con,
        """
        select r.raw, n.id as department_id, r.mentions::UBIGINT as mentions
        from department_raw as r join department_keys using (raw) join departments as n using (canonical)
        order by department_id, raw
        """,
        args.out / "department_map.parquet",
    )
    con.execute(
        "drop table department_raw; drop table department_keys; drop table departments"
    )

    con.close()
    shutil.rmtree(spill, ignore_errors=True)
    print(json.dumps(summary, indent=2))


main()
