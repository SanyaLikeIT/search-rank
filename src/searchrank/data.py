"""Inspect the source before sampling any complete groups."""

from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from .common import CFG, SEED, atomic, checksum, digest, read, revision, save
from .download import OFFICIAL, PREFIX
from .fixture import fixture
from .text import clean, normalize

REFERENCE = {"train": [20888, 419653], "test": [8956, 181701]}
TABLES = ("products", "queries", "qrels", "splits")


def inspect_file(path: Path) -> dict:
    with path.open("rb") as f:
        header = f.read(256).lstrip().lower()
    if header.startswith(b"version https://git-lfs"):
        raise ValueError(f"{path.name} is a Git LFS pointer")
    if header.startswith(b"<"):
        raise ValueError(f"{path.name} is HTML")
    info = {"sha256": checksum(path)}
    if path.suffix == ".parquet":
        parquet = pq.ParquetFile(path)
        info.update(rows=parquet.metadata.num_rows, columns=parquet.schema_arrow.names)
    else:
        with path.open() as f:
            if f.readline().strip() != "query_id,source":
                raise ValueError("Invalid sources CSV")
            info["rows"] = sum(1 for _ in f)
    return info


def partition(rows: list[tuple], profile: str) -> tuple[list[dict], list[str]]:
    test = {normalize(text) for _, text, split in rows if split == "test"}
    result = []
    seen = set()
    overlap = set()
    for qid, text, official in rows:
        norm = normalize(text)
        if qid in seen or official not in {"train", "test"}:
            raise ValueError("Conflicting query text or split")
        seen.add(qid)
        if official == "test":
            part = "test"
        elif norm in test:
            part = "quarantine"
            overlap.add(norm)
        else:
            part = "dev" if int(digest([SEED, norm]), 16) % 100 < 15 else "fit"
        result.append(dict(qid=qid, query=text, normalized=norm, official=official, part=part))
    if profile == "local":
        result = [
            item
            for part, limit in CFG["local"].items()
            for item in sorted(
                (r for r in result if r["part"] == part),
                key=lambda r: digest([SEED, "sample", r["qid"]]),
            )[:limit]
        ]
    return sorted(result, key=lambda r: r["qid"]), sorted(overlap)


def inputs(root: Path, source: str) -> tuple[dict, dict]:
    if source == "tasksource":
        meta = read(root / "shards.json")
        if meta["revision"] != CFG[source] or len(meta["files"]) != 15:
            raise ValueError("Expected complete pinned tasksource export")
        paths = {
            name: root / name
            for name in meta["files"]
            if name == Path(name).name and name.startswith(("train-", "test-"))
        }
        info = {k: inspect_file(p) for k, p in paths.items()}
        if {k: v["sha256"] for k, v in info.items()} != meta["files"]:
            raise ValueError("Fallback shard mismatch")
    else:
        paths = {k: root / (PREFIX + k + ".parquet") for k in ("examples", "products")}
        csv = root / (PREFIX + "sources.csv")
        if csv.exists():
            paths["sources"] = csv
        info = {k: inspect_file(p) for k, p in paths.items()}
    return paths, info


def audit(c: duckdb.DuckDBPyConnection, paths: dict, source: str) -> dict:
    def sql(stmt):
        return c.execute(stmt).fetchall()

    if source == "tasksource":
        for part in ("train", "test"):
            c.read_parquet(
                [str(v) for k, v in paths.items() if k.startswith(part + "-")]
            ).create_view(part)
        sql(
            "create view e as select *, 'train' as split from train union all select *, 'test' as split from test"
        )
        sql("create view p as select * from e where small_version=1")
    else:
        for name, key in [("e", "examples"), ("p", "products")]:
            c.read_parquet(str(paths[key])).create_view(name)
    stats = {
        "observed": sql(
            "select product_locale,small_version,split,count(*) from e group by all order by all"
        )
    }
    sql("""create temp table pairs as select query_id::varchar qid, query, split, product_id::varchar pid,product_locale,
        case upper(esci_label) when 'EXACT' then 'E' when 'SUBSTITUTE' then 'S' when 'COMPLEMENT' then 'C'
        when 'IRRELEVANT' then 'I' else esci_label end grade from e where product_locale='us' and small_version=1""")
    counts = {
        s: [n, m]
        for s, n, m in sql("select split,count(distinct qid),count(*) from pairs group by split")
    }
    stats.update(
        before=counts,
        reference=REFERENCE,
        difference={
            s: [a - b for a, b in zip(counts.get(s, [0, 0]), v, strict=True)]
            for s, v in REFERENCE.items()
        },
        labels=dict(sql("select grade,count(*) from pairs group by grade")),
        duplicate_pairs=sql("select count(*)-count(distinct(qid,pid)) from pairs")[0][0],
        invalid=sql(
            "select count(*) from pairs where grade is null or grade not in ('E','S','C','I') or query is null or qid is null or pid is null"
        )[0][0],
    )
    sql("""create view metadata as select product_id::varchar pid, product_locale,product_title title,
        product_brand brand,product_color color,product_bullet_point bullet from p where product_locale='us'""")
    sql(
        """create temp table duplicates as select pid from metadata group by pid having count(*)>1"""
    )
    stats["duplicate_product_keys"] = sql("select count(*) from duplicates")[0][0]
    stats["conflicts"] = (
        sql("""select count(*) from (select pid from metadata semi join duplicates using(pid)
        group by pid having count(distinct (title,brand,color,bullet))>1)""")[0][0]
        if stats["duplicate_product_keys"]
        else 0
    )
    stats["unmatched"] = sql(
        "select count(*) from pairs anti join metadata using(product_locale,pid)"
    )[0][0]
    stats["null_titles"] = sql("select count(distinct pid) from metadata where title is null")[0][0]
    if any(stats[k] for k in ("invalid", "duplicate_pairs", "conflicts", "unmatched")) or (
        source != "tasksource" and stats["duplicate_product_keys"]
    ):
        raise ValueError(f"Data contract failed: {stats}")
    return stats


def prepare(root: Path, out: Path, profile: str, source: str = "amazon") -> dict:
    if profile == "fixture":
        source = "fixture"
        root = out / "input"
        fixture(root)
    paths, info = inputs(root, source)
    key = digest([info, source, profile, revision("text", "data", "fixture", "download")])
    manifest = out / "manifest.json"
    if manifest.exists():
        old = read(manifest)
        if old["key"] == key and all(
            (out / f).exists() and checksum(out / f) == h for f, h in old["tables"].items()
        ):
            return old
    out.mkdir(exist_ok=True, parents=True)
    with duckdb.connect(
        config={
            "threads": 1,
            "preserve_insertion_order": False,
            "memory_limit": "1100MB",
            "temp_directory": str(out / "spill"),
        }
    ) as c:
        stats = audit(c, paths, source)
        rows = c.execute("select distinct qid,query,split from pairs").fetchall()
        groups, overlap = partition(rows, profile)
        if not groups:
            raise ValueError("No matching query groups")
        c.register("selected", pa.Table.from_pylist(groups))
        c.execute(
            "create temp table pool as select distinct pid, product_locale from pairs semi join selected using(qid)"
        )
        distinct = "distinct" if source == "tasksource" else ""
        products = c.sql(f"""select {distinct} pid, title,brand,color,bullet from metadata
            semi join pool using(product_locale,pid) order by pid""").to_arrow_reader(8192)
        with atomic(out / "products.parquet") as path:
            schema = pa.schema(
                [
                    ("id", pa.int32()),
                    *[
                        (k, pa.string())
                        for k in ("pid", "locale", "title", "brand", "color", "bullet")
                    ],
                ]
            )
            size = 0
            with pq.ParquetWriter(path, schema) as writer:
                for batch in products:
                    items = batch.to_pylist()
                    for row in items:
                        row.update(id=size, locale="us")
                        for k in ("title", "brand", "color", "bullet"):
                            row[k] = clean(row[k])
                        row["bullet"] = row["bullet"][:256]
                        size += 1
                    writer.write_table(pa.Table.from_pylist(items, schema=schema))
        c.read_parquet(str(out / "products.parquet")).create_view("catalog")
        for table, stmt in {
            "queries": "select qid,query from selected order by qid",
            "splits": "select qid,official,part,normalized from selected order by qid",
            "qrels": "select qid,id,grade from pairs join selected using(qid) join catalog using(pid) order by qid,id",
        }.items():
            with atomic(out / (table + ".parquet")) as tmp:
                c.sql(stmt).write_parquet(str(tmp))
        stats.update(
            selected=dict(Counter(r["part"] for r in groups)),
            overlap_count=len(overlap),
            overlap_hash=digest(overlap),
            labels_by_part=c.execute(
                "select part,grade,count(*) from selected join pairs using(qid) group by all order by all"
            ).fetchall(),
        )
    tables = {f + ".parquet": checksum(out / (f + ".parquet")) for f in TABLES}
    retrieved = root / "retrieved.json"
    pinned = source == "tasksource" or (
        source == "amazon" and all(info[k]["sha256"] == v for k, v in OFFICIAL.items())
    )
    result = dict(
        key=key,
        source=source,
        profile=profile,
        seed=SEED,
        inputs=info,
        stats=stats,
        tables=tables,
        catalog=tables["products.parquet"],
        count=size,
        split_hash=tables["splits.parquet"],
        revision=CFG.get(source) if pinned else None,
        retrieved=read(retrieved)["date"] if retrieved.exists() else None,
        processed=datetime.now(UTC).isoformat(),
        authors="SearchRank synthetic" if source == "fixture" else "Reddy et al. (2022)",
        url={
            "amazon": "https://github.com/amazon-science/esci-data/tree/main/shopping_queries_dataset",
            "tasksource": "https://huggingface.co/datasets/tasksource/esci",
            "fixture": None,
        }[source],
        terms="See DATA_CARD.md. Local analysis only. No raw redistribution.",
        changes="US small_version=1, grouped hash split, HTML to text, bullet limited to 256 characters, sorted dense IDs",
    )
    save(manifest, result)
    return result
