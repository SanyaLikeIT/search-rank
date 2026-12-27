"""Check published aggregate evidence without access to any raw query text."""

import math
from pathlib import Path

from .common import CFG, ROOT, checksum, digest, read, revision
from .metrics import bootstrap


def evaluation_code() -> str:
    code = revision(
        "benchmark",
        "engine",
        "features",
        "train",
        "metrics",
        "verify",
        "lexical",
        "dense",
        "text",
        "options",
        "routing",
        "trees",
        "accelerate",
        "backends",
        "exchange",
    )
    return digest([code, checksum(ROOT / "requirements-research.lock")])


def evidence(rows: list[dict]) -> list[list]:
    return [[r["baseline"], r["ranker"]] for r in rows]


def publish(root: Path, target: Path) -> None:
    from .common import save

    run = root / "runs" / read(root / "latest.json")["run"]
    verify(root, run / "metrics.json")
    save(target / "metrics.json", read(run / "metrics.json"))
    save(target / "paired.json", read(run / "paired.json"))
    save(target / "manifest.json", read(root / "manifest.json"))
    with (target / "pareto.svg").open("wb") as file:
        file.write((run / "pareto.svg").read_bytes())


def verify(root: Path, report: Path | None = None) -> dict:
    if report is None:
        if not (root / "latest.json").is_file():
            return {"report": "not verified · нет локального отчёта"}
        report = root / "runs" / read(root / "latest.json")["run"] / "metrics.json"
    if not report.is_file():
        return {"report": "not verified · отсутствует файл"}
    m = read(report)
    if "fingerprint" not in m:
        return {"report": "historical", "code_matches": m.get("code") == evaluation_code()}
    if m["code"] != evaluation_code() or m["config"] != CFG:
        raise ValueError("Evaluation revision mismatch")
    result = {"code": "verified"}
    manifest = report.parent / "manifest.json"
    for path in dict.fromkeys([manifest, root / "manifest.json"]):
        if not path.exists():
            continue
        meta = read(path)
        if (
            any(m[k] != meta[k] for k in ("catalog", "source", "split_hash", "profile", "seed"))
            or meta["key"] != m["data_key"]
        ):
            raise ValueError("Source or split mismatch")
        if (
            meta["tables"]["products.parquet"] != meta["catalog"]
            or meta["tables"]["splits.parquet"] != meta["split_hash"]
        ):
            raise ValueError("Broken manifest")
        result["manifest"] = "verified"
    if "manifest" not in result:
        result["manifest"] = "not verified"
    if (root / "manifest.json").exists():
        for name, expected in read(root / "manifest.json")["tables"].items():
            if not (root / name).is_file():
                result[name] = "not verified"
            elif checksum(root / name) != expected:
                raise ValueError("Table checksum mismatch")
        try:
            from .engine import Engine

            engine = Engine(root, cross=m["cross_count"] > 0)
            if engine.key != m["fingerprint"] or read(root / "decision.json") != m["decision"]:
                raise ValueError("Serving fingerprint mismatch")
            result["model"] = "verified"
        except FileNotFoundError:
            result["model"] = "not verified"
    else:
        result["model"] = "not verified"
    pairs = report.parent / "paired.json"
    if not pairs.is_file():
        return {**result, "numeric": "not verified"}
    rows = read(pairs)
    if digest(rows) != m["paired_hash"] or len(rows) != m["judged"]["ranker"]["queries"]:
        raise ValueError("Paired rows mismatch")
    values = [(a, b) for a, b in rows if a is not None and b is not None]
    diffs = [b - a for a, b in values]
    if (
        bootstrap(sorted(diffs)) != m["paired"]
        or sum(d > 0 for d in diffs) != m["wins"]
        or sum(d < 0 for d in diffs) != m["losses"]
    ):
        raise ValueError("Bootstrap mismatch")
    for col, name in enumerate((m["decision"]["primary"], "ranker")):
        metric = m["judged"][name]
        if metric["ndcg10_n"] != len(values) or (
            values
            and not math.isclose(
                sum(row[col] for row in values) / len(values), metric["ndcg10"], abs_tol=1e-12
            )
        ):
            raise ValueError("Macro mean mismatch")
    for track in ("judged", "retrieval", "cascade_judged", "cascade_retrieval"):
        count = m["cross_count"] if track.startswith("cascade") else len(rows)
        if count and not m[track]:
            raise ValueError("Missing track")
        for stats in m[track].values():
            if stats["queries"] != count:
                raise ValueError("Track size mismatch")
            if (
                "unjudged10" in stats
                and stats["unjudged10"] is not None
                and not math.isclose(stats["unjudged10"] + stats["judged10"], 1)
            ):
                raise ValueError("Inconsistent coverage")
            for key, v in stats.items():
                if key.endswith("_n") or key in {"queries", "no_exact", "zero_idcg", "returned10"}:
                    continue
                if v is not None and not 0 <= v <= 1.000000000001:
                    raise ValueError("Metric out of range")
    return {**result, "numeric": "verified", "run": m["run"]}
