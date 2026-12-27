"""Separate full judged scoring from unconstrained candidate generation."""

import importlib.metadata
import math
import resource
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from .common import CFG, SEED, atomic, digest, doctor, read, save
from .engine import Engine, Pool, elapsed
from .features import NAMES, fusion, rank
from .metrics import aggregate, bootstrap, judged, retrieval
from .routing import weight
from .text import tokens
from .train import Group, groups
from .verify import evaluation_code, evidence


def orders(engine: Engine, pool: Pool, catalog: bool, query: str = "") -> dict[str, list[int]]:
    scores = pool.simple(engine.params["alpha"])
    scores["ranker"] = engine.predict(pool.x)
    for kind in engine.extras:
        scores[kind] = engine.predict(pool.x, kind)
    if engine.router:
        scores["adaptive"] = fusion(pool.x[:, 0], pool.x[:, 2], weight(engine.router, query))
    result = {name: rank(pool.ids, v) for name, v in scores.items()}
    if catalog:
        result.update(pool.lists)
        lexical = set(pool.lists["bm25"]) | set(pool.lists["tfidf"])
        result["phrase"] = [i for i in result["phrase"] if i in lexical]
    return result


def compact(engine: Engine, g: Group, order: list[int]) -> list[dict]:
    return [
        dict(
            pid=engine.items[i]["pid"],
            title=engine.items[i]["title"][:125],
            grade=g.labels.get(i, "?"),
        )
        for i in order[:10]
    ]


def compare(engine: Engine, queries: list[Group], primary: str, cross_ids: set[str]) -> tuple:
    track_a, track_b, sub_a, sub_b = [defaultdict(list) for _ in range(4)]
    pairs = []
    for group in queries:
        text = group.query
        # The catalog pass has no access to the judged IDs or labels.
        pool = engine.pool(text)
        b = orders(engine, pool, True, text)
        judged_pool = engine.pool(text, group.ids)
        a = orders(engine, judged_pool, False, text)
        if group.qid in cross_ids:
            a["cascade"] = engine.rerank(text, a["ranker"])[0]
            b["cascade"] = engine.rerank(text, b["ranker"])[0]
        for name, ids in a.items():
            row = judged(ids, group.labels)
            if name != "cascade":
                track_a[name].append(row)
            if group.qid in cross_ids:
                sub_a[name].append(row)
        for name, ids in b.items():
            row = retrieval(ids, group.labels, pool.ids.tolist())
            if name != "cascade":
                track_b[name].append(row)
            if group.qid in cross_ids:
                sub_b[name].append(row)
        base = track_a[primary][-1]["ndcg10"]
        learned = track_a["ranker"][-1]["ndcg10"]
        words = tokens(text)
        pairs.append(
            dict(
                qid=group.qid,
                query=text,
                baseline=base,
                ranker=learned,
                delta=learned - base if base is not None else None,
                short=len(words) <= 2,
                long=len(words) >= 5,
                numeric=any(c.isdigit() for c in text),
                brand=bool(judged_pool.x[:, NAMES.index("brand")].any()),
                before=compact(engine, group, a[primary]),
                after=compact(engine, group, a["ranker"]),
            )
        )
    tracks = [
        {name: aggregate(rows) for name, rows in t.items()}
        for t in (track_a, track_b, sub_a, sub_b)
    ]
    return *tracks, pairs


def distribution(values: list[float]) -> dict:
    return dict(
        zip(["p50", "p95", "p99"], np.percentile(values, [50, 95, 99]).tolist(), strict=True)
    )


def profile(engine: Engine, mix: list[Group], samples: int) -> dict:
    results = {}
    for method in engine.methods:
        for i in range(2):
            engine.search(mix[i % len(mix)].query, method=method)
        timings = defaultdict(list)
        start = time.perf_counter()
        for i in range(samples):
            response = engine.search(mix[i % len(mix)].query, method=method)
            for name, value in response["timings"].items():
                timings[name].append(value)
        seconds = time.perf_counter() - start
        results[method] = dict(
            samples=samples,
            warmups=2,
            qps=samples / seconds,
            stages_ms={name: distribution(v) for name, v in timings.items()},
        )
    return results


def pareto(path: Path, quality: dict, latency: dict) -> None:
    points = sorted(
        (latency[name]["stages_ms"]["total_ms"]["p50"], metrics["known_recall10"], name)
        for name, metrics in quality.items()
        if metrics["known_recall10"] is not None
    )
    if not points:
        return
    low = math.log10(max(points[0][0], 1e-6)) - 0.08
    high = math.log10(max(points[-1][0], 1e-6)) + 0.08
    floor = max(0, min(p[1] for p in points) - 0.035)
    top = min(1, max(p[1] for p in points) + 0.035)
    count = next(iter(quality.values()))["queries"]
    height = max(465, 100 + 36 * len(points))
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="930" height="{height}" viewBox="0 0 930 {height}">',
        "<title>Known Exact recall at ten by median search latency</title>",
        '<rect width="100%" height="100%" fill="#f3f6f7"/>',
        '<g font-family="sans-serif" font-size="15" fill="#16293a">',
        '<text x="35" y="34" font-size="21" font-weight="bold">Known Exact recall @10</text>',
        f'<text x="35" y="60">Catalog retrieval · {count} queries · frontier in green</text>',
        '<text x="252" y="440">Warm p50 in ms · log scale</text>',
    ]
    for j in range(6):
        x, y = 80 + j * 100, 380 - j * 58
        ms = 10 ** (low + (high - low) * j / 5)
        lines.append(
            f'<path d="M80 {y} H580 M{x} 90 V380" stroke="#d7dee2"/>'
            f'<text x="24" y="{y + 5}">{floor + (top - floor) * j / 5:.3f}</text>'
            f'<text text-anchor="middle" x="{x}" y="407">{ms:.2f}</text>'
        )
    frontier = []
    for i, (ms, score, name) in enumerate(points):
        x = 80 + 500 * (math.log10(max(ms, 1e-6)) - low) / (high - low)
        y = 380 - 290 * (score - floor) / (top - floor)
        efficient = not any(a <= ms and b >= score and (a < ms or b > score) for a, b, _ in points)
        if efficient:
            frontier.append(f"{x:.2f},{y:.2f}")
        color = "#007157" if efficient else "#964333"
        lines.append(
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="6" fill="{color}"><title>{name}</title></circle>'
            f'<text x="620" y="{108 + 36 * i}" fill="{color}">{name} · {ms:.3f} ms · {score:.4f}</text>'
        )
    line = " ".join(frontier)
    lines.append(f'<polyline points="{line}" fill="none" stroke="#007157" stroke-width="1.5"/>')
    lines.append("</g></svg>")
    with atomic(path) as tmp:
        tmp.write_text("\n".join(lines))


def benchmark(root: Path, part: str = "test", samples: int = 40, cross_count: int = 0) -> dict:
    start = time.perf_counter()
    hardware = doctor()
    decision = read(root / "decision.json")
    load = time.perf_counter()
    engine = Engine(root, cross=cross_count > 0)
    cold = elapsed(load)
    queries = sorted(groups(root, part), key=lambda q: digest([SEED, "evaluation", q.qid]))
    mix = queries[: min(len(queries), cross_count or samples)]
    if not mix:
        raise ValueError("Empty evaluation split")
    run = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    folder = root / "runs" / run
    cross_ids = {q.qid for q in queries[:cross_count]}
    save(
        folder / "frozen.json",
        dict(
            decision=decision,
            part=part,
            query_ids=[q.qid for q in queries],
            cross_ids=sorted(cross_ids),
            mix=[q.qid for q in mix],
        ),
    )
    first = engine.search(mix[0].query, method="ranker")["timings"]
    latency = profile(engine, mix, samples)
    a, b, sub_a, sub_b, pairs = compare(engine, queries, decision["primary"], cross_ids)
    valid = sorted([p for p in pairs if p["delta"] is not None], key=lambda p: p["delta"])
    wins = [p for p in reversed(valid) if p["delta"] > 0]
    losses = [p for p in valid if p["delta"] < 0]
    save(folder / "per_query.json", pairs)
    save(folder / "paired.json", evidence(pairs))
    save(folder / "examples.json", dict(wins=wins[:5], losses=losses[:5]))
    pareto(folder / "pareto.svg", sub_b or b, latency)
    metrics = dict(
        run=run,
        profile=engine.meta["profile"],
        source=engine.meta["source"],
        part=part,
        seed=SEED,
        catalog=engine.meta["catalog"],
        split_hash=engine.meta["split_hash"],
        config=CFG,
        decision=decision,
        software={
            k: importlib.metadata.version(k)
            for k in (
                "numpy",
                "duckdb",
                "pyarrow",
                "lightgbm",
                "scikit-learn",
                *(["catboost", "xgboost-cpu"] if engine.extras else []),
                *(["onnxruntime", "tokenizers"] if engine.encoder or engine.cross else []),
            )
        },
        hardware=hardware,
        code=evaluation_code(),
        fingerprint=engine.key,
        paired_hash=digest(evidence(pairs)),
        cross_count=len(cross_ids),
        data_key=engine.meta["key"],
        evaluation="repeat" if part == "test" else "development",
        judged=a,
        retrieval=b,
        cascade_judged=sub_a,
        cascade_retrieval=sub_b,
        paired=bootstrap([p["delta"] for p in valid]),
        wins=len(wins),
        losses=len(losses),
        slices={
            key: bootstrap([p["delta"] for p in valid if p[key]])
            for key in ["short", "numeric", "brand", "long"]
        },
        cold_load_ms=cold,
        first_ranker_ms=first,
        latency=latency,
        cache="loaded index, no query cache, OS page cache uncontrolled",
        disk_bytes=sum(p.stat().st_size for p in root.rglob("*") if p.is_file()),
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        elapsed_s=time.perf_counter() - start,
    )
    save(folder / "metrics.json", metrics)
    save(
        root / "latest.json",
        dict(run=run, key=engine.key, cross_count=len(cross_ids), part=part, queries=len(queries)),
    )
    return metrics
