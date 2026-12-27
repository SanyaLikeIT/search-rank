"""Opt-in local service adapters. Nothing connects on import."""

import json
import os
import time
from pathlib import Path
from uuid import UUID

import httpx

from .common import ROOT, digest, read, save
from .events import Event, assign
from .text import document, normalize


def endpoint(name: str, port: int) -> str:
    return os.getenv("SEARCHRANK_" + name, f"http://127.0.0.1:{port}").rstrip("/")


def cache_key(query: str, k: int, method: str, options, variant: str, key: str) -> str:
    # Transformer tokenizers can distinguish punctuation lost in lexical normalization.
    text = normalize(query) if method in {"bm25", "tfidf", "phrase"} else query
    return "searchrank:" + digest([text, k, method, options.model_dump(), variant, key])


class Cache:
    def __init__(self, url: str | None):
        self.client = None
        if url:
            import redis

            self.client = redis.Redis.from_url(
                url, socket_connect_timeout=0.15, socket_timeout=0.15, retry_on_timeout=False
            )

    def access(self, key: str, value: dict | None = None):
        if self.client is None:
            return None
        from redis.exceptions import RedisError

        try:
            if value is not None:
                self.client.setex(key, 60, json.dumps(value))
            else:
                hit = self.client.get(key)
                return json.loads(hit) if hit else None
        except (RedisError, ValueError, OSError):
            return None


class Elastic:
    alias = "searchrank-current"

    def __init__(self, client=None):
        self.client = client or httpx.Client(
            base_url=endpoint("ELASTIC", 9200), timeout=30, trust_env=False
        )

    def call(self, verb: str, url: str, **kwargs):
        return self.client.request(verb, url, **kwargs).raise_for_status().json()

    def ingest(self, engine) -> str:
        mapping = {
            "settings": {
                "number_of_shards": 1,
                "number_of_replicas": 0,
                "similarity": {"lab_bm": {"type": "BM25", "k1": 1.2, "b": 0.75}},
                "analysis": {
                    "analyzer": {
                        "lab": {"type": "custom", "tokenizer": "standard", "filter": ["lowercase"]}
                    }
                },
            },
            "mappings": {
                "_meta": {"catalog": engine.meta["catalog"]},
                "properties": {
                    "body": {"type": "text", "analyzer": "lab", "similarity": "lab_bm"},
                    "pid": {"type": "keyword"},
                    "brand": {"type": "keyword"},
                    "color": {"type": "keyword"},
                },
            },
        }
        name = "searchrank-" + digest(mapping)[:20]
        exists = self.client.head("/" + name)
        if exists.status_code == 404:
            self.call("PUT", "/" + name, json=mapping)
        else:
            exists.raise_for_status()
        for start in range(0, len(engine.items), 300):
            lines = []
            for item in engine.items[start : start + 300]:
                lines.extend(
                    [
                        json.dumps({"index": {"_id": item["pid"]}}),
                        json.dumps(
                            dict(
                                body=document(item),
                                pid=item["pid"],
                                brand=normalize(item["brand"]),
                                color=normalize(item["color"]),
                            )
                        ),
                    ]
                )
            result = self.call(
                "POST",
                f"/{name}/_bulk",
                content="\n".join(lines) + "\n",
                headers={"Content-Type": "application/x-ndjson"},
            )
            if result["errors"]:
                raise ValueError("Bulk indexing failed")
        self.call("POST", f"/{name}/_refresh")
        if self.call("GET", f"/{name}/_count")["count"] != len(engine.items):
            raise ValueError("Elasticsearch count mismatch")
        actions = [
            {"remove": {"index": "searchrank-*", "alias": self.alias, "must_exist": False}},
            {"add": {"index": name, "alias": self.alias}},
        ]
        self.call("POST", "/_aliases", json={"actions": actions})
        return name

    def search(self, engine, text: str, k: int, options) -> dict:
        start = time.perf_counter()
        mapping = self.call("GET", f"/{self.alias}/_mapping")
        (name,) = mapping
        if mapping[name]["mappings"]["_meta"]["catalog"] != engine.meta["catalog"]:
            raise ValueError("Stale Elasticsearch alias")
        filters = [
            {"term": {key: normalize(v)}}
            for key, v in [("brand", options.brand), ("color", options.color)]
            if v
        ]
        kind = "match_phrase" if options.positional else "match"
        result = self.call(
            "POST",
            f"/{name}/_search",
            json={
                "size": k,
                "_source": ["pid"],
                "query": {"bool": {"must": [{kind: {"body": text}}], "filter": filters}},
                "sort": [{"_score": "desc"}, {"pid": "asc"}],
            },
        )
        rows = []
        for i, r in enumerate(result["hits"]["hits"], 1):
            pid = r["_source"]["pid"]
            rows.append(
                dict(
                    rank=i,
                    stage="elastic",
                    before_rank=None,
                    score=r["_score"],
                    channels={"elastic": r["_score"]},
                    product_id=pid,
                    title=engine.product(pid)["title"],
                )
            )
        return dict(
            method="elastic",
            results=rows,
            suggestions={},
            timings={"total_ms": 1000 * (time.perf_counter() - start)},
            index=name,
        )


def postgres():
    import psycopg

    return psycopg.connect(
        os.getenv("SEARCHRANK_PG", "postgresql://lab@127.0.0.1:5432/lab"), connect_timeout=3
    )


def register(engine, experiment: str, user: UUID) -> str:
    with postgres() as db:
        db.execute(
            "INSERT INTO catalogs VALUES (%s,%s) ON CONFLICT DO NOTHING",
            (engine.meta["catalog"], len(engine.items)),
        )
        db.execute(
            "INSERT INTO experiments VALUES (%s,%s,%s) ON CONFLICT DO NOTHING",
            (experiment, engine.meta["catalog"], json.dumps(engine.params)),
        )
        db.execute(
            "INSERT INTO assignments VALUES (%s,%s,%s) ON CONFLICT DO NOTHING",
            (experiment, user, assign(user, experiment)),
        )
        return db.execute(
            "SELECT variant FROM assignments WHERE experiment=%s AND user_id=%s", (experiment, user)
        ).fetchone()[0]


def clickhouse(sql: str, body: str = "") -> str:
    return (
        httpx.post(
            endpoint("CLICKHOUSE", 8123),
            params={"query": sql, "date_time_input_format": "best_effort"},
            content=body,
            timeout=10,
            trust_env=False,
        )
        .raise_for_status()
        .text
    )


def deliver(batch: list[Event]) -> None:
    payload = "".join(e.model_dump_json() + "\n" for e in batch)
    for i in range(3):
        try:
            clickhouse("INSERT INTO events FORMAT JSONEachRow", payload)
            return
        except httpx.TransportError:
            if i == 2:
                raise
            time.sleep(0.1 * 2**i)


def track(root: Path) -> str:
    report = root / "runs" / read(root / "latest.json")["run"] / "metrics.json"
    m = read(report)
    with httpx.Client(base_url=endpoint("MLFLOW", 5000), timeout=15, trust_env=False) as client:

        def post(path, body):
            return client.post("/api/2.0/mlflow/" + path, json=body).raise_for_status().json()

        info = post(
            "runs/create",
            dict(experiment_id="0", start_time=int(time.time() * 1000), run_name=m["run"]),
        )["run"]["info"]
        run = info["run_id"]
        now = int(time.time() * 1000)
        params = {
            **m["decision"]["params"],
            "code": m["code"],
            "catalog": m["catalog"],
            "model": m["decision"]["model_sha"],
            "split": m["part"],
            "seed": m["seed"],
        }
        post(
            "runs/log-batch",
            dict(
                run_id=run,
                params=[dict(key=k, value=str(v)) for k, v in params.items()],
                metrics=[
                    dict(key=k + "_ndcg10", value=r["ndcg10"], timestamp=now, step=0)
                    for k, r in m["judged"].items()
                    if r["ndcg10"] is not None
                ],
            ),
        )
        for file in [
            report,
            root / "ranker.txt",
            root / "decision.json",
            *[root / item["file"] for item in m["decision"].get("extras", {}).values()],
        ]:
            client.put(
                f"/api/2.0/mlflow-artifacts/artifacts/0/{run}/artifacts/{file.name}",
                content=file.read_bytes(),
            ).raise_for_status()
        post("runs/update", dict(run_id=run, status="FINISHED", end_time=int(time.time() * 1000)))
        return run


def service_command(cmd: str, root: Path, samples: int) -> None:
    if cmd == "track":
        print(track(root))
    elif cmd == "migrate":
        with postgres() as db:
            db.execute((ROOT / "configs/postgres.sql").read_text())
        for sql in (ROOT / "configs/clickhouse.sql").read_text().split(";"):
            if sql.strip():
                clickhouse(sql)
    else:
        from .engine import Engine
        from .metrics import aggregate, retrieval
        from .options import Options
        from .train import groups

        e = Engine(root)
        es = Elastic()
        if cmd == "elastic-index":
            print(es.ingest(e))
        else:
            rows = {"elastic": [], "bm25": []}
            for g in groups(root, "dev")[:samples]:
                for kind, data in [
                    ("elastic", es.search(e, g.query, 100, Options())),
                    ("bm25", e.search(g.query, 100)),
                ]:
                    order = [e.product(r["product_id"])["id"] for r in data["results"]]
                    rows[kind].append(retrieval(order, g.labels, order))
            save(root / "elastic-dev.json", {k: aggregate(v) for k, v in rows.items()})
