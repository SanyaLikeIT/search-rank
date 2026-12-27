import os
from pathlib import Path
from uuid import uuid4

import httpx
import pytest

from searchrank.common import ROOT
from searchrank.engine import Engine
from searchrank.events import assign, simulate, summarize
from searchrank.options import Options
from searchrank.services import (
    Cache,
    Elastic,
    cache_key,
    clickhouse,
    deliver,
    postgres,
    register,
    service_command,
    track,
)


def test_assignment_and_deduplication():
    data = list(simulate(100, 0))
    assert summarize(data) == summarize(data * 2)
    assert data == list(simulate(100, 0))
    assert data[0].variant == assign(data[0].user_id, "simulated")
    with pytest.raises(ValueError):
        summarize(data + [data[0].model_copy(update=dict(event_id=uuid4(), simulated=False))])
    assert sum(summarize(data)["funnel"].values()) > 0


def test_cache_namespace():
    def key(q="ABC", variant="A", version="v1", options=None):
        return cache_key(q, 10, "bm25", options or Options(), variant, version)

    assert key() == key("abc") and key().startswith("searchrank:")
    assert len({key(), key(variant="B"), key(version="v2"), key(options=Options(color="red"))}) == 4


def test_elastic_fail_closed():
    class Fake:
        def __init__(self):
            self.meta = {"catalog": "v0"}
            self.items = []

    calls = []

    def handler(request):
        calls.append(request.url.path)
        return httpx.Response(200, json={"count": 1})

    es = Elastic(httpx.Client(base_url="http://test", transport=httpx.MockTransport(handler)))
    with pytest.raises(ValueError):
        es.ingest(Fake())
    assert "/_aliases" not in calls
    assert (ROOT / "configs/clickhouse.sql").exists()


def live(service):
    return pytest.mark.skipif(
        service not in os.getenv("LAB_INTEGRATIONS", "").split(","),
        reason=f"Enable {service} explicitly",
    )


@live("redis")
def test_redis():
    store = Cache(os.environ["SEARCHRANK_REDIS"])
    key = "searchrank:" + uuid4().hex
    assert store.access(key) is None
    store.access(key, {"ok": 1})
    assert store.access(key) == {"ok": 1}
    assert 0 < store.client.ttl(key) <= 60
    assert Cache("redis://127.0.0.1:1").access(key) is None


@live("postgres")
def test_pg():
    engine = Engine(Path("artifacts/fixture"))
    with postgres() as db:
        db.execute((ROOT / "configs/postgres.sql").read_text())
    user = uuid4()
    assert register(engine, engine.key, user) == register(engine, engine.key, user)
    with postgres() as db:
        assert (
            db.execute("select count(*) from assignments where user_id=%s", (user,)).fetchone()[0]
            == 1
        )


@live("clickhouse")
def test_events():
    for statement in (ROOT / "configs/clickhouse.sql").read_text().split(";"):
        if statement.strip():
            clickhouse(statement)
    events = list(simulate(60, 0))
    deliver(events)
    deliver(events)
    assert (
        int(clickhouse(f"select count() from unique_events where event_id='{events[0].event_id}'"))
        == 1
    )
    for name in ("searches", "position_metrics", "session_metrics"):
        assert int(clickhouse(f"select count() from {name} where simulated")) > 0


@live("elastic")
def test_elastic():
    root = Path("artifacts") / os.getenv("SEARCHRANK_PROFILE", "fixture")
    service_command("elastic-index", root, 1)
    service_command("elastic-index", root, 1)
    engine = Engine(root)
    assert Elastic().search(engine, "camera", 10, Options())["results"]
    engine.meta["catalog"] = "changed"
    with pytest.raises(ValueError):
        Elastic().search(engine, "camera", 10, Options())


@live("mlflow")
def test_mlflow():
    assert track(Path("artifacts/fixture"))


@pytest.mark.parametrize("service", ["grafana", "prometheus"])
def test_monitoring(service):
    if service not in os.getenv("LAB_INTEGRATIONS", "").split(","):
        pytest.skip(f"Enable {service} explicitly")
    url = (
        "http://127.0.0.1:3000/api/health"
        if service == "grafana"
        else "http://127.0.0.1:9090/-/ready"
    )
    assert httpx.get(url, timeout=10).is_success
