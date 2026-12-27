"""Local API with explicit opt-in side effects and anonymous event IDs."""

import os
import time
from uuid import UUID, uuid4

import httpx
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field

from .common import digest
from .engine import METHODS, Engine
from .events import Event, assign
from .options import Options
from .services import Cache, Elastic, cache_key, deliver, register
from .text import normalize, tokens


class Query(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    query: str = Field(min_length=1, max_length=256)


class Search(Query):
    k: int = Field(default=10, ge=1, le=100, strict=True)
    method: str = "bm25"
    options: Options = Options()
    cache: bool = True
    user_id: UUID | None = None
    session_id: UUID | None = None


class Explanation(Query):
    product_id: str = Field(min_length=1, max_length=128)


def create_app(engine: Engine) -> FastAPI:
    app = FastAPI(title="SearchRank", version="0.2.0")
    cache = Cache(os.getenv("SEARCHRANK_REDIS"))
    elastic = Elastic() if os.getenv("SEARCHRANK_ELASTIC") else None
    recording = os.getenv("SEARCHRANK_EVENTS") == "1"
    monitoring = os.getenv("SEARCHRANK_METRICS") == "1"
    if monitoring:
        from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest

        registry = CollectorRegistry()
        requests = Counter("lab_requests", "Search calls", ["status", "cache"], registry=registry)
        latency = Histogram("lab_seconds", "End-to-end search seconds", registry=registry)

        @app.get("/metrics")
        def metrics():
            return Response(
                content=generate_latest(registry), media_type="text/plain; version=0.0.4"
            )

    @app.get("/health")
    def health() -> dict:
        return dict(
            profile=engine.meta["profile"],
            products=len(engine.items),
            methods=engine.methods + (["elastic"] if elastic else []),
            source=engine.meta["source"],
            key=engine.key,
            ready=True,
            cross=bool(engine.cross),
            events=recording,
        )

    @app.post("/events")
    def event(value: Event) -> dict:
        if not recording:
            raise HTTPException(503, "Enable local event storage")
        if (
            value.simulated
            or value.version != engine.key
            or value.variant != assign(value.user_id, engine.key)
        ):
            raise HTTPException(422, "Incorrect population, model or variant")
        try:
            deliver([value])
        except httpx.HTTPError as exc:
            raise HTTPException(503, "Event storage unavailable") from exc
        return {"event_id": value.event_id}

    @app.post("/search")
    def search(request: Search) -> dict:
        start = time.perf_counter()
        status = "error"
        state = "off"
        try:
            if request.method not in METHODS or not tokens(request.query):
                raise HTTPException(422, "Unknown method or empty query")
            user = request.user_id or uuid4()
            variant = assign(user, engine.key)
            if recording and os.getenv("SEARCHRANK_PG"):
                variant = register(engine, engine.key, user)
            opts = request.options
            use_ann = request.method not in {"bm25", "tfidf", "phrase", "elastic"} and not (
                opts.positional or opts.brand or opts.color
            )
            ann = engine.neighbors_for(opts) if use_ann else None
            version = digest([engine.key, ann.key if ann else None])
            key = cache_key(
                request.query, request.k, request.method, request.options, variant, version
            )
            enabled = cache.client is not None and request.cache and request.method != "elastic"
            data = cache.access(key) if enabled else None
            if data is None:
                if request.method == "elastic":
                    if not elastic:
                        raise LookupError("Elasticsearch disabled")
                    data = elastic.search(engine, request.query, request.k, request.options)
                else:
                    data = engine.search(request.query, request.k, request.method, request.options)
                if enabled:
                    cache.access(key, data)
                    state = "miss"
            else:
                state = "hit"
            data = {**data, "cache": state}
            if recording:
                common = dict(
                    request_id=uuid4(),
                    session_id=request.session_id or uuid4(),
                    user_id=user,
                    variant=variant,
                    version=engine.key,
                )
                batch = [
                    Event(
                        **common,
                        action="search",
                        results=len(data["results"]),
                        query_hash=digest(normalize(request.query)),
                    )
                ]
                for row in data["results"]:
                    batch.append(
                        Event(
                            **common,
                            action="impression",
                            product_id=row["product_id"],
                            position=row["rank"],
                        )
                    )
                deliver(batch)
                data["event_context"] = common
            status = "ok" if data["results"] else "empty"
            data["service_ms"] = (time.perf_counter() - start) * 1000
            return data
        except (LookupError, httpx.HTTPError, ImportError) as exc:
            raise HTTPException(503, "Method or service unavailable") from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        finally:
            if monitoring:
                requests.labels(status, state).inc()
                latency.observe(time.perf_counter() - start)

    @app.get("/products/{id}")
    def product(id: str) -> dict:
        try:
            return engine.product(id)
        except KeyError as exc:
            raise HTTPException(404, "Unknown product") from exc

    @app.post("/explain")
    def explain(request: Explanation) -> dict:
        try:
            return engine.explain(request.query, request.product_id)
        except KeyError as exc:
            raise HTTPException(404, "Unknown product") from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    return app
