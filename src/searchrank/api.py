from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from .engine import METHODS, Engine


class Query(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    query: str = Field(min_length=1, max_length=256)


class Search(Query):
    k: int = Field(default=10, ge=1, le=100, strict=True)
    method: str = "bm25"


class Explanation(Query):
    product_id: str = Field(min_length=1, max_length=128)


def create_app(engine: Engine) -> FastAPI:
    app = FastAPI(title="SearchRank", version="0.1.0")

    @app.get("/health")
    def health() -> dict:
        return dict(
            profile=engine.meta["profile"],
            products=len(engine.items),
            methods=engine.methods,
            ready=True,
        )

    @app.post("/search")
    def search(request: Search) -> dict:
        if request.method not in METHODS:
            raise HTTPException(422, "Unknown method")
        try:
            return engine.search(request.query, request.k, request.method)
        except LookupError as exc:
            raise HTTPException(503, "Method unavailable for active index") from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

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
