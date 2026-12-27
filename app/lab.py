"""Streamlit shares the same engine as the API. No fitting or downloads on rerender."""

import os
from pathlib import Path
from uuid import uuid4

import httpx
import streamlit as st

from searchrank.__main__ import root_for
from searchrank.common import read
from searchrank.engine import Engine
from searchrank.options import Options
from searchrank.text import tokens
from searchrank.train import groups

st.set_page_config(page_title="SearchRank · Product search", page_icon="🔎", layout="wide")


class Remote:
    def __init__(self, url: str):
        self.client = httpx.Client(base_url=url, timeout=60, trust_env=False)
        self.meta = self.client.get("/health").raise_for_status().json()
        self.methods = self.meta["methods"]
        self.key = self.meta["key"]
        self.model = "ranker" in self.methods

    def search(self, query, k, method, options):
        payload = dict(query=query, k=k, method=method, options=options.model_dump())
        if self.meta["events"]:
            for name in ("user_id", "session_id"):
                payload[name] = st.session_state.setdefault(name, str(uuid4()))
            previous = st.session_state.get("last_search")
            if previous and previous[:2] == (self.key, payload):
                return previous[2]
        response = self.client.post("/search", json=payload).raise_for_status().json()
        if self.meta["events"]:
            st.session_state["last_search"] = (self.key, payload, response)
        return response

    def record(self, context, row, action):
        event = dict(**context, product_id=row["ID"], position=row["Rank"], action=action)
        self.client.post("/events", json=event).raise_for_status()

    def explain(self, query, pid):
        return (
            self.client.post("/explain", json=dict(query=query, product_id=pid))
            .raise_for_status()
            .json()
        )

    def product(self, pid):
        return self.client.get("/products/" + pid).raise_for_status().json()


def history(root: Path) -> None:
    candidates = [
        Path("reports/local-test.json"),
        Path("reports/repeat/metrics.json"),
        *sorted((root / "runs").glob("*/metrics.json")),
    ]
    for path in candidates:
        if not path.exists():
            continue
        m = read(path)
        with st.expander(
            f"Historical · {m['profile']} · {m['part']} · {m['run']} · {path.parent.name}"
        ):
            st.caption(
                f"Code {m['code'][:12]} · catalog {m['catalog'][:12]} · {m['paired']['n']} paired queries"
            )
            st.bar_chart({k: [v["ndcg10"]] for k, v in m["judged"].items()})
            st.dataframe(
                [{"Method": name, **row} for name, row in m["retrieval"].items()], hide_index=True
            )
            st.json(m["software"])
            if (path.parent / "pareto.svg").exists():
                st.image((path.parent / "pareto.svg").read_text())
    simulation = Path("reports/simulated.json")
    if simulation.exists():
        with st.expander("Simulated · A/A and A/B (no real users)"):
            st.json(read(simulation))


@st.cache_resource(max_entries=1)
def load_engine(path: Path, stamp: tuple, cross: bool) -> Engine:
    return Engine(path, cross=cross)


@st.cache_data(show_spinner=False)
def examples(path: Path, key: str) -> list:
    return groups(path, "test")


def choose(text: str) -> None:
    st.session_state["query"] = text


def table(response: dict) -> list[dict]:
    return [
        {
            "Rank": r["rank"],
            "Product": r["title"] or "(untitled)",
            "ID": r["product_id"],
            "Before": r["before_rank"],
            "Stage": r["stage"],
            "Score": round(r["score"], 4),
            **{k.upper(): round(v, 4) for k, v in r["channels"].items()},
        }
        for r in response["results"]
    ]


def main() -> None:
    profile = os.getenv("SEARCHRANK_PROFILE", "fixture")
    root = root_for(profile, os.getenv("SEARCHRANK_SOURCE", "amazon"))
    st.title("SearchRank")
    if st.sidebar.checkbox("Browse historical reports without models"):
        history(root)
        return
    url = os.getenv("SEARCHRANK_API")
    try:
        version = tuple(
            (root / f).stat().st_mtime_ns if (root / f).exists() else 0
            for f in (
                "manifest.json",
                "index.json",
                "active.json",
                "decision.json",
                "ranker.txt",
                "xgboost.ubj",
                "catboost.cbm",
                "imported/dense.json",
                "imported/cross.json",
            )
        )
        engine = (
            Remote(url) if url else load_engine(root, version, os.getenv("SEARCHRANK_CROSS") == "1")
        )
        if url and engine.meta["profile"] != profile:
            raise ValueError("Wrong service profile")
        count = engine.meta["products"] if url else len(engine.items)
        latest = read(root / "latest.json") if (root / "latest.json").is_file() else {}
        run = latest["run"] if latest.get("key") == engine.key else None
        sample = examples(root, engine.key) if (root / "qrels.parquet").exists() else []
    except (OSError, ValueError, KeyError, httpx.HTTPError, ImportError) as exc:
        st.error(f"Cannot load {profile}. Build the selected profile first. {exc}")
        history(root)
        return
    st.caption(
        f"{engine.meta['source'].upper()} / {profile.upper()}   ·   {count:,} products   ·   {'API' if url else 'CPU'}   ·   Run {run or 'pending'}"
    )
    if profile == "fixture":
        st.info(
            "Synthetic catalog for offline testing. Benchmark values apply only to this fixture."
        )
    st.caption("Try a catalog example")
    cols = st.columns(4)
    for col, group in zip(cols, sample[:4], strict=False):
        col.button(
            group.query,
            key="example_" + group.qid,
            on_click=choose,
            args=(group.query,),
            width="stretch",
        )
    query_col, method_col, k_col = st.columns([5, 2, 1])
    text = query_col.text_input(
        "Product query", value=sample[0].query if sample else "", max_chars=256, key="query"
    )
    method = method_col.selectbox("Ranking method", engine.methods)
    k = k_col.number_input("Results", min_value=1, max_value=100, value=10)
    if not tokens(text):
        st.warning("Enter a product name, model number or feature.")
        return
    with st.sidebar:
        st.subheader("Retrieval")
        backend = st.radio("Vector search", ["exact", "flat", "hnsw"], horizontal=True)
        dim = st.radio("Dimensions", [384, 128, 64], horizontal=True)
        options = Options(
            backend=backend,
            dim=dim,
            brand=st.text_input("Brand"),
            color=st.text_input("Color"),
            fold_accents=st.checkbox("Fold accents"),
            stemming=st.checkbox("English stemming"),
            lemmatize=st.checkbox("Noun lemmatization"),
            positional=st.checkbox("Exact title phrase"),
            expand=st.checkbox("Feedback expansion"),
            suggestions=st.checkbox("Show spelling suggestions", value=True),
        )
        st.caption("Filters use exact search. Optional indexes must be built in advance.")
    if url and engine.meta["events"]:
        st.info(
            "Local recording enabled. Each new search logs impressions. Actions are demo events."
        )
    response = engine.search(text, k, method, options)
    rows = table(response)
    search, compare, inspect, benchmark = st.tabs(["Search", "Compare", "Inspect", "Benchmark"])
    with search:
        st.caption(
            f"Free search · {len(rows)} results in {response.get('service_ms', response['timings']['total_ms']):.2f} ms · No relevance labels"
        )
        if rows:
            st.dataframe(
                rows,
                hide_index=True,
                width="stretch",
                column_config={"Product": st.column_config.TextColumn(width="large")},
            )
            st.caption(
                "Before shows the BM25 rank, or the ranker position before the cascade. A blank means absent from BM25 top 100."
            )
            if response.get("event_context"):
                row = st.selectbox("Record a demo action for", rows, format_func=lambda r: r["ID"])
                for column, action in zip(
                    st.columns(3), ["click", "add_to_cart", "purchase"], strict=True
                ):
                    if column.button(action.replace("_", " ").title()):
                        engine.record(response["event_context"], row, action)
                        st.success("Demo event recorded.")
        else:
            st.info("No matches. Try an example or a different method.")
        if response["suggestions"]:
            st.write("Spelling suggestions", response["suggestions"])
        with st.expander("Stage timings in milliseconds"):
            st.json(response["timings"])
    with compare:
        second = st.selectbox(
            "Compare with",
            engine.methods,
            index=engine.methods.index("ranker") if engine.model else 1,
        )
        if st.button("Compare rankings"):
            left, right = st.columns(2)
            for col, data in [(left, response), (right, engine.search(text, k, second, options))]:
                col.subheader(data["method"])
                col.caption(f"{data['timings']['total_ms']:.2f} ms")
                col.dataframe(table(data), hide_index=True)
    with inspect:
        if rows:
            pid = st.selectbox("Product ID", [row["ID"] for row in rows])
            if st.button("Explain score"):
                detail = engine.explain(text, pid)
                st.write(detail["product"]["title"])
                st.caption("Per-term contributions to BM25")
                st.dataframe(detail["terms"], hide_index=True)
                st.json(detail)
        else:
            st.info("Search for a matching product to inspect it.")
    with benchmark:
        st.subheader("Evaluation only")
        selected = next((g for g in sample if g.query == text), None)
        if selected and rows:
            st.dataframe(
                [
                    {
                        "Rank": row["Rank"],
                        "Product": row["Product"],
                        "Judgment": selected.labels.get(engine.product(row["ID"])["id"], "Unknown"),
                    }
                    for row in rows
                ],
                hide_index=True,
            )
        else:
            st.caption("Select a test example to see judged items. Unknown items have no label.")
        if run:
            folder = root / "runs" / run
            report = read(folder / "metrics.json")
            st.caption(
                f"{report['part'].upper()} · {report['paired']['n']} paired queries with positive IDCG"
            )
            for name, key in [
                ("Judged reranking", "judged"),
                ("Catalog retrieval", "retrieval"),
                ("Cascade · judged subset", "cascade_judged"),
                ("Cascade · retrieval subset", "cascade_retrieval"),
            ]:
                if report[key]:
                    st.markdown(f"**{name}**")
                    st.dataframe(
                        [{"Method": m, **v} for m, v in report[key].items()], hide_index=True
                    )
            st.caption(
                f"Cascade available now: {'cascade' in engine.methods} · Matched subset: {report.get('cross_count', 0)}"
            )
            st.json(report["paired"])
            examples_path = folder / "examples.json"
            if examples_path.exists():
                for label, rows in read(examples_path).items():
                    if rows:
                        with st.expander(f"{label.title()} · {rows[0]['query']}"):
                            st.write("nDCG change", rows[0]["delta"])
                            st.dataframe(rows[0]["before"])
                            st.dataframe(rows[0]["after"])
            if (folder / "pareto.svg").exists():
                st.image((folder / "pareto.svg").read_text())
        else:
            st.info("Run the benchmark for this index to display metrics.")


try:
    main()
except (LookupError, ValueError, ImportError, OSError, httpx.HTTPError) as exc:
    st.error(f"Cannot use this selection. Check the service, extras and saved indexes. {exc}")
