"""Streamlit shares the same engine as the API. No fitting or downloads on rerender."""

import os
from pathlib import Path

import streamlit as st

from searchrank.__main__ import root_for
from searchrank.common import read
from searchrank.engine import Engine
from searchrank.text import tokens
from searchrank.train import groups

st.set_page_config(page_title="SearchRank · Product search", page_icon="🔎", layout="wide")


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
    try:
        version = tuple(
            (root / f).stat().st_mtime_ns if (root / f).exists() else 0
            for f in ("manifest.json", "index.json", "active.json", "decision.json")
        )
        engine = load_engine(root, version, os.getenv("SEARCHRANK_CROSS") == "1")
        latest = read(root / "latest.json") if (root / "latest.json").is_file() else {}
        run = latest["run"] if latest.get("key") == engine.key else None
        sample = examples(root, engine.meta["key"])
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"Cannot load {profile}. Build the selected profile first. {exc}")
        return
    st.caption(
        f"{engine.meta['source'].upper()} / {profile.upper()}   ·   {len(engine.items):,} products   ·   CPU   ·   Run {run or 'pending'}"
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
    response = engine.search(text, k, method)
    rows = table(response)
    search, compare, inspect, benchmark = st.tabs(["Search", "Compare", "Inspect", "Benchmark"])
    with search:
        st.caption(
            f"Free search · {len(rows)} results in {response['timings']['total_ms']:.2f} ms · No relevance labels"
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
            for col, data in [(left, response), (right, engine.search(text, k, second))]:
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
            st.json(report["paired"])
            if (folder / "pareto.svg").exists():
                st.image((folder / "pareto.svg").read_text())
        else:
            st.info("Run the benchmark for this index to display metrics.")


main()
