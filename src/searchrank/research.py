"""Independent, hash-selected development diagnostics."""

from pathlib import Path

from .accelerate import compare_e5
from .common import SEED, digest, save
from .engine import Engine
from .metrics import aggregate, retrieval
from .options import Options
from .train import groups


def run(root: Path, limit: int) -> None:
    engine = Engine(root)
    sample = sorted(groups(root, "dev"), key=lambda g: digest([SEED, "dev-slice", g.qid]))[:limit]
    save(root / "research-frozen.json", {"qids": [g.qid for g in sample], "key": engine.key})
    summary = {
        "catalog": engine.meta["catalog"],
        "part": "dev",
        "queries": len(sample),
        "retrieval": {},
    }
    baseline = {}
    losses = []
    for variant in ["default", "expand", "positional", "fold_accents", "stemming", "lemmatize"]:
        options = Options(**({variant: True} if variant != "default" else {}))
        rows = []
        for group in sample:
            ranking = engine.pool(group.query, method="bm25", options=options).lists["bm25"]
            row = retrieval(ranking, group.labels, ranking)
            rows.append(row)
            if variant == "default":
                baseline[group.qid] = row["known_recall10"]
            elif (
                variant == "expand"
                and row["known_recall10"] is not None
                and row["known_recall10"] < baseline[group.qid]
            ):
                losses.append(
                    dict(qid=group.qid, before=baseline[group.qid], after=row["known_recall10"])
                )
        summary["retrieval"][variant] = aggregate(rows)
        save(root / "research.json", summary)
        print(variant, summary["retrieval"][variant]["known_recall10"], flush=True)
    summary["expansion_losses"] = losses
    summary["dense"] = compare_e5(engine, sample, root / "e5")
    save(root / "research.json", summary)
