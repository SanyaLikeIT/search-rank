import argparse
import json
import shutil
import sys
import time
from pathlib import Path

from .common import doctor, read


def root_for(profile: str, source: str) -> Path:
    return Path("artifacts") / (
        profile if source == "amazon" or profile == "fixture" else "tasksource-" + profile
    )


def clean_generated(root: Path) -> None:
    if root.parent != Path("artifacts") or root.is_symlink() or root.parent.is_symlink():
        raise ValueError("Unsafe artifact path")
    if not root.exists():
        return
    if not (root / "manifest.json").is_file() or read(root / "manifest.json")[
        "profile"
    ] != root.name.removeprefix("tasksource-"):
        raise ValueError("Not a generated SearchRank profile")
    shutil.rmtree(root)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="SearchRank CPU experiments")
    parser.add_argument(
        "command",
        choices=[
            "doctor",
            "data",
            "index",
            "train",
            "benchmark",
            "reproduce",
            "smoke",
            "search",
            "serve",
            "load",
            "sweep",
            "clean-generated",
        ],
    )
    parser.add_argument("--profile", choices=["fixture", "local", "full"], default="local")
    parser.add_argument("--source", choices=["amazon", "tasksource"], default="amazon")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--dense", action="store_true")
    parser.add_argument("--stem", action="store_true")
    parser.add_argument(
        "--cross", type=int, default=0, help="Number of preselected queries for cascade"
    )
    parser.add_argument("--samples", type=int, default=40)
    parser.add_argument("--part", choices=["dev", "test"], default="test")
    parser.add_argument("--query", default="")
    parser.add_argument("--method", default="bm25")
    parser.add_argument("-k", type=int, default=10)
    parser.add_argument(
        "--container", action="store_true", help="Listen on the container interface"
    )
    args = parser.parse_args(argv)
    cmd = args.command
    if args.samples < 1 or args.samples > 10000 or not 0 <= args.cross <= 500:
        parser.error("Use 1–10,000 samples and 0–500 cascade queries")
    if cmd == "doctor":
        print(json.dumps(doctor(), indent=2))
        return
    if cmd == "smoke":
        args.profile = "fixture"
        args.dense = False
        args.cross = 0
        args.samples = 5
    root = root_for(args.profile, args.source)
    if cmd == "clean-generated":
        clean_generated(root)
        return
    if cmd == "load":
        import httpx

        from .benchmark import distribution
        from .train import groups

        queries = groups(root, "dev")
        times = []
        with httpx.Client(base_url="http://127.0.0.1:8000", trust_env=False, timeout=30) as client:
            info = client.get("/health").raise_for_status().json()
            if info["profile"] != args.profile:
                raise ValueError("Wrong service profile")
            for i in range(args.samples):
                start = time.perf_counter()
                client.post(
                    "/search",
                    json={"query": queries[i % len(queries)].query, "method": args.method},
                ).raise_for_status()
                times.append(1000 * (time.perf_counter() - start))
        print(
            json.dumps(
                dict(
                    samples=args.samples,
                    http_ms=distribution(times),
                    qps=1000 * len(times) / sum(times),
                )
            )
        )
        return
    from .engine import Engine, build

    if cmd == "serve":
        import uvicorn

        from .api import create_app

        uvicorn.run(
            create_app(Engine(root, cross=args.cross > 0)),
            host="0.0.0.0" if args.container else "127.0.0.1",
            port=8000,
            access_log=False,
        )
        return
    if cmd == "search":
        print(
            json.dumps(
                Engine(root, cross=args.method == "cascade").search(args.query, args.k, args.method)
            )
        )
        return
    if cmd == "sweep":
        from .ann import sweep

        print(len(sweep(root, args.samples)), "configurations")
        return
    pipeline = cmd in {"reproduce", "smoke"}
    if pipeline or cmd == "data":
        from .data import prepare

        print(doctor(), flush=True)
        meta = prepare(args.input or Path("data") / args.source, root, args.profile, args.source)
        print(root, meta["count"], "products", meta["stats"]["selected"], flush=True)
    if pipeline or cmd == "index":
        build(root, args.dense)
    if pipeline or cmd == "train":
        from .train import train

        print(json.dumps(train(root, args.stem), indent=2), flush=True)
    if pipeline or cmd == "benchmark":
        from .benchmark import benchmark

        metrics = benchmark(root, args.part, args.samples, args.cross)
        print(root / "runs" / metrics["run"], metrics["paired"])
        if cmd == "smoke":
            assert metrics["judged"]["ranker"]["queries"] == 5
            assert metrics["retrieval"]["bm25"]["queries"] == 5
            assert Engine(root).search("Nova X100")["results"]


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, LookupError) as exc:
        sys.exit(f"SearchRank: {exc}")
