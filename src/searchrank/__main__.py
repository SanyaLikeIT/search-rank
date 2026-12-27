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
            "verify-report",
            "demo-local",
            "build-ann",
            "export-job",
            "import-results",
            "research",
            "gpu-check",
            "simulate",
            "elastic-index",
            "elastic-dev",
            "track",
            "migrate",
            "publish-report",
            "download-e5",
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
    from .options import Options

    parser.add_argument("--research", action="store_true")
    parser.add_argument("--legacy", action="store_true")
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--kind", choices=["dense", "cross"], default="dense")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--backend", choices=["exact", "flat", "hnsw"], default="exact")
    parser.add_argument("--dim", type=int, choices=[64, 128, 384], default=384)
    parser.add_argument("--options", type=json.loads, default={})
    args = parser.parse_args(argv)
    options = Options(**args.options, backend=args.backend, dim=args.dim)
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
    if cmd == "verify-report":
        from .verify import verify

        print(verify(root, args.report))
        return
    if cmd == "publish-report":
        from .verify import publish

        publish(root, Path("reports") / "repeat")
        return
    if cmd == "download-e5":
        from .accelerate import fetch_e5

        fetch_e5()
        return
    if cmd == "simulate":
        from .common import save
        from .events import experiment

        save(Path("artifacts/simulated/results.json"), experiment())
        return
    if cmd in {"migrate", "track", "elastic-index", "elastic-dev"}:
        from .services import service_command

        service_command(cmd, root, args.samples)
        return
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

    if cmd == "demo-local":
        try:
            if args.profile == "fixture" or not (root / "decision.json").exists():
                raise ValueError("No trained local index")
            if Engine(root, cross=args.cross > 0).meta["source"] == "fixture":
                raise ValueError("Synthetic")
        except (ValueError, OSError) as exc:
            raise ValueError(
                "Real profile unavailable. Run make download, make models and make reproduce first."
            ) from exc
        return
    if cmd == "gpu-check":
        from .accelerate import enable_cuda
        from .common import save
        from .dense import Encoder

        result = [enable_cuda(Encoder(kind)) for kind in ("dense", "cross")]
        save(root / "gpu.json", result)
        print(result)
        return
    if cmd == "build-ann":
        from .backends import build_ann

        print(build_ann(Engine(root, trained=False), args.backend, args.dim))
        return
    if cmd == "research":
        from .research import run

        run(root, args.samples)
        return
    if cmd in ("export-job", "import-results"):
        from .exchange import export_job, import_results

        if cmd == "export-job":
            print(export_job(root, args.kind, args.part, args.samples))
        elif args.input:
            print(import_results(root, args.kind, args.input))
        else:
            parser.error("Pass --input for the returned bundle")
        return
    if cmd == "serve":
        import uvicorn

        from .api import create_app

        uvicorn.run(
            create_app(Engine(root, cross=args.cross > 0, gpu=args.gpu)),
            host="0.0.0.0" if args.container else "127.0.0.1",
            port=8000,
            access_log=False,
        )
        return
    if cmd == "search":
        engine = Engine(root, cross=args.method == "cascade", gpu=args.gpu)
        if args.method == "elastic":
            from .services import Elastic
            from .text import tokens

            if not tokens(args.query) or len(args.query) > 256 or not 1 <= args.k <= 100:
                parser.error("Pass a query of up to 256 characters and k in 1–100")
            result = Elastic().search(engine, args.query, args.k, options)
        else:
            result = engine.search(args.query, args.k, args.method, options)
        print(json.dumps(result))
        return
    if cmd == "sweep":
        from .ann import sweep

        print(len(sweep(root, args.samples, args.legacy)), "configurations")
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

        print(json.dumps(train(root, args.stem, args.research), indent=2), flush=True)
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
