"""Latency shootout: joblib server vs ONNX server.

Fires a fixed payload at both /predict endpoints under two load profiles and
reports p50/p95/p99 plus throughput as a markdown table. The payload is built
from the model's feature means (from metadata) so it is always schema-valid.

Both servers must be running, e.g.::

    MODEL_ROOT=models uvicorn src.serve_fastapi:app --port 8000
    MODEL_ROOT=models uvicorn src.serve_onnx:app   --port 8001

Then::

    python -m src.benchmark --requests 500 --concurrency 32

Numbers are machine-dependent. Report your own; do not trust anyone else's.
"""

from __future__ import annotations

import argparse
import asyncio
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
import numpy as np

from src.registry import ModelRegistry


def build_payload(metadata: Dict[str, Any]) -> Dict[str, Any]:
    """A schema-valid payload from feature means (ints cast to int)."""
    payload: Dict[str, Any] = {}
    for feature in metadata["features"]:
        mean = float(feature["mean"])
        payload[feature["name"]] = int(round(mean)) if feature["dtype"].startswith("int") else mean
    return payload


def percentiles(latencies: List[float]) -> Dict[str, float]:
    if not latencies:
        return {"p50": float("nan"), "p95": float("nan"), "p99": float("nan"), "mean": float("nan")}
    arr = np.asarray(latencies, dtype=float)
    return {
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "mean": float(np.mean(arr)),
    }


async def _one(client: httpx.AsyncClient, url: str, payload: Dict[str, Any]) -> float:
    start = time.perf_counter()
    resp = await client.post(url, json=payload)
    resp.raise_for_status()
    return (time.perf_counter() - start) * 1000.0


async def run_sequential(
    client: httpx.AsyncClient, url: str, payload: Dict[str, Any], n: int
) -> Dict[str, float]:
    latencies: List[float] = []
    wall_start = time.perf_counter()
    for _ in range(n):
        latencies.append(await _one(client, url, payload))
    wall = time.perf_counter() - wall_start
    result = percentiles(latencies)
    result["throughput_rps"] = n / wall if wall > 0 else float("nan")
    return result


async def run_concurrent(
    client: httpx.AsyncClient, url: str, payload: Dict[str, Any], n: int, concurrency: int
) -> Dict[str, float]:
    semaphore = asyncio.Semaphore(concurrency)
    latencies: List[float] = []

    async def worker() -> None:
        async with semaphore:
            latencies.append(await _one(client, url, payload))

    wall_start = time.perf_counter()
    await asyncio.gather(*(worker() for _ in range(n)))
    wall = time.perf_counter() - wall_start
    result = percentiles(latencies)
    result["throughput_rps"] = n / wall if wall > 0 else float("nan")
    return result


async def warmup(client: httpx.AsyncClient, url: str, payload: Dict[str, Any], n: int = 20) -> None:
    for _ in range(n):
        try:
            await _one(client, url, payload)
        except httpx.HTTPError:
            return


async def benchmark_target(
    name: str, base_url: str, path: str, payload: Dict[str, Any], requests: int, concurrency: int
) -> Optional[Dict[str, Dict[str, float]]]:
    url = base_url.rstrip("/") + path
    async with httpx.AsyncClient(timeout=30.0) as client:
        try:
            await warmup(client, url, payload)
        except httpx.HTTPError as exc:
            print(f"  [{name}] not reachable at {url}: {exc}")
            return None
        print(f"  [{name}] sequential x{requests} ...")
        seq = await run_sequential(client, url, payload, requests)
        print(f"  [{name}] concurrent x{requests} (c={concurrency}) ...")
        con = await run_concurrent(client, url, payload, requests, concurrency)
    return {"sequential": seq, "concurrent": con}


def render_markdown(results: Dict[str, Dict[str, Dict[str, float]]], meta: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append(f"# Latency benchmark: {meta['model']}_{meta['version']}")
    lines.append("")
    lines.append(f"- requests: {meta['requests']}  concurrency: {meta['concurrency']}")
    lines.append(f"- payload: feature means from metadata")
    lines.append("- latencies in milliseconds, client-side, machine-dependent")
    lines.append("")
    lines.append("| backend | profile | p50 | p95 | p99 | mean | throughput rps |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for backend, profiles in results.items():
        for profile in ("sequential", "concurrent"):
            r = profiles[profile]
            lines.append(
                f"| {backend} | {profile} | {r['p50']:.2f} | {r['p95']:.2f} | "
                f"{r['p99']:.2f} | {r['mean']:.2f} | {r['throughput_rps']:.0f} |"
            )
    lines.append("")
    return "\n".join(lines)


async def _main_async(args) -> None:
    registry = ModelRegistry(root=args.root)
    record = registry.resolve(args.model, args.version)
    payload = build_payload(record.metadata)
    path = f"/predict/{record.name}/{record.version}"

    targets = {"joblib": args.joblib_url, "onnx": args.onnx_url}
    results: Dict[str, Dict[str, Dict[str, float]]] = {}
    for name, base_url in targets.items():
        print(f"Benchmarking {name} at {base_url} ...")
        outcome = await benchmark_target(
            name, base_url, path, payload, args.requests, args.concurrency
        )
        if outcome is not None:
            results[name] = outcome

    if not results:
        print("\nNo servers responded. Start the servers first (see module docstring).")
        return

    meta = {
        "model": record.name,
        "version": record.version,
        "requests": args.requests,
        "concurrency": args.concurrency,
    }
    markdown = render_markdown(results, meta)
    print("\n" + markdown)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(markdown, encoding="utf-8")
    print(f"Wrote {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark joblib vs ONNX serving latency.")
    parser.add_argument("--root", default="models")
    parser.add_argument("--model", default="credit")
    parser.add_argument("--version", default="latest")
    parser.add_argument("--joblib-url", default="http://localhost:8000")
    parser.add_argument("--onnx-url", default="http://localhost:8001")
    parser.add_argument("--requests", type=int, default=500)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--out", default="results/benchmark.md")
    args = parser.parse_args()
    asyncio.run(_main_async(args))


if __name__ == "__main__":
    main()
