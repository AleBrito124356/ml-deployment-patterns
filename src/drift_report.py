"""HTML drift report and pipeline gate: training reference vs a live sample.

Reads a model's reference distributions from its metadata and a file of live
feature values (CSV or Parquet, columns = feature names), computes PSI per
feature, and writes a self-contained HTML report with per-feature bin bars and
a color-coded PSI table (optionally also JSON).

Small samples are not drift: with 10 bins, PSI from sampling noise alone is
about ``9 / n`` (0.60 at 15 rows, 0.045 at 200). Features with fewer than
``--min-samples`` usable values report ``insufficient_data`` instead of a
number, so a 15-row CSV can no longer "detect" drift on 8 of 10 features.

``--fail-on moderate|significant`` makes the command exit 1 when any feature
reaches that level, so it can gate a scoring or retraining pipeline.

Generate a live sample with ``python -m src.simulate`` (baseline or shifted),
export recent production inputs, or use the ``data/`` samples this repo ships.

Run::

    python -m src.drift_report --live data/sample_applicants_recession.csv \
        --out results/drift_report.html --fail-on significant
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

from src.monitoring import (
    DEFAULT_MIN_SAMPLES,
    PSI_NO_SHIFT,
    PSI_SIGNIFICANT,
    bucket_freqs,
    interpret_psi,
    population_stability_index,
)
from src.registry import ModelRegistry, RegistryError

_STATUS_COLOR = {
    "no_shift": "#15803d",
    "moderate_shift": "#b45309",
    "significant_shift": "#b91c1c",
    "insufficient_data": "#64748b",
    "missing_column": "#64748b",
}
_SEVERITY = {"no_shift": 0, "moderate_shift": 1, "significant_shift": 2}
FAIL_LEVELS = {"moderate": "moderate_shift", "significant": "significant_shift"}


def _load_live(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def compute_report(
    metadata: Dict[str, Any], live: pd.DataFrame, min_samples: int = DEFAULT_MIN_SAMPLES
) -> List[Dict[str, Any]]:
    """Per-feature PSI rows. Features below ``min_samples`` get no PSI."""
    reference = metadata.get("reference_distributions", {})
    rows: List[Dict[str, Any]] = []
    for feature in metadata["features"]:
        name = feature["name"]
        ref = reference.get(name)
        if ref is None or name not in live.columns:
            rows.append({"feature": name, "psi": None, "status": "missing_column", "samples": 0})
            continue
        values = pd.to_numeric(live[name], errors="coerce")
        values = values[values.notna() & values.abs().ne(float("inf"))].to_numpy()
        row: Dict[str, Any] = {
            "feature": name,
            "samples": int(values.size),
            "ref_freqs": list(ref["ref_freqs"]),
            "bin_edges": list(ref["bin_edges"]),
        }
        if values.size < min_samples:
            row.update({"psi": None, "status": "insufficient_data", "live_freqs": None})
        else:
            live_freqs = bucket_freqs(values, ref["bin_edges"])
            psi = population_stability_index(ref["ref_freqs"], live_freqs)
            row.update(
                {"psi": psi, "status": interpret_psi(psi), "live_freqs": [float(x) for x in live_freqs]}
            )
        rows.append(row)
    return rows


def gate(rows: List[Dict[str, Any]], fail_on: Optional[str]) -> List[str]:
    """Features at or above the ``fail_on`` level (``moderate``/``significant``)."""
    if not fail_on:
        return []
    threshold = _SEVERITY[FAIL_LEVELS[fail_on]]
    return [r["feature"] for r in rows if _SEVERITY.get(r["status"], -1) >= threshold]


def _bars(ref_freqs: List[float], live_freqs: List[float]) -> str:
    cells = []
    scale = max(max(ref_freqs, default=0.0), max(live_freqs, default=0.0), 1e-9)
    for r, l in zip(ref_freqs, live_freqs):
        rh = int(round(60 * r / scale))
        lh = int(round(60 * l / scale))
        cells.append(
            f'<div class="bin">'
            f'<div class="bar ref" style="height:{rh}px" title="reference {r:.3f}"></div>'
            f'<div class="bar live" style="height:{lh}px" title="live {l:.3f}"></div>'
            f"</div>"
        )
    return '<div class="bins" role="img" aria-label="reference vs live bin proportions">' + "".join(cells) + "</div>"


def render_html(
    metadata: Dict[str, Any],
    rows: List[Dict[str, Any]],
    live_rows: int,
    min_samples: int = DEFAULT_MIN_SAMPLES,
    source: str = "",
) -> str:
    name = html.escape(f"{metadata['name']}_{metadata['version']}")
    counts = {status: sum(1 for r in rows if r["status"] == status) for status in _STATUS_COLOR}
    table_rows = []
    feature_blocks = []
    for row in rows:
        color = _STATUS_COLOR.get(row["status"], "#64748b")
        psi_text = f"{row['psi']:.4f}" if row["psi"] is not None else "n/a"
        table_rows.append(
            f"<tr>"
            f"<td>{html.escape(row['feature'])}</td>"
            f'<td class="num">{psi_text}</td>'
            f'<td><span class="pill" style="background:{color}">{row["status"]}</span></td>'
            f'<td class="num">{row.get("samples", 0)}</td>'
            f"</tr>"
        )
        if row["psi"] is not None:
            feature_blocks.append(
                f'<section class="feature">'
                f"<h3>{html.escape(row['feature'])} "
                f'<span class="pill" style="background:{color}">PSI {row["psi"]:.4f}</span></h3>'
                f"{_bars(row['ref_freqs'], row['live_freqs'])}"
                f"</section>"
            )

    summary = (
        f"{counts['significant_shift']} significant, {counts['moderate_shift']} moderate, "
        f"{counts['no_shift']} stable, {counts['insufficient_data'] + counts['missing_column']} without enough data"
    )
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Drift report - {name}</title>
<style>
  :root {{ color-scheme: light dark; --bg: #f8fafc; --fg: #0f172a; --muted: #64748b;
          --card: #ffffff; --line: #e2e8f0; --head: #f1f5f9; --ref: #94a3b8; --live: #2563eb; }}
  @media (prefers-color-scheme: dark) {{
    :root {{ --bg: #0b1220; --fg: #e2e8f0; --muted: #94a3b8; --card: #111a2e; --line: #1e293b;
            --head: #16213a; --ref: #64748b; --live: #60a5fa; }}
  }}
  body {{ font-family: -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif;
         margin: 0; padding: 2rem 1rem; background: var(--bg); color: var(--fg); }}
  main {{ max-width: 760px; margin: 0 auto; }}
  h1 {{ margin: 0 0 .25rem; font-size: 1.6rem; }}
  .muted {{ color: var(--muted); margin: 0 0 1rem; line-height: 1.5; }}
  .summary {{ font-weight: 600; margin: 0 0 1.25rem; }}
  table {{ border-collapse: collapse; width: 100%; background: var(--card);
          border-radius: 8px; overflow: hidden; box-shadow: 0 1px 2px rgba(0,0,0,.06); }}
  th, td {{ padding: .6rem .8rem; border-bottom: 1px solid var(--line); font-size: .95rem; }}
  th {{ text-align: left; background: var(--head); }}
  td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .pill {{ color: #fff; padding: .1rem .5rem; border-radius: 999px; font-size: .78rem; white-space: nowrap; }}
  .legend {{ margin: 1rem 0; font-size: .85rem; color: var(--muted); }}
  .feature {{ background: var(--card); border-radius: 8px; padding: 1rem; margin: 1rem 0;
             box-shadow: 0 1px 2px rgba(0,0,0,.06); }}
  .feature h3 {{ margin: 0 0 .75rem; font-size: 1rem; display: flex; gap: .5rem;
                justify-content: space-between; align-items: center; }}
  .bins {{ display: flex; gap: 6px; align-items: flex-end; height: 64px; }}
  .bin {{ display: flex; gap: 2px; align-items: flex-end; flex: 1; }}
  .bar {{ width: 50%; border-radius: 2px 2px 0 0; }}
  .bar.ref {{ background: var(--ref); }}
  .bar.live {{ background: var(--live); }}
  .swatch {{ display: inline-block; width: 12px; height: 12px; border-radius: 2px;
            vertical-align: middle; margin-right: 4px; }}
</style>
</head>
<body>
<main>
  <h1>Drift report: {name}</h1>
  <p class="muted">Live rows: {live_rows}{(" from " + html.escape(source)) if source else ""} &middot;
     reference: {metadata.get("training_rows", "n/a")} training rows &middot;
     minimum {min_samples} usable values per feature &middot;
     PSI &lt; {PSI_NO_SHIFT} stable, {PSI_NO_SHIFT}&ndash;{PSI_SIGNIFICANT} moderate, &ge; {PSI_SIGNIFICANT} significant</p>
  <p class="summary">{summary}</p>
  <table>
    <thead><tr><th>feature</th><th>PSI</th><th>status</th><th>live samples</th></tr></thead>
    <tbody>
      {''.join(table_rows)}
    </tbody>
  </table>
  <p class="legend">
    <span class="swatch" style="background:var(--ref)"></span>reference (training)
    &nbsp;&nbsp;
    <span class="swatch" style="background:var(--live)"></span>live
  </p>
  {''.join(feature_blocks)}
</main>
</body>
</html>
"""


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Generate an HTML drift report (and optionally gate on it).")
    parser.add_argument("--root", default="models", help="registry root")
    parser.add_argument("--model", default="credit", help="model name")
    parser.add_argument("--version", default="latest", help="model version, alias or 'latest'")
    parser.add_argument("--live", required=True, help="live feature file (.csv or .parquet)")
    parser.add_argument("--out", default="results/drift_report.html", help="output HTML path")
    parser.add_argument("--json", dest="json_out", default=None, help="also write the rows as JSON")
    parser.add_argument(
        "--min-samples",
        type=int,
        default=DEFAULT_MIN_SAMPLES,
        help=f"minimum usable values per feature before PSI is reported (default {DEFAULT_MIN_SAMPLES})",
    )
    parser.add_argument(
        "--fail-on",
        choices=sorted(FAIL_LEVELS),
        default=None,
        help="exit 1 if any feature reaches this drift level",
    )
    args = parser.parse_args(argv)

    try:
        record = ModelRegistry(root=args.root).resolve(args.model, args.version)
    except RegistryError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    live_path = Path(args.live)
    if not live_path.is_file():
        print(f"error: live file not found: {live_path}", file=sys.stderr)
        return 2
    live = _load_live(live_path)
    rows = compute_report(record.metadata, live, min_samples=args.min_samples)

    print(f"Drift report for {record.name}_{record.version} ({len(live)} live rows, min {args.min_samples}):")
    for row in rows:
        psi_text = f"{row['psi']:.4f}" if row["psi"] is not None else "n/a"
        print(f"  {row['feature']:<24} PSI={psi_text:<8} {row['status']:<18} n={row['samples']}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        render_html(record.metadata, rows, len(live), args.min_samples, source=live_path.name), encoding="utf-8"
    )
    print(f"Wrote {out_path}")
    if args.json_out:
        json_path = Path(args.json_out)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(
            json.dumps(
                {
                    "model": record.name,
                    "version": record.version,
                    "live_rows": len(live),
                    "min_samples": args.min_samples,
                    "features": [
                        {k: r.get(k) for k in ("feature", "psi", "status", "samples")} for r in rows
                    ],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Wrote {json_path}")

    failing = gate(rows, args.fail_on)
    if failing:
        print(f"DRIFT GATE FAILED (--fail-on {args.fail_on}): {', '.join(failing)}", file=sys.stderr)
        return 1
    if all(r["psi"] is None for r in rows):
        print("warning: no feature had enough samples for a PSI", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
