"""Generate an HTML drift report comparing training reference vs live data.

Reads a model's reference distributions from its metadata and a file of live
feature values (CSV or Parquet, columns = feature names), computes PSI per
feature, and writes a self-contained HTML report with per-feature bin bars and
a color-coded PSI table.

Produce a live sample any way you like, for example a held-out or shifted CSV,
an export of recent production inputs, or the ``data/`` sample this repo ships.

Run::

    python -m src.drift_report --model credit --version v1 \
        --live data/live_sample.csv --out results/drift_report.html
"""

from __future__ import annotations

import argparse
import html
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.monitoring import (
    PSI_NO_SHIFT,
    PSI_SIGNIFICANT,
    bucket_freqs,
    interpret_psi,
    population_stability_index,
)
from src.registry import ModelRegistry

_STATUS_COLOR = {
    "no_shift": "#16a34a",
    "moderate_shift": "#d97706",
    "significant_shift": "#dc2626",
    "insufficient_data": "#6b7280",
}


def _load_live(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def compute_report(metadata: Dict[str, Any], live: pd.DataFrame) -> List[Dict[str, Any]]:
    reference = metadata.get("reference_distributions", {})
    rows: List[Dict[str, Any]] = []
    for feature in metadata["features"]:
        name = feature["name"]
        ref = reference.get(name)
        if ref is None or name not in live.columns:
            rows.append({"feature": name, "psi": None, "status": "insufficient_data"})
            continue
        values = pd.to_numeric(live[name], errors="coerce").dropna().to_numpy()
        live_freqs = bucket_freqs(values, ref["bin_edges"])
        psi = population_stability_index(ref["ref_freqs"], live_freqs)
        rows.append(
            {
                "feature": name,
                "psi": psi,
                "status": interpret_psi(psi),
                "samples": int(values.size),
                "ref_freqs": list(ref["ref_freqs"]),
                "live_freqs": [float(x) for x in live_freqs],
                "bin_edges": list(ref["bin_edges"]),
            }
        )
    return rows


def _bars(ref_freqs: List[float], live_freqs: List[float]) -> str:
    cells = []
    scale = max(max(ref_freqs, default=0.0), max(live_freqs, default=0.0), 1e-9)
    for r, l in zip(ref_freqs, live_freqs):
        rh = int(round(60 * r / scale))
        lh = int(round(60 * l / scale))
        cells.append(
            f'<div class="bin">'
            f'<div class="bar ref" style="height:{rh}px" title="ref {r:.3f}"></div>'
            f'<div class="bar live" style="height:{lh}px" title="live {l:.3f}"></div>'
            f"</div>"
        )
    return '<div class="bins">' + "".join(cells) + "</div>"


def render_html(metadata: Dict[str, Any], rows: List[Dict[str, Any]], live_rows: int) -> str:
    name = html.escape(f"{metadata['name']}_{metadata['version']}")
    table_rows = []
    feature_blocks = []
    for row in rows:
        color = _STATUS_COLOR.get(row["status"], "#6b7280")
        psi_text = f"{row['psi']:.4f}" if row["psi"] is not None else "n/a"
        table_rows.append(
            f"<tr>"
            f"<td>{html.escape(row['feature'])}</td>"
            f'<td style="text-align:right">{psi_text}</td>'
            f'<td><span class="pill" style="background:{color}">{row["status"]}</span></td>'
            f'<td style="text-align:right">{row.get("samples", 0)}</td>'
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

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Drift report - {name}</title>
<style>
  :root {{ color-scheme: light; }}
  body {{ font-family: -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif;
         margin: 0; padding: 2rem; background: #f8fafc; color: #0f172a; }}
  h1 {{ margin: 0 0 .25rem; font-size: 1.6rem; }}
  .muted {{ color: #64748b; margin: 0 0 1.5rem; }}
  table {{ border-collapse: collapse; width: 100%; max-width: 720px; background: #fff;
          border-radius: 8px; overflow: hidden; box-shadow: 0 1px 2px rgba(0,0,0,.06); }}
  th, td {{ padding: .6rem .8rem; border-bottom: 1px solid #e2e8f0; font-size: .95rem; }}
  th {{ text-align: left; background: #f1f5f9; }}
  .pill {{ color: #fff; padding: .1rem .5rem; border-radius: 999px; font-size: .78rem; }}
  .legend {{ margin: 1rem 0; font-size: .85rem; color: #475569; }}
  .feature {{ background: #fff; border-radius: 8px; padding: 1rem; margin: 1rem 0;
             max-width: 720px; box-shadow: 0 1px 2px rgba(0,0,0,.06); }}
  .feature h3 {{ margin: 0 0 .75rem; font-size: 1rem; display: flex;
                justify-content: space-between; align-items: center; }}
  .bins {{ display: flex; gap: 6px; align-items: flex-end; height: 64px; }}
  .bin {{ display: flex; gap: 2px; align-items: flex-end; flex: 1; }}
  .bar {{ width: 50%; border-radius: 2px 2px 0 0; }}
  .bar.ref {{ background: #94a3b8; }}
  .bar.live {{ background: #2563eb; }}
  .swatch {{ display: inline-block; width: 12px; height: 12px; border-radius: 2px;
            vertical-align: middle; margin-right: 4px; }}
</style>
</head>
<body>
  <h1>Drift report: {name}</h1>
  <p class="muted">Live rows: {live_rows} &middot; thresholds: PSI &lt; {PSI_NO_SHIFT} ok,
     {PSI_NO_SHIFT}&ndash;{PSI_SIGNIFICANT} moderate, &ge; {PSI_SIGNIFICANT} significant</p>
  <table>
    <thead><tr><th>feature</th><th>PSI</th><th>status</th><th>live samples</th></tr></thead>
    <tbody>
      {''.join(table_rows)}
    </tbody>
  </table>
  <p class="legend">
    <span class="swatch" style="background:#94a3b8"></span>reference (training)
    &nbsp;&nbsp;
    <span class="swatch" style="background:#2563eb"></span>live
  </p>
  {''.join(feature_blocks)}
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate an HTML drift report.")
    parser.add_argument("--root", default="models", help="registry root")
    parser.add_argument("--model", default="credit", help="model name")
    parser.add_argument("--version", default="latest", help="model version or 'latest'")
    parser.add_argument("--live", required=True, help="live feature file (.csv or .parquet)")
    parser.add_argument("--out", default="results/drift_report.html", help="output HTML path")
    args = parser.parse_args()

    registry = ModelRegistry(root=args.root)
    record = registry.resolve(args.model, args.version)
    live = _load_live(Path(args.live))
    rows = compute_report(record.metadata, live)

    print(f"Drift report for {record.name}_{record.version} ({len(live)} live rows):")
    for row in rows:
        psi_text = f"{row['psi']:.4f}" if row["psi"] is not None else "n/a"
        print(f"  {row['feature']:<24} PSI={psi_text:<8} {row['status']}")

    html_doc = render_html(record.metadata, rows, len(live))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_doc, encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
