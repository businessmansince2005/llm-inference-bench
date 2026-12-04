"""Build static GitHub Pages dashboard from benchmark JSON results."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from src.report import generate_html_caption


def _escape_js_str(s: str) -> str:
    return json.dumps(s)


def build_dashboard(input_dir: Path, output_dir: Path) -> None:
    """Generate an interactive HTML dashboard from JSON benchmark results."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load all result files
    results: list[dict[str, Any]] = []
    for json_file in sorted(input_dir.glob("*.json")):
        data = json.loads(json_file.read_text(encoding="utf-8"))
        if isinstance(data, list):
            results.extend(data)
        else:
            results.append(data)

    if not results:
        results = [
            {
                "backend": "dry-run",
                "model": "synthetic",
                "quantization": "none",
                "hardware": "CI / dry-run (no hardware)",
                "batch_size": 1,
                "input_len": 512,
                "output_len": 256,
                "ttft_ms": 75.0,
                "tpot_ms": 20.0,
                "per_seq_tok_per_sec": 50.0,
                "system_throughput_tok_per_sec": 50.0,
                "gpu_stall_pct": 10.0,
                "peak_vram_mb": None,
                "peak_ram_mb": None,
                "kv_cache_mb": None,
                "timestamp": 0.0,
            }
        ]

    # Group results by backend (sorted by batch_size)
    by_backend: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in results:
        by_backend[r["backend"]].append(r)
    for backend in by_backend:
        by_backend[backend].sort(key=lambda x: x["batch_size"])

    # --- Table rows ---
    rows = ""
    for r in results:
        vram = f"{r['peak_vram_mb']:.0f} MB" if r.get("peak_vram_mb") else "—"
        ram = f"{r['peak_ram_mb']:.0f} MB" if r.get("peak_ram_mb") else "—"
        kv = f"{r.get('kv_cache_mb', 0):.0f}" if r.get("kv_cache_mb") else "—"
        stall = f"{r['gpu_stall_pct']}%" if r.get("gpu_stall_pct") is not None else "—"
        rows += (
            f'<tr data-backend="{r["backend"]}" '
            f'data-hardware="{r.get("hardware", "")}" '
            f'data-quant="{r.get("quantization", "")}">'
            f"<td>{r['backend']}</td>"
            f"<td>{r['model']}</td>"
            f"<td>{r['quantization']}</td>"
            f"<td>{r.get('hardware', '')}</td>"
            f"<td>{r['batch_size']}</td>"
            f"<td>{r['input_len']}</td>"
            f"<td>{r['output_len']}</td>"
            f"<td>{r['ttft_ms']} ms</td>"
            f"<td>{r['tpot_ms']} ms</td>"
            f"<td>{r['per_seq_tok_per_sec']} tok/s</td>"
            f"<td>{r['system_throughput_tok_per_sec']} tok/s</td>"
            f"<td>{stall}</td>"
            f"<td>{vram}</td>"
            f"<td>{ram}</td>"
            f"<td>{kv}</td>"
            f"</tr>"
        )

    # --- Filter options ---
    backends_sorted = sorted(by_backend.keys())
    hardwares = sorted({r.get("hardware", "") for r in results if r.get("hardware")})
    quants = sorted({r.get("quantization", "") for r in results if r.get("quantization")})

    backend_options = "".join(
        f'<option value="{b}">{b}</option>' for b in backends_sorted
    )
    hardware_options = "".join(
        f'<option value="{h}">{h}</option>' for h in hardwares
    )
    quant_options = "".join(f'<option value="{q}">{q}</option>' for q in quants)

    # --- Latency chart datasets (Prefill=TTFT, Decode=TPOT) ---
    colors = ["#00d4aa", "#ffb300", "#ff4444", "#8b8b93", "#00a88c"]
    latency_datasets = []
    for idx, (backend, runs) in enumerate(by_backend.items()):
        color = colors[idx % len(colors)]
        batches = [r["batch_size"] for r in runs]
        ttfts = [r["ttft_ms"] for r in runs]
        tpots = [r["tpot_ms"] for r in runs]
        latency_datasets.append(
            {
                "label": f"{backend} — TTFT (Prefill)",
                "data": [{"x": b, "y": t} for b, t in zip(batches, ttfts)],
                "borderColor": color,
                "backgroundColor": color + "33",
                "borderWidth": 2,
                "pointRadius": 4,
                "tension": 0.4,
                "showLine": True,
            }
        )
        latency_datasets.append(
            {
                "label": f"{backend} — TPOT (Decode)",
                "data": [{"x": b, "y": t} for b, t in zip(batches, tpots)],
                "borderColor": color,
                "backgroundColor": color + "33",
                "borderWidth": 2,
                "pointRadius": 4,
                "borderDash": [6, 4],
                "tension": 0.4,
                "showLine": True,
            }
        )

    # --- Throughput chart datasets (Per-Seq vs System) ---
    throughput_datasets = []
    for idx, (backend, runs) in enumerate(by_backend.items()):
        color = colors[idx % len(colors)]
        throughput_datasets.append(
            {
                "label": f"{backend} — Per-Seq tok/s",
                "data": [
                    {"x": r["batch_size"], "y": r["per_seq_tok_per_sec"]}
                    for r in runs
                ],
                "borderColor": color,
                "backgroundColor": color + "33",
                "borderWidth": 2,
                "pointRadius": 4,
                "tension": 0.4,
            }
        )
        throughput_datasets.append(
            {
                "label": f"{backend} — System tok/s",
                "data": [
                    {"x": r["batch_size"], "y": r["system_throughput_tok_per_sec"]}
                    for r in runs
                ],
                "borderColor": color,
                "backgroundColor": color + "66",
                "borderWidth": 2,
                "pointRadius": 4,
                "borderDash": [6, 4],
                "tension": 0.4,
            }
        )

    # Serialize chart data as JS literals
    latency_js = json.dumps(latency_datasets)
    throughput_js = json.dumps(throughput_datasets)
    caption = generate_html_caption()

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <meta http-equiv="Cache-Control" content="no-cache, no-store, must-revalidate">
    <title>LLM Inference Benchmark Results</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}

        :root {{
            --bg: #0a0a0c;
            --panel: #121217;
            --panel-hover: #1a1a22;
            --text: #e8e8ea;
            --muted: #8b8b93;
            --accent: #00d4aa;
            --border: #2a2a33;
        }}

        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', sans-serif;
            background: var(--bg);
            color: var(--text);
            padding: 24px;
        }}

        h1 {{
            font-size: 1.5rem;
            font-weight: 700;
            margin-bottom: 8px;
            letter-spacing: -0.5px;
        }}

        .caption {{
            font-size: 0.85rem;
            color: var(--muted);
            margin-bottom: 24px;
            font-style: italic;
        }}

        .controls {{
            display: flex;
            gap: 12px;
            margin-bottom: 24px;
            flex-wrap: wrap;
            align-items: center;
        }}

        .filter-group {{
            display: flex;
            align-items: center;
            gap: 8px;
        }}

        .filter-group label {{
            font-size: 0.8rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            color: var(--muted);
        }}

        select {{
            background: var(--panel);
            border: 1px solid var(--border);
            color: var(--text);
            padding: 6px 12px;
            border-radius: 6px;
            font-size: 0.9rem;
            outline: none;
        }}

        select:focus {{ border-color: var(--accent); }}

        .table-container {{
            overflow-x: auto;
            margin-bottom: 32px;
        }}

        table {{
            border-collapse: collapse;
            width: 100%;
            background: var(--panel);
            box-shadow: 0 2px 8px rgba(0,0,0,0.3);
        }}

        th, td {{
            border: 1px solid var(--border);
            padding: 10px;
            text-align: left;
            font-size: 0.85rem;
        }}

        th {{
            background: var(--panel-hover);
            color: var(--muted);
            font-weight: 700;
            text-transform: uppercase;
            font-size: 0.7rem;
            position: sticky;
            top: 0;
        }}

        tr:nth-child(even) {{ background: #16161d; }}

        .charts {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 24px;
            margin-bottom: 32px;
        }}

        .chart-card {{
            background: var(--panel);
            border: 1px solid var(--border);
            border-radius: 8px;
            padding: 20px;
        }}

        .chart-title {{
            font-size: 0.85rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            color: var(--muted);
            margin-bottom: 16px;
        }}

        .chart-container {{
            position: relative;
            height: 320px;
        }}

        .footer {{
            margin-top: 32px;
            padding-top: 16px;
            border-top: 1px solid var(--border);
            font-size: 0.8rem;
            color: var(--muted);
        }}

        @media (max-width: 900px) {{
            .charts {{ grid-template-columns: 1fr; }}
            body {{ padding: 12px; }}
        }}
    </style>
</head>
<body>
    <h1>LLM Inference Benchmark Results</h1>
    <p class="caption">{caption}</p>

    <div class="controls">
        <div class="filter-group">
            <label for="backendFilter">Backend:</label>
            <select id="backendFilter">
                <option value="">All</option>
                {backend_options}
            </select>
        </div>
        <div class="filter-group">
            <label for="hardwareFilter">Hardware:</label>
            <select id="hardwareFilter">
                <option value="">All</option>
                {hardware_options}
            </select>
        </div>
        <div class="filter-group">
            <label for="quantFilter">Quantization:</label>
            <select id="quantFilter">
                <option value="">All</option>
                {quant_options}
            </select>
        </div>
    </div>

    <div class="table-container">
        <table id="resultsTable">
            <thead>
                <tr>
                    <th>Backend</th><th>Model</th><th>Quantization</th><th>Hardware</th>
                    <th>Batch</th><th>Input Len</th><th>Output Len</th>
                    <th>TTFT (ms)</th><th>TPOT (ms)</th><th>Per-Seq tok/s</th>
                    <th>System tok/s</th><th>GPU Stall %</th><th>Peak VRAM</th><th>Peak RAM</th><th>KV Cache MB</th>
                </tr>
            </thead>
            <tbody>
                {rows}
            </tbody>
        </table>
    </div>

    <div class="charts">
        <div class="chart-card">
            <div class="chart-title">Prefill vs Decode Latency by Batch Size</div>
            <div class="chart-container">
                <canvas id="chartLatency"></canvas>
            </div>
        </div>
        <div class="chart-card">
            <div class="chart-title">Per-Seq vs System Throughput</div>
            <div class="chart-container">
                <canvas id="chartThroughput"></canvas>
            </div>
        </div>
    </div>

    <div class="footer">
        Generated by llm-inference-bench · Backends: Ollama (streaming), HF-CUDA (torch.cuda.Event + pynvml), Dry-run (CI) · Neutral engineering metrics only.
    </div>

    <script>
        // Table filtering
        const backendFilter = document.getElementById('backendFilter');
        const hardwareFilter = document.getElementById('hardwareFilter');
        const quantFilter = document.getElementById('quantFilter');
        const rows = document.querySelectorAll('#resultsTable tbody tr');

        function filterTable() {{
            const b = backendFilter.value;
            const h = hardwareFilter.value;
            const q = quantFilter.value;

            rows.forEach(row => {{
                const show =
                    (!b || row.dataset.backend === b) &&
                    (!h || row.dataset.hardware === h) &&
                    (!q || row.dataset.quant === q);
                row.style.display = show ? '' : 'none';
            }});
        }}

        backendFilter.addEventListener('change', filterTable);
        hardwareFilter.addEventListener('change', filterTable);
        quantFilter.addEventListener('change', filterTable);

        // Latency chart: Prefill (TTFT) vs Decode (TPOT) by batch size
        const latencyCtx = document.getElementById('chartLatency').getContext('2d');
        new Chart(latencyCtx, {{
            type: 'line',
            data: {{ datasets: {latency_js} }},
            options: {{
                responsive: true,
                maintainAspectRatio: false,
                animation: false,
                interaction: {{ mode: 'index', intersect: false }},
                plugins: {{
                    legend: {{ position: 'top', labels: {{ color: '#e8e8ea', font: {{ size: 11 }} }} }}
                }},
                scales: {{
                    x: {{
                        type: 'linear',
                        title: {{ display: true, text: 'Batch Size', color: '#8b8b93', font: {{ size: 12 }} }},
                        ticks: {{ color: '#8b8b93', font: {{ size: 10 }} }},
                        min: 1, max: 8
                    }},
                    y: {{
                        title: {{ display: true, text: 'Latency (ms)', color: '#8b8b93', font: {{ size: 12 }} }},
                        ticks: {{ color: '#8b8b93', font: {{ size: 10 }} }},
                        beginAtZero: true
                    }}
                }}
            }}
        }});

        // Throughput chart: Per-Seq vs System by batch size
        const throughputCtx = document.getElementById('chartThroughput').getContext('2d');
        new Chart(throughputCtx, {{
            type: 'line',
            data: {{ datasets: {throughput_js} }},
            options: {{
                responsive: true,
                maintainAspectRatio: false,
                animation: false,
                interaction: {{ mode: 'index', intersect: false }},
                plugins: {{
                    legend: {{ position: 'top', labels: {{ color: '#e8e8ea', font: {{ size: 11 }} }} }}
                }},
                scales: {{
                    x: {{
                        type: 'linear',
                        title: {{ display: true, text: 'Batch Size', color: '#8b8b93', font: {{ size: 12 }} }},
                        ticks: {{ color: '#8b8b93', font: {{ size: 10 }} }},
                        min: 1, max: 8
                    }},
                    y: {{
                        title: {{ display: true, text: 'Tokens/sec', color: '#8b8b93', font: {{ size: 12 }} }},
                        ticks: {{ color: '#8b8b93', font: {{ size: 10 }} }},
                        beginAtZero: true
                    }}
                }}
            }}
        }});
    </script>
</body>
</html>"""

    (output_dir / "index.html").write_text(html, encoding="utf-8")
    print(f"Dashboard written to {output_dir / 'index.html'} with {len(results)} results")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Build benchmark dashboard")
    parser.add_argument("--input", default="results", help="Input directory with JSON results")
    parser.add_argument("--output", default="dashboard", help="Output directory for dashboard")
    args = parser.parse_args()

    build_dashboard(Path(args.input), Path(args.output))


if __name__ == "__main__":
    main()
