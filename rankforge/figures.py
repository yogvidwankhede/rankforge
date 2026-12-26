"""Static SVG figures from committed results, standard library only.

    python -m rankforge.figures      # writes docs/figures/*.svg
"""
import json
import math
from pathlib import Path

from .config import RESULTS

OUT = Path(__file__).resolve().parent.parent / "docs" / "figures"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"


def text(x, y, value, size=12, fill=MUTED, anchor="start"):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" '
            f'text-anchor="{anchor}">{value}</text>')


def line(x1, y1, x2, y2, stroke=GRID, width=1):
    return (f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{stroke}" stroke-width="{width}"/>')


def dot(x, y, fill, title):
    return (f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{fill}" stroke="#ffffff" '
            f'stroke-width="1.5"><title>{title}</title></circle>')


def svg(width, height, label, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" role="img" aria-label="{label}" '
            f'font-family="system-ui, -apple-system, sans-serif">\n'
            f'<rect width="{width}" height="{height}" fill="#ffffff"/>\n'
            + "\n".join(body) + "\n</svg>\n")


def rerank_figure(rows, datasets):
    """nDCG@10 change from reranking the selected hybrid list, with 95% intervals."""
    systems = [("rerank/minilm-l6", "MiniLM-L6", BLUE), ("rerank/minilm-l12", "MiniLM-L12", ORANGE),
               ("rerank/bge-reranker", "bge-reranker", AQUA)]
    cells = {(r["dataset"], r["system"]): r for r in rows}
    low = math.floor(min(r["ci95"][0] for r in rows) * 20) / 20
    high = math.ceil(max(r["ci95"][1] for r in rows) * 20) / 20
    left, right, top, row = 110, 700, 74, 52

    def x(value):
        return left + (value - low) / (high - low) * (right - left)

    bottom = top + row * len(datasets)
    body = [text(16, 24, "Reranking the hybrid list: change in test nDCG@10", 15, INK),
            text(16, 42, "Dot: mean difference. Bar: 95% paired bootstrap interval.")]
    for i, (_, label, color) in enumerate(systems):
        body += [dot(400 + 100 * i, 56, color, label), text(409 + 100 * i, 60, label)]
    for step in range(round((high - low) / 0.05) + 1):
        value = low + 0.05 * step
        zero = abs(value) < 1e-9
        body.append(line(x(value), top, x(value), bottom, MUTED if zero else GRID))
        body.append(text(x(value), bottom + 16, "0" if zero else f"{value:+.2f}", anchor="middle"))
    for i, name in enumerate(datasets):
        body.append(text(16, top + row * i + row / 2 + 4, name, 13, INK))
        for j, (system, label, color) in enumerate(systems):
            r = cells[name, system]
            y = top + row * i + 13 + 13 * j
            a, b = r["ci95"]
            body.append(line(x(a), y, x(b), y, color, 2))
            body.append(dot(x(r["delta"]), y, color,
                            f"{name} {label}: {r['delta']:+.3f} ({a:+.3f} to {b:+.3f})"))
    body.append(text((left + right) / 2, bottom + 34,
                     "left of 0: reranking made the ranking worse", anchor="middle"))
    return svg(720, bottom + 46, "Change in nDCG@10 from reranking, by dataset", body)


def ann_figure(result):
    """recall@10 against exact search versus p50 milliseconds (log scale)."""
    left, right, top, bottom = 60, 600, 80, 364
    low_ms, high_ms, low_r = 0.05, 10.0, 0.4

    def x(ms):
        return left + math.log10(ms / low_ms) / math.log10(high_ms / low_ms) * (right - left)

    def y(recall):
        return bottom - (recall - low_r) / (1 - low_r) * (bottom - top)

    size = f"{result['vectors']:,} vectors, {result['dim']} dimensions"
    body = [text(16, 24, f"Approximate search on TREC-COVID ({result['encoder']})", 15, INK),
            text(16, 42, f"{size}; single thread, {result['queries']} queries.")]
    for tick in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        body += [line(left, y(tick), right, y(tick)),
                 text(left - 8, y(tick) + 4, f"{tick:.1f}", anchor="end")]
    for tick in (0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10):
        body += [line(x(tick), top, x(tick), bottom),
                 text(x(tick), bottom + 16, f"{tick:g}", anchor="middle")]
    body += [text((left + right) / 2, bottom + 36, "p50 milliseconds per query (log scale)",
                  anchor="middle"), text(16, top - 14, "recall@10")]
    for index, label, color in (("hnsw", "HNSW", BLUE), ("ivf", "IVF", ORANGE),
                                ("ivfpq", "IVF-PQ", AQUA)):
        points = [p for p in result["points"] if p["index"] == index]
        path = " ".join(f"{x(p['p50_ms']):.1f},{y(p['recall@10']):.1f}" for p in points)
        body.append(f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="2"/>')
        body += [dot(x(p["p50_ms"]), y(p["recall@10"]), color,
                     f"{label} {p['param']}={p['value']}: recall {p['recall@10']:.3f}, "
                     f"{p['p50_ms']:.2f} ms") for p in points]
        end = points[-1]
        body.append(text(x(end["p50_ms"]) + 9, y(end["recall@10"]) + (18 if index == "hnsw" else 4),
                         label, 12, INK))
    for p in result["points"]:
        if p["index"] == "flat":
            body += [dot(x(p["p50_ms"]), y(p["recall@10"]), INK, "exact search"),
                     text(x(p["p50_ms"]), y(p["recall@10"]) + 20, "exact", 12, INK, "middle")]
    return svg(640, bottom + 50, "Recall against latency for three index types", body)


def main():
    rows = json.loads((RESULTS / "secondary.json").read_text())
    datasets = list(dict.fromkeys(r["dataset"] for r in rows))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "rerank.svg").write_text(rerank_figure(
        [r for r in rows if r["against"] == "hybrid/selected"], datasets))
    (OUT / "ann.svg").write_text(ann_figure(
        json.loads((RESULTS / "ann" / "trec-covid.json").read_text())))


if __name__ == "__main__":
    main()
