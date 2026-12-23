import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def label(row: dict) -> str:
    suffix = {None: "", True: " fusion", False: " no fusion"}[row["fusion"]]
    return row["backend"] + suffix


def table(rows: list[dict]) -> list[str]:
    sizes = sorted({r["n"] for r in rows})
    lines = [
        "| backend | " + " | ".join(f"n={n}" for n in sizes) + " |",
        "|---" * (len(sizes) + 1) + "|",
    ]
    for name in dict.fromkeys(label(r) for r in rows):
        cells = {r["n"]: r for r in rows if label(r) == name}
        values = []
        for n in sizes:
            row = cells.get(n)
            if row is None:
                values.append("-")
            elif row["seconds"] is None:
                values.append(row["error"].replace("|", "/"))
            else:
                values.append(f"{row['seconds']:.4f}")
        lines.append(f"| {name} | " + " | ".join(values) + " |")
    return lines


def plot(rows: list[dict], title: str, path: Path) -> None:
    figure, axis = plt.subplots(figsize=(7, 4.5))
    for name in dict.fromkeys(label(r) for r in rows):
        points = sorted((r["n"], r["seconds"]) for r in rows if label(r) == name and r["seconds"] is not None)
        if points:
            axis.plot(*zip(*points), marker="o", label=name)
    axis.set(title=title, xlabel="qubits", ylabel="seconds", yscale="log")
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def render(results: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    lines = ["# Benchmarks", "", f"Median of {results['repeats']} runs after one warm-up, in seconds. A circuit stops at the first size over {results['limit_s']} s.", ""]
    lines += [f"- {key}: {value}" for key, value in results["environment"].items()]
    rows = results["rows"]
    for circuit, precision in dict.fromkeys((r["circuit"], r["precision"]) for r in rows):
        group = [r for r in rows if (r["circuit"], r["precision"]) == (circuit, precision)]
        name = f"{circuit}_{precision}.png"
        plot(group, f"{circuit}, {precision} precision", out / name)
        lines += ["", f"## {circuit}, {precision} precision", ""] + table(group) + ["", f"![{circuit} {precision}]({name})"]
    (out / "benchmarks.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path("reports/results.json"))
    parser.add_argument("--out", type=Path, default=Path("reports"))
    args = parser.parse_args()
    render(json.loads(args.results.read_text(encoding="utf-8")), args.out)


if __name__ == "__main__":
    main()
