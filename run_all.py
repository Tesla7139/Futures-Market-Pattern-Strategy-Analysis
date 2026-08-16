"""
Execute the complete analysis pipeline from a clean environment.

    python run_all.py                 # run notebooks 01-06 in order
    python run_all.py --refresh-data  # re-download instead of using data/raw cache
    python run_all.py --check         # verify outputs without re-running

Each notebook is executed in order with nbconvert and written back in place, so
the committed notebooks contain the outputs that produced the committed results.
Execution stops at the first failure - a partially-run pipeline would produce
results files that disagree with each other.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

NOTEBOOKS = [
    "01_data_collection_cleaning.ipynb",
    "02_market_analysis.ipynb",
    "03_pattern_analysis.ipynb",
    "04_strategy_development.ipynb",
    "05_backtesting.ipynb",
    "06_out_of_sample_analysis.ipynb",
]

EXPECTED_OUTPUTS = [
    "results/pattern_results.csv",
    "results/strategy_results.csv",
    "results/cross_market_results.csv",
    "results/final_results.md",
    "results/resume_bullets.md",
    "results/interview_notes.md",
]


def banner(text: str, char: str = "=") -> None:
    print(f"\n{char * 78}\n{text}\n{char * 78}", flush=True)


def run_notebook(path: Path, timeout: int = 1800) -> float:
    import nbformat
    from nbclient import NotebookClient

    started = time.time()
    nb = nbformat.read(path, as_version=4)
    client = NotebookClient(
        nb,
        timeout=timeout,
        kernel_name="python3",
        resources={"metadata": {"path": str(path.parent)}},
        allow_errors=False,
    )
    client.execute()
    nbformat.write(nb, path)
    return time.time() - started


def check_outputs() -> bool:
    banner("OUTPUT CHECK")
    ok = True
    for rel in EXPECTED_OUTPUTS:
        p = ROOT / rel
        if p.exists() and p.stat().st_size > 0:
            print(f"  OK      {rel:<42} {p.stat().st_size:>10,} bytes")
        else:
            print(f"  MISSING {rel}")
            ok = False

    charts = sorted((ROOT / "results" / "charts").glob("*.png"))
    print(f"\n  Charts generated: {len(charts)}")
    for c in charts:
        print(f"    - {c.name}")
    if not charts:
        ok = False
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--refresh-data", action="store_true",
                    help="clear data/raw so the pipeline re-downloads")
    ap.add_argument("--check", action="store_true",
                    help="only verify outputs, do not execute")
    args = ap.parse_args()

    if args.check:
        return 0 if check_outputs() else 1

    from src import config

    banner("FUTURES MARKET PATTERN & STRATEGY ANALYSIS")
    print(f"Root        : {ROOT}")
    print(f"Python      : {sys.version.split()[0]}")
    print(f"Instrument  : {config.PRIMARY_LABEL}  [{config.PRIMARY_TICKER}]")
    print(f"Cross-check : {config.CROSS_LABEL}  [{config.CROSS_TICKER}]")
    print(f"Sample      : {config.START_DATE} -> {config.END_DATE}")
    print(f"IS / OOS    : {config.IS_FRACTION:.0%} / {1 - config.IS_FRACTION:.0%}, chronological")
    print(f"Costs       : {2 * (config.COST_BPS_PER_SIDE + config.SLIPPAGE_BPS_PER_SIDE):.0f} bps round trip")

    if args.refresh_data:
        if config.RAW_DIR.exists():
            shutil.rmtree(config.RAW_DIR)
            config.RAW_DIR.mkdir(parents=True, exist_ok=True)
        print("\nCleared data/raw - the pipeline will re-download.")

    total = 0.0
    for i, name in enumerate(NOTEBOOKS, 1):
        path = ROOT / "notebooks" / name
        if not path.exists():
            print(f"\nERROR: {path} not found.")
            return 1

        banner(f"[{i}/{len(NOTEBOOKS)}] {name}", "-")
        try:
            elapsed = run_notebook(path)
        except Exception as exc:  # noqa: BLE001 - we want the message, then stop
            print(f"\nFAILED: {name}")
            print(f"{type(exc).__name__}: {exc}")
            print("\nPipeline halted. A partially-run pipeline would leave the results")
            print("files inconsistent with each other, so nothing further is executed.")
            return 1

        total += elapsed
        print(f"  completed in {elapsed:.1f}s")

    banner(f"PIPELINE COMPLETE in {total:.1f}s")
    ok = check_outputs()

    if ok:
        print("\nRead results/final_results.md for the full write-up.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
