"""Command line.

python -m efx_signals                         # simulated data, EURUSD, 5-min horizon
python -m efx_signals --horizon 15 --no-mlp
python -m efx_signals --source parquet        # Dukascopy files in data/<PAIR>_*.parquet
"""
import argparse
import warnings

from .pipeline import run_experiment, save_outputs
from .report import write_report


def main(argv=None):
    p = argparse.ArgumentParser(description="eFX Signals: short-term FX volatility/direction models + flow markouts")
    p.add_argument("--target", default="EURUSD")
    p.add_argument("--horizon", type=int, default=5, help="forecast horizon in minutes")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--test-days", type=int, default=3)
    p.add_argument("--source", choices=["simulate", "parquet"], default="simulate")
    p.add_argument("--weeks", type=int, default=6, help="weeks of simulated data")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--no-mlp", action="store_true")
    p.add_argument("--no-flow", action="store_true")
    p.add_argument("--out", default="outputs")
    a = p.parse_args(argv)
    warnings.filterwarnings("ignore", category=UserWarning)
    res = run_experiment(a.target, a.horizon, a.folds, a.test_days, a.source, a.weeks, a.seed,
                         run_mlp=not a.no_mlp, run_flow=not a.no_flow)
    out = save_outputs(res, a.out)
    rep = write_report(res, out / "report.html")
    print(res.vol_metrics.round(4).to_string(index=False))
    print(f"Outputs in {out}/ - report: {rep}")


if __name__ == "__main__":
    main()
