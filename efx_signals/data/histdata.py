"""Loader for free HistData.com tick files (no account needed).

Download: https://www.histdata.com/download-free-forex-data/?/ascii/tick-data-quotes/eurusd
(choose a month, click the link "HISTDATA_COM_ASCII_EURUSD_T202501.zip").

File format ("Generic ASCII" tick data), one ZIP per pair and month containing
``DAT_ASCII_<PAIR>_T_<YYYYMM>.csv``::

    20250106 000003660,1.030600,1.030770,0
    YYYYMMDD HHMMSSNNN, bid,     ask,     volume

Timestamps are in **EST without daylight-saving adjustments**, i.e. always
UTC-5, so UTC = timestamp + 5 hours. The volume column is always 0: bid/ask
volumes are set to 1 so the volume-imbalance features are simply neutral (0).

Usage::

    python -m efx_signals.data.histdata downloads/histdata     # folder with the ZIP/CSV files
    python -m efx_signals --source parquet
"""
from __future__ import annotations

import re
import sys
import zipfile
from pathlib import Path

import pandas as pd

EST_TO_UTC = pd.Timedelta(hours=5)
NAME = re.compile(r"(?:DAT_ASCII_|HISTDATA_COM_ASCII_)([A-Z]{6})_?T_?(\d{6})", re.I)


def read_histdata_csv(source) -> pd.DataFrame:
    """Parse one HistData tick CSV (path or file object) into Dukascopy-like columns."""
    raw = pd.read_csv(source, header=None, names=["dt", "bid", "ask", "volume"],
                      dtype={"dt": str, "bid": float, "ask": float, "volume": float})
    ts = pd.to_datetime(raw["dt"], format="%Y%m%d %H%M%S%f") + EST_TO_UTC
    return pd.DataFrame({"ts": ts, "ask": raw["ask"], "bid": raw["bid"],
                         "ask_volume": 1.0, "bid_volume": 1.0})


def read_histdata_file(path: str | Path) -> tuple[str, str, pd.DataFrame]:
    """Read a HistData ZIP or CSV; returns (pair, yyyymm, ticks)."""
    path = Path(path)
    m = NAME.search(path.name)
    if not m:
        raise ValueError(f"Unrecognised HistData file name: {path.name}")
    pair, month = m.group(1).upper(), m.group(2)
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z:
            csvs = [n for n in z.namelist() if n.lower().endswith(".csv")]
            if not csvs:
                raise ValueError(f"No CSV inside {path.name}")
            with z.open(csvs[0]) as f:
                df = read_histdata_csv(f)
    else:
        df = read_histdata_csv(path)
    return pair, month, df


def convert_folder(folder: str | Path, out_dir: str | Path = "data") -> list[Path]:
    """Convert every HistData ZIP/CSV in ``folder`` to ``data/<PAIR>_histdata_<YYYYMM>.parquet``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in (".zip", ".csv") and NAME.search(p.name))
    if not files:
        raise FileNotFoundError(f"No HistData tick files found in {folder}")
    for f in files:
        pair, month, df = read_histdata_file(f)
        out = out_dir / f"{pair}_histdata_{month}.parquet"
        df.to_parquet(out)
        written.append(out)
        print(f"{f.name}: {len(df):,} ticks -> {out}")
    return written


if __name__ == "__main__":
    convert_folder(sys.argv[1] if len(sys.argv) > 1 else "downloads/histdata")