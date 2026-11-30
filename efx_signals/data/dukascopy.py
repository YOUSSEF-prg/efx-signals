"""Download and decode free historical tick data from Dukascopy.

Each hour of ticks is an LZMA-compressed binary file (``.bi5``)::

    https://datafeed.dukascopy.com/datafeed/EURUSD/2025/00/06/13h_ticks.bi5
                                                   ^^^^ ^^ ^^ ^^
                                                   year month (0-based!) day hour (UTC)

After decompression, each tick is a 20-byte big-endian record:
``uint32 ms_since_hour, uint32 ask, uint32 bid, float32 ask_volume, float32 bid_volume``
where prices are integers in "points" (1e-5 for most pairs, 1e-3 for JPY pairs).

Please respect Dukascopy's terms of use and keep the request rate low.
"""
from __future__ import annotations

import lzma
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

URL = "https://datafeed.dukascopy.com/datafeed/{pair}/{y:04d}/{m:02d}/{d:02d}/{h:02d}h_ticks.bi5"
RECORD = np.dtype([("ms", ">u4"), ("ask", ">u4"), ("bid", ">u4"), ("ask_volume", ">f4"), ("bid_volume", ">f4")])


def point_size(pair: str) -> float:
    return 1e-3 if pair.upper().endswith("JPY") else 1e-5


def decode_bi5(raw: bytes, hour_start: datetime, point: float) -> pd.DataFrame:
    """Decode one hourly .bi5 payload into a DataFrame."""
    cols = ["ts", "ask", "bid", "ask_volume", "bid_volume"]
    if not raw:
        return pd.DataFrame(columns=cols)
    arr = np.frombuffer(lzma.decompress(raw), dtype=RECORD)
    return pd.DataFrame(
        {
            "ts": pd.Timestamp(hour_start) + pd.to_timedelta(arr["ms"].astype(np.int64), unit="ms"),
            "ask": arr["ask"] * point,
            "bid": arr["bid"] * point,
            "ask_volume": arr["ask_volume"].astype(float),
            "bid_volume": arr["bid_volume"].astype(float),
        }
    )


def encode_bi5(df: pd.DataFrame, hour_start: datetime, point: float) -> bytes:
    """Inverse of :func:`decode_bi5` (used in unit tests)."""
    rec = np.empty(len(df), dtype=RECORD)
    rec["ms"] = ((df["ts"] - pd.Timestamp(hour_start)).dt.total_seconds() * 1000).round().astype(np.uint32)
    rec["ask"] = np.round(df["ask"] / point).astype(np.uint32)
    rec["bid"] = np.round(df["bid"] / point).astype(np.uint32)
    rec["ask_volume"] = df["ask_volume"]
    rec["bid_volume"] = df["bid_volume"]
    return lzma.compress(rec.tobytes(), format=lzma.FORMAT_ALONE)


def _fetch(url: str, retries: int = 3, pause: float = 1.0) -> bytes:
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return b""  # no data for this hour (weekend / holiday)
            time.sleep(pause * (attempt + 1))
        except urllib.error.URLError:
            time.sleep(pause * (attempt + 1))
    raise RuntimeError(f"Failed to download {url}")


def download_ticks(pair: str, start: str, end: str, cache_dir: str | Path = "data/raw",
                   pause: float = 0.2) -> pd.DataFrame:
    """Download ticks for ``pair`` between ``start`` (inclusive) and ``end`` (exclusive).

    Hourly files are cached on disk so an interrupted download can resume.
    Example: ``download_ticks("EURUSD", "2025-01-06", "2025-01-11")``.
    """
    pair = pair.upper()
    cache = Path(cache_dir) / pair
    cache.mkdir(parents=True, exist_ok=True)
    point = point_size(pair)
    frames = []
    t, t_end = datetime.fromisoformat(start), datetime.fromisoformat(end)
    while t < t_end:
        f = cache / f"{t:%Y%m%d_%H}.bi5"
        if f.exists():
            raw = f.read_bytes()
        else:
            raw = _fetch(URL.format(pair=pair, y=t.year, m=t.month - 1, d=t.day, h=t.hour))
            f.write_bytes(raw)
            time.sleep(pause)
        frames.append(decode_bi5(raw, t, point))
        t += timedelta(hours=1)
    frames = [x for x in frames if len(x)]
    out = pd.concat(frames, ignore_index=True) if frames else decode_bi5(b"", t, point)
    return out


if __name__ == "__main__":  # python -m efx_signals.data.dukascopy EURUSD 2025-01-06 2025-01-11
    import sys

    pair, s, e = sys.argv[1:4]
    df = download_ticks(pair, s, e)
    Path("data").mkdir(exist_ok=True)
    df.to_parquet(f"data/{pair}_{s}_{e}.parquet")
    print(f"{len(df):,} ticks saved")
