"""
Data acquisition, quality inspection and cleaning.

Design notes
------------
* Raw downloads are cached to ``data/raw/`` as CSV. Once the cache exists the
  project reproduces without network access, and the exact bytes used to
  produce the published results can be inspected and diffed.
* Cleaning is deliberately conservative. We do not interpolate prices and we
  do not forward-fill closes: a fabricated price would silently create a
  fabricated return. Rows that cannot be trusted are dropped or flagged, and
  every action is recorded in the cleaning log.
* ``split_sample`` is the single place where the in-sample / out-of-sample
  boundary is defined. It splits chronologically, never randomly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

OHLCV = ["Open", "High", "Low", "Close", "Volume"]


# --------------------------------------------------------------------------
# Download / cache
# --------------------------------------------------------------------------
def _raw_path(ticker: str, start: str, end: str) -> Path:
    safe = ticker.replace("^", "").replace("=", "_").replace("/", "_")
    return config.RAW_DIR / f"{safe}_{start}_{end}_1d.csv"


def download_raw(
    ticker: str,
    start: str = config.START_DATE,
    end: str = config.END_DATE,
    force: bool = False,
) -> pd.DataFrame:
    """Download daily OHLCV from Yahoo Finance, caching to ``data/raw``.

    Returns the raw, *uncleaned* frame exactly as cached.
    """
    path = _raw_path(ticker, start, end)

    if path.exists() and not force:
        df = pd.read_csv(path, index_col=0, parse_dates=True)
        df.index.name = "Date"
        return df

    import yfinance as yf  # imported lazily so cached runs need no network

    df = yf.download(
        ticker,
        start=start,
        end=end,
        interval="1d",
        auto_adjust=False,
        progress=False,
    )

    if df is None or len(df) == 0:
        raise RuntimeError(
            f"No data returned for {ticker} between {start} and {end}. "
            "Check the ticker and network connectivity."
        )

    # yfinance returns a MultiIndex column frame for single tickers in
    # recent versions; flatten it to plain field names.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = "Date"
    df = df.sort_index()

    df.to_csv(path)
    return df


# --------------------------------------------------------------------------
# Quality inspection
# --------------------------------------------------------------------------
@dataclass
class QualityReport:
    """Structured description of a raw dataset, before any cleaning."""

    ticker: str
    n_rows: int
    start: pd.Timestamp
    end: pd.Timestamp
    calendar_days: int
    missing_per_column: dict
    n_duplicate_dates: int
    n_zero_volume: int
    n_nonpositive_price: int
    n_ohlc_violations: int
    n_weekend_rows: int
    largest_gap_days: int
    largest_gap_at: pd.Timestamp | None
    describe: pd.DataFrame = field(repr=False, default=None)

    def to_frame(self) -> pd.DataFrame:
        rows = {
            "Ticker": self.ticker,
            "Observations": self.n_rows,
            "First date": self.start.date(),
            "Last date": self.end.date(),
            "Calendar days spanned": self.calendar_days,
            "Approx. trading days/year": round(
                self.n_rows / (self.calendar_days / 365.25), 1
            ) if self.calendar_days else np.nan,
            "Duplicate dates": self.n_duplicate_dates,
            "Missing values (all fields)": int(sum(self.missing_per_column.values())),
            "Fields with missing values": ", ".join(
                f"{k}={v}" for k, v in self.missing_per_column.items() if v
            ) or "none",
            "Zero-volume rows": self.n_zero_volume,
            "Non-positive price rows": self.n_nonpositive_price,
            "OHLC consistency violations": self.n_ohlc_violations,
            "Weekend-dated rows": self.n_weekend_rows,
            "Largest calendar gap (days)": self.largest_gap_days,
            "Largest gap ends on": (
                self.largest_gap_at.date() if self.largest_gap_at is not None else None
            ),
        }
        return pd.DataFrame({"Value": pd.Series(rows, dtype=object)})


def inspect(df: pd.DataFrame, ticker: str) -> QualityReport:
    """Inspect a raw OHLCV frame and report everything that could bite us."""
    idx = pd.to_datetime(df.index)

    cols = [c for c in OHLCV if c in df.columns]
    price_cols = [c for c in ["Open", "High", "Low", "Close"] if c in df.columns]

    missing = {c: int(df[c].isna().sum()) for c in cols}

    n_dupes = int(idx.duplicated().sum())
    n_zero_vol = int((df["Volume"] == 0).sum()) if "Volume" in df else 0
    n_nonpos = int((df[price_cols] <= 0).any(axis=1).sum())

    viol = pd.Series(False, index=df.index)
    if set(["Open", "High", "Low", "Close"]).issubset(df.columns):
        viol = (
            (df["High"] < df["Low"])
            | (df["High"] < df["Open"])
            | (df["High"] < df["Close"])
            | (df["Low"] > df["Open"])
            | (df["Low"] > df["Close"])
        )
    n_viol = int(viol.fillna(False).sum())

    n_weekend = int((idx.dayofweek >= 5).sum())

    gaps = pd.Series(idx).diff().dt.days
    if len(gaps.dropna()):
        gi = int(gaps.idxmax())
        largest_gap = int(gaps.max())
        gap_at = idx[gi]
    else:
        largest_gap, gap_at = 0, None

    return QualityReport(
        ticker=ticker,
        n_rows=len(df),
        start=idx.min(),
        end=idx.max(),
        calendar_days=int((idx.max() - idx.min()).days),
        missing_per_column=missing,
        n_duplicate_dates=n_dupes,
        n_zero_volume=n_zero_vol,
        n_nonpositive_price=n_nonpos,
        n_ohlc_violations=n_viol,
        n_weekend_rows=n_weekend,
        largest_gap_days=largest_gap,
        largest_gap_at=gap_at,
        describe=df[cols].describe(),
    )


# --------------------------------------------------------------------------
# Cleaning
# --------------------------------------------------------------------------
def clean(df: pd.DataFrame, ticker: str) -> tuple[pd.DataFrame, list[str]]:
    """Clean a raw OHLCV frame.

    Returns ``(clean_frame, log)`` where ``log`` is a human-readable list of
    every modification made, so that the cleaning is auditable rather than
    magic.

    Policy
    ------
    * Duplicate dates      -> keep the last record for that date.
    * Missing/zero close   -> row dropped (a price cannot be invented).
    * OHLC violations      -> row dropped (cannot tell which field is wrong).
    * Zero / missing volume-> volume set to NaN, price data KEPT.
      Rationale: on an index series a zero-volume print is an exchange
      reporting artefact, not a genuine no-trade day. Dropping the row would
      break the return series; forward-filling the volume would invent
      activity. Setting it to NaN means volume-conditioned tests skip that
      day while price-based tests still use it. Days skipped this way are
      counted below.
    """
    log: list[str] = []
    out = df.copy()
    out.index = pd.to_datetime(out.index)
    out.index.name = "Date"

    n0 = len(out)

    # 1. Sort chronologically.
    if not out.index.is_monotonic_increasing:
        out = out.sort_index()
        log.append("Sorted index into chronological order.")

    # 2. Duplicate dates.
    dupes = int(out.index.duplicated().sum())
    if dupes:
        out = out[~out.index.duplicated(keep="last")]
        log.append(f"Removed {dupes} duplicate-dated row(s), keeping the last print.")
    else:
        log.append("No duplicate dates found.")

    # 3. Keep only the fields we use.
    keep = [c for c in OHLCV if c in out.columns]
    dropped_cols = [c for c in out.columns if c not in keep]
    out = out[keep]
    if dropped_cols:
        log.append(f"Dropped unused column(s): {', '.join(map(str, dropped_cols))}.")

    if "OpenInterest" not in df.columns and "Open Interest" not in df.columns:
        log.append(
            "Open interest is NOT available from this source and is therefore "
            "absent from the analysis (disclosed as a limitation)."
        )

    # 4. Rows without a usable close.
    bad_close = out["Close"].isna() | (out["Close"] <= 0)
    if bad_close.any():
        log.append(f"Dropped {int(bad_close.sum())} row(s) with missing/non-positive Close.")
        out = out[~bad_close]

    # 5. OHLC internal consistency.
    price_cols = ["Open", "High", "Low", "Close"]
    if set(price_cols).issubset(out.columns):
        viol = (
            (out["High"] < out["Low"])
            | (out["High"] < out["Open"])
            | (out["High"] < out["Close"])
            | (out["Low"] > out["Open"])
            | (out["Low"] > out["Close"])
        ).fillna(False)
        # Missing O/H/L with a valid close is tolerable; missing values are not
        # violations, so treat NaN-bearing rows separately.
        if viol.any():
            log.append(
                f"Dropped {int(viol.sum())} row(s) violating "
                "High >= max(Open, Close) >= min(Open, Close) >= Low."
            )
            out = out[~viol]

        nan_price = out[price_cols].isna().any(axis=1)
        if nan_price.any():
            log.append(f"Dropped {int(nan_price.sum())} row(s) with a missing OHLC field.")
            out = out[~nan_price]

    # 6. Weekend-dated rows (should not exist for an equity index).
    weekend = out.index.dayofweek >= 5
    if weekend.any():
        log.append(f"Dropped {int(weekend.sum())} weekend-dated row(s).")
        out = out[~weekend]

    # 7. Volume treatment.
    if "Volume" in out.columns:
        bad_vol = out["Volume"].isna() | (out["Volume"] <= 0)
        n_bad_vol = int(bad_vol.sum())
        out["Volume"] = out["Volume"].astype(float)
        out.loc[bad_vol, "Volume"] = np.nan
        log.append(
            f"Set {n_bad_vol} zero/missing volume print(s) to NaN "
            f"({n_bad_vol / max(len(out), 1):.2%} of rows); price data retained. "
            "Volume-conditioned tests exclude these days."
        )

    log.append(f"Rows: {n0} raw -> {len(out)} clean ({n0 - len(out)} removed).")
    return out, log


# --------------------------------------------------------------------------
# Processed dataset
# --------------------------------------------------------------------------
def processed_path(ticker: str) -> Path:
    safe = ticker.replace("^", "").replace("=", "_").replace("/", "_")
    return config.PROCESSED_DIR / f"{safe}_clean.csv"


def save_processed(df: pd.DataFrame, ticker: str) -> Path:
    path = processed_path(ticker)
    df.to_csv(path)
    return path


def load_processed(ticker: str) -> pd.DataFrame:
    path = processed_path(ticker)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run notebooks/01_data_collection_cleaning.ipynb "
            "(or python run_all.py) first."
        )
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df.index.name = "Date"
    return df


def get_clean_data(
    ticker: str = config.PRIMARY_TICKER,
    start: str = config.START_DATE,
    end: str = config.END_DATE,
    force: bool = False,
) -> pd.DataFrame:
    """Convenience one-liner: download (or read cache) -> clean -> return."""
    raw = download_raw(ticker, start, end, force=force)
    clean_df, _ = clean(raw, ticker)
    return clean_df


# --------------------------------------------------------------------------
# Chronological split
# --------------------------------------------------------------------------
def split_index(df: pd.DataFrame, is_fraction: float = config.IS_FRACTION) -> pd.Timestamp:
    """Return the last date belonging to the in-sample block."""
    n_is = int(round(len(df) * is_fraction))
    n_is = max(1, min(n_is, len(df) - 1))
    return df.index[n_is - 1]


def split_sample(
    df: pd.DataFrame, is_fraction: float = config.IS_FRACTION
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a frame chronologically into (in-sample, out-of-sample).

    The out-of-sample block is the most recent ``1 - is_fraction`` of ROWS
    (trading days, not calendar days). The data is never shuffled.
    """
    cut = split_index(df, is_fraction)
    in_sample = df.loc[:cut]
    out_sample = df.loc[df.index > cut]
    return in_sample, out_sample


def describe_split(df: pd.DataFrame, is_fraction: float = config.IS_FRACTION) -> pd.DataFrame:
    ins, oos = split_sample(df, is_fraction)
    return pd.DataFrame(
        {
            "Block": ["In-sample (research)", "Out-of-sample (held out)"],
            "Start": [ins.index.min().date(), oos.index.min().date()],
            "End": [ins.index.max().date(), oos.index.max().date()],
            "Trading days": [len(ins), len(oos)],
            "Years": [
                round(len(ins) / config.TRADING_DAYS_PER_YEAR, 2),
                round(len(oos) / config.TRADING_DAYS_PER_YEAR, 2),
            ],
            "Share": [
                f"{len(ins) / len(df):.1%}",
                f"{len(oos) / len(df):.1%}",
            ],
        }
    )
