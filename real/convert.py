"""Rewrite optionsDX files in the layout read by the authors' code.

Usage: convert.py <folder of archives> <output folder> <years>
"""

import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

MARKS = np.r_[0.4:0.8:9j, 0.82:0.9:5j, 0.91:1.1:39j, 1.12:1.2:5j, 1.25:1.6:8j]


def read_month(path):
    """Clean quotes of one month. A bid equal to the ask with no buyer is set to zero."""
    d = pd.read_csv(path, skipinitialspace=True, low_memory=False)
    d.columns = [c.strip().strip("[]") for c in d.columns]

    def num(c):
        return pd.to_numeric(d[c], errors="coerce")

    base = pd.DataFrame(
        {
            "date": pd.to_datetime(d.QUOTE_DATE),
            "exdate": pd.to_datetime(d.EXPIRE_DATE),
            "strike": num("STRIKE"),
            "spot": num("UNDERLYING_LAST"),
        }
    )
    sides = []
    for k in "CP":
        sides.append(
            base.assign(
                cp_flag=k,
                best_bid=num(k + "_BID"),
                best_offer=num(k + "_ASK"),
                delta=num(k + "_DELTA"),
                vega=num(k + "_VEGA"),
                impl_volatility=num(k + "_IV"),
                volume=num(k + "_VOLUME").fillna(0),
                empty=d[k + "_SIZE"].astype(str).str.split("x").str[0].str.strip().eq("0"),
            )
        )
    o = pd.concat(sides, ignore_index=True)
    o.loc[o.pop("empty") & (o.best_bid == o.best_offer), "best_bid"] = 0.0
    o["days_to_exp"] = (o.exdate - o.date).dt.days
    o = o[(o.days_to_exp > 0) & (o.best_offer >= o.best_bid) & (o.best_bid >= 0)]
    o = o.drop_duplicates(["date", "exdate", "strike", "cp_flag"])
    open_days = pd.to_datetime(pd.read_csv(Path(__file__).with_name("trading_days.csv")).date)
    return implied(o[o.date.isin(open_days) | (o.date > open_days.max())].copy())


def carry(o):
    """Net carry of each expiry from put-call parity near the money."""
    mid = (o.best_bid + o.best_offer) / 2
    near = o.assign(mid=mid)[((o.strike / o.spot - 1).abs() < 0.05) & (o.best_bid > 0)]
    keys = ["date", "exdate", "days_to_exp", "spot", "strike"]
    pair = near.pivot_table(index=keys, columns="cp_flag", values="mid").dropna().reset_index()
    tau = pair.days_to_exp / 365
    forward = pair.strike + pair.C - pair.P
    pair["b"] = np.log(forward / pair.spot) / tau
    return pair.groupby(["date", "exdate"]).b.median()


def implied(o):
    """Volatility, delta and vega from mid quotes. The publisher's ignore the forward."""
    o = o.join(carry(o), on=["date", "exdate"])
    o["b"] = o.b.fillna(0)
    tau, call = o.days_to_exp.to_numpy() / 365, (o.cp_flag == "C").to_numpy()
    s, k, b = o.spot.to_numpy(), o.strike.to_numpy(), o.b.to_numpy()
    disc, mid = np.exp(-b * tau), ((o.best_bid + o.best_offer) / 2).to_numpy()
    otm_call = s > k * disc
    put_like = mid - np.where(call, s - k * disc, 0)
    call_like = mid - np.where(call, 0, k * disc - s)
    price = np.where(otm_call, put_like, call_like)
    low, high = np.full(len(o), 1e-3), np.full(len(o), 5.0)

    def d1(vol):
        return (np.log(s / k) + (b + vol**2 / 2) * tau) / (vol * np.sqrt(tau))

    def value(vol):
        x = d1(vol)
        y = x - vol * np.sqrt(tau)
        return np.where(
            otm_call, k * disc * ndtr(-y) - s * ndtr(-x), s * ndtr(x) - k * disc * ndtr(y)
        )

    for _ in range(45):
        vol = (low + high) / 2
        below = value(vol) < price
        low, high = np.where(below, vol, low), np.where(below, high, vol)
    vol = (low + high) / 2
    x = d1(vol)
    o["impl_volatility"] = np.where((price > 0) & (vol > 2e-3) & (vol < 4.9), vol, np.nan)
    o["delta"] = ndtr(x) - np.where(call, 0, 1)
    o["vega"] = s * np.sqrt(tau) * np.exp(-(x**2) / 2) / np.sqrt(2 * np.pi)
    return o.drop(columns="b")


def marks(o):
    """Volatility of each listed expiry on a moneyness grid, from out-of-the-money quotes.

    Calls and puts share it by parity. It is flat beyond the last quoted strike.
    """
    m = o.strike / o.spot
    otm = np.where(o.cp_flag == "C", m >= 1, m < 1)
    o = o.assign(m=m)[otm & (o.days_to_exp <= 100) & (o.best_bid > 0) & o.impl_volatility.notna()]
    rows = []
    for (date, days), g in o.sort_values("m").groupby(["date", "days_to_exp"]):
        g = g.drop_duplicates("m")
        if len(g) < 10 or g.m.iloc[0] > 0.98 or g.m.iloc[-1] < 1.005:
            continue
        day = pd.DataFrame(
            {
                "date": date,
                "days": days,
                "delta": 0,
                "impl_strike": MARKS * g.spot.iloc[0],
                "impl_volatility": np.interp(MARKS, g.m, g.impl_volatility),
            }
        )
        rows += [day.assign(cp_flag="C"), day.assign(cp_flag="P")]
    return pd.concat(rows, ignore_index=True)


def month(path):
    """Quotes and marks of one month."""
    o = read_month(path)
    return o, marks(o)


def convert(year, folder, root):
    """Write quotes, index closes and marks of one year."""
    out = folder / "txt" / str(year)
    out.mkdir(parents=True, exist_ok=True)
    archives = [] if any(out.rglob("*.txt")) else sorted(folder.glob(f"spx_eod_{year}*.7z"))
    for archive in archives:
        subprocess.run(["bsdtar", "-xf", str(archive), "-C", str(out)], check=True)
    files = {f.name: f for f in out.rglob("*.txt") if not f.name.startswith("._")}
    files = [files[k] for k in sorted(files)]
    print(year, len(files), "months", flush=True)
    with ProcessPoolExecutor(4) as pool:
        parts = list(pool.map(month, files))
    o = pd.concat([p[0] for p in parts], ignore_index=True)
    o["ttm"], o["moneyness"] = o.days_to_exp / 365, o.strike / o.spot
    o["mid_price"], o["half_spread"] = (
        (o.best_bid + o.best_offer) / 2,
        (o.best_offer - o.best_bid) / 2,
    )
    o["bid_ask_spread"], o["strike_price"], o["open_interest"] = (
        2 * o.half_spread,
        1000 * o.strike,
        np.nan,
    )
    o["optionid"] = o.cp_flag + o.exdate.dt.strftime("%Y%m%d") + "_" + o.strike.astype(str)
    o["symbol"] = o.optionid
    for name in ("raw_options", "underlying", "vol_surface_delta_grid"):
        (root / name).mkdir(parents=True, exist_ok=True)
    gz = {"index": False, "compression": {"method": "gzip", "compresslevel": 1}}
    o[o.volume > 0].to_csv(root / "raw_options" / f"spx_options_{year}.csv.gz", **gz)
    close = o.groupby("date").spot.median().rename("close").reset_index()
    close["return"] = close.close.pct_change()
    close.to_csv(root / "underlying" / f"spx_secprd_{year}.csv.gz", **gz)
    pd.concat([p[1] for p in parts]).to_csv(
        root / "vol_surface_delta_grid" / f"spx_vsurfd_{year}.csv.gz", **gz
    )
    print(year, len(close), "days", int((o.volume > 0).sum()), "traded quotes", flush=True)


if __name__ == "__main__":
    for y in sys.argv[3:]:
        convert(int(y), Path(sys.argv[1]), Path(sys.argv[2]))
