"""Recompute Kepler transit features from the local light-curve CSVs.

The previous table stored ``snr = bls_depth / rms`` and a three-point
duration grid. This script replaces that with a real BLS detection
statistic, a finer duration grid, and the shape measurements the
experiments need.

Choices that affect the result:

- Input files live in ``data/`` and already contain PDCSAP flux. Quality
  flag 0 is kept.
- Short-cadence stars are binned to the Kepler long cadence (29.4 min).
  Their time span is still about one quarter, so the extra points were
  a sampling difference, not a longer baseline.
- Only upward outliers are removed before BLS. Downward dips are the
  transit and are kept.
- Detrending is a long Savitzky-Golay window, then a second pass that
  ignores the in-transit cadences so the filter does not eat the dip.
- ``bls_snr`` is the astropy BLS signal-to-noise of the depth (it
  accounts for the number of in-transit points). ``bls_sde`` is that
  peak measured against the rest of the periodogram.
- Overlapping false-positive flags are not a partition. ``fp_primary``
  assigns each false positive to one class with priority
  ss > co > ec > nt. The four binary columns are also kept.
"""

from __future__ import annotations

import argparse
import time
import traceback
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
from astropy.time import Time
from astropy.timeseries import BoxLeastSquares
from scipy.stats import kurtosis, skew

import lightkurve as lk

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_TABLE = ROOT / "features_v2.csv"
KOI_TABLE = ROOT / "data" / "koi_cumulative.csv"
FOLDED_DIR = ROOT / "data" / "folded"
FAIL_LOG = ROOT / "data" / "failed_kics.txt"

LONG_CADENCE_DAYS = 29.4244 / (60 * 24)
MIN_PERIOD = 0.5
MAX_PERIOD_CAP = 40.0
LABEL_FROM_PREFIX = {"fp": 0, "confirmed": 1, "easy": 2}
DURATIONS = np.array(
    [0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.15, 0.18, 0.22, 0.28, 0.35, 0.42]
)
FREQUENCY_FACTOR = 6.0
OVERSAMPLE = 5
FLATTEN_WINDOW = 301
GLOBAL_BINS = 128
LOCAL_BINS = 64

KOI_QUERY = (
    "select kepid,kepoi_name,koi_disposition,koi_period,koi_depth,"
    "koi_duration,koi_model_snr,koi_fpflag_nt,koi_fpflag_ss,"
    "koi_fpflag_co,koi_fpflag_ec from cumulative"
)
KOI_URL = (
    "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query="
    + quote(KOI_QUERY)
    + "&format=csv"
)

MODEL_FEATURES = [
    "rms",
    "mad",
    "skew",
    "kurt",
    "outlier_frac",
    "bls_period",
    "bls_duration",
    "bls_depth",
    "log10_bls_depth",
    "bls_snr",
    "log10_bls_snr",
    "bls_sde",
    "odd_even_depth_diff",
    "secondary_depth",
    "uv_shape_ratio",
    "n_transits",
]

COLUMNS = [
    "file",
    "kic",
    "label",
    "n_points_raw",
    "n_points_used",
    "baseline_days",
    *MODEL_FEATURES,
    "bls_loglike",
    "fpflag_ss",
    "fpflag_co",
    "fpflag_ec",
    "fpflag_nt",
    "fp_primary",
    "koi_n",
]


def _scalar(value) -> float:
    array = np.asarray(value, dtype=float)
    return float(array.reshape(-1)[0])


def load_sample(data_dir: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(data_dir.glob("*.csv")):
        prefix = path.name.split("_", 1)[0]
        if prefix not in LABEL_FROM_PREFIX:
            continue
        kic = int(path.stem.split("_", 1)[1])
        rows.append({"file": path.name, "kic": kic, "label": LABEL_FROM_PREFIX[prefix]})
    if not rows:
        raise FileNotFoundError(f"No light-curve CSVs in {data_dir}")
    return pd.DataFrame(rows)


def download_koi_table(path: Path) -> pd.DataFrame:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.stat().st_size < 1000:
        urlretrieve(KOI_URL, path)
    koi = pd.read_csv(path, comment="#")
    koi = koi.dropna(subset=["kepid"]).copy()
    koi["kepid"] = koi["kepid"].astype(int)
    for col in ("koi_fpflag_ss", "koi_fpflag_co", "koi_fpflag_ec", "koi_fpflag_nt"):
        koi[col] = pd.to_numeric(koi[col], errors="coerce").fillna(0).astype(int)
    return koi


def fp_lookup(koi: pd.DataFrame) -> pd.DataFrame:
    """One row per KIC. Flags are the OR of every false-positive KOI."""
    fp = koi[koi["koi_disposition"] == "FALSE POSITIVE"]
    if fp.empty:
        return pd.DataFrame(columns=["kepid", "fpflag_ss", "fpflag_co", "fpflag_ec", "fpflag_nt", "koi_n"])
    grouped = fp.groupby("kepid", as_index=False).agg(
        fpflag_ss=("koi_fpflag_ss", "max"),
        fpflag_co=("koi_fpflag_co", "max"),
        fpflag_ec=("koi_fpflag_ec", "max"),
        fpflag_nt=("koi_fpflag_nt", "max"),
        koi_n=("kepoi_name", "nunique"),
    )
    return grouped


def primary_flag(row) -> str:
    for name in ("ss", "co", "ec", "nt"):
        if int(row[f"fpflag_{name}"]) == 1:
            return name
    return "none"


def bin_to_long_cadence(time_days, flux, flux_err):
    """Collapse short-cadence runs onto the 29.4-minute long cadence."""
    if len(time_days) < 3:
        return time_days, flux, flux_err
    dt = float(np.median(np.diff(time_days)))
    if dt >= 0.5 * LONG_CADENCE_DAYS:
        return time_days, flux, flux_err
    index = np.floor((time_days - time_days[0]) / LONG_CADENCE_DAYS).astype(np.int64)
    frame = pd.DataFrame({"i": index, "t": time_days, "y": flux, "e": flux_err})
    grouped = frame.groupby("i", sort=True)
    count = grouped["y"].count().to_numpy()
    return (
        grouped["t"].mean().to_numpy(),
        grouped["y"].median().to_numpy(),
        grouped["e"].median().to_numpy() / np.sqrt(count),
    )


def load_star_arrays(path: Path):
    frame = pd.read_csv(path, usecols=["time", "flux", "flux_err", "quality"])
    time_days = pd.to_numeric(frame["time"], errors="coerce").to_numpy(dtype=float)
    flux = pd.to_numeric(frame["flux"], errors="coerce").to_numpy(dtype=float)
    flux_err = pd.to_numeric(frame["flux_err"], errors="coerce").to_numpy(dtype=float)
    quality = pd.to_numeric(frame["quality"], errors="coerce").to_numpy(dtype=float)
    n_raw = int(np.isfinite(flux).sum())
    good = (quality == 0) & np.isfinite(time_days) & np.isfinite(flux) & (flux > 0)
    if good.sum() < 200:
        good = np.isfinite(time_days) & np.isfinite(flux) & (flux > 0)
    time_days, flux, flux_err = time_days[good], flux[good], flux_err[good]
    order = np.argsort(time_days)
    time_days, flux, flux_err = time_days[order], flux[order], flux_err[order]
    positive_err = np.isfinite(flux_err) & (flux_err > 0)
    fill = float(np.median(flux_err[positive_err])) if positive_err.any() else float(np.std(flux))
    flux_err = np.where(positive_err, flux_err, fill)
    time_days, flux, flux_err = bin_to_long_cadence(time_days, flux, flux_err)
    median = float(np.median(flux))
    flux = flux / median
    flux_err = flux_err / median
    center = np.median(flux)
    mad = np.median(np.abs(flux - center))
    sigma = 1.4826 * mad if mad > 0 else float(np.std(flux))
    outlier_frac = float(np.mean(np.abs(flux - center) > 5 * sigma)) if sigma > 0 else 0.0
    # Cosmic rays are upward. A downward clip would delete the transit.
    keep = flux < (center + 8 * sigma)
    return time_days[keep], flux[keep], flux_err[keep], n_raw, outlier_frac


def as_lightcurve(time_days, flux, flux_err):
    return lk.LightCurve(
        time=Time(time_days, format="bkjd", scale="tdb"),
        flux=flux,
        flux_err=flux_err,
    )


def flatten_lc(lc, transit_mask=None):
    window = FLATTEN_WINDOW
    if window % 2 == 0:
        window += 1
    window = min(window, len(lc) // 2 * 2 - 1)
    if window < 31:
        return lc
    try:
        return lc.flatten(
            window_length=window,
            polyorder=2,
            niters=1,
            sigma=8,
            break_tolerance=5,
            mask=transit_mask,
        )
    except Exception:
        return lc


def run_bls(time_days: np.ndarray, flux: np.ndarray, flux_err: np.ndarray):
    baseline = float(time_days.max() - time_days.min())
    maximum_period = min(MAX_PERIOD_CAP, 0.45 * baseline)
    if maximum_period <= MIN_PERIOD + 0.2:
        maximum_period = min(MAX_PERIOD_CAP, max(baseline * 0.8, MIN_PERIOD + 0.5))
    durations = DURATIONS[DURATIONS < 0.4 * maximum_period]
    if len(durations) < 3:
        durations = np.array([0.05, 0.1, 0.2])
    # Photon errors make short-cadence stars look hugely significant.
    # Use the robust scatter so the SNR includes stellar variability.
    robust = 1.4826 * np.median(np.abs(flux - np.median(flux)))
    robust = max(float(robust), 1e-5)
    bls = BoxLeastSquares(time_days, flux, dy=np.full_like(flux, robust))
    pg = bls.autopower(
        durations,
        objective="snr",
        minimum_period=MIN_PERIOD,
        maximum_period=maximum_period,
        minimum_n_transit=2,
        frequency_factor=FREQUENCY_FACTOR,
        oversample=OVERSAMPLE,
    )
    power = np.asarray(pg["power"], dtype=float)
    period = np.asarray(pg["period"], dtype=float)
    duration_at = np.asarray(pg["duration"], dtype=float)
    # A box longer than ~15% of the period is a variability fit, not a transit.
    plausible = np.isfinite(power) & (duration_at <= np.minimum(0.15 * period, 0.45))
    search = np.where(plausible, power, -np.inf) if np.any(plausible) else power
    best = int(np.nanargmax(search))
    if not np.isfinite(search[best]):
        best = int(np.nanargmax(power))
    best_period = float(period[best])
    best_duration = float(duration_at[best])
    best_t0 = float(np.asarray(pg["transit_time"], dtype=float)[best])
    best_depth = float(np.asarray(pg["depth"], dtype=float)[best])
    best_snr = float(power[best])
    best_loglike = float(np.asarray(pg["log_likelihood"], dtype=float)[best])

    away = (np.abs(period - best_period) / best_period > 0.02) & np.isfinite(power)
    noise = power[away] if np.count_nonzero(away) >= 30 else power[np.isfinite(power)]
    med = np.median(noise)
    mad = np.median(np.abs(noise - med))
    sde = (best_snr - med) / (1.4826 * mad) if mad > 0 else np.nan
    return {
        "bls": bls,
        "period": best_period,
        "duration": best_duration,
        "t0": best_t0,
        "depth": best_depth,
        "snr": best_snr,
        "sde": float(sde),
        "loglike": best_loglike,
    }


def transit_mask(time_days, period, duration, t0, pad=1.5) -> np.ndarray:
    half = 0.5 * pad * duration
    phase = np.abs((time_days - t0 + 0.5 * period) % period - 0.5 * period)
    return phase < half


def shape_features(bls: BoxLeastSquares, time_days, flux, period, duration, t0) -> dict:
    empty = {
        "odd_even_depth_diff": np.nan,
        "secondary_depth": np.nan,
        "uv_shape_ratio": np.nan,
        "n_transits": 0,
    }
    try:
        stats = bls.compute_stats(period, duration, t0)
    except Exception:
        return empty
    depth = _scalar(stats["depth"][0])
    odd = _scalar(stats["depth_odd"][0])
    even = _scalar(stats["depth_even"][0])
    secondary = _scalar(stats["depth_phased"][0])
    counts = np.asarray(stats["per_transit_count"])
    return {
        "odd_even_depth_diff": abs(odd - even),
        "secondary_depth": secondary,
        "uv_shape_ratio": uv_shape_ratio(time_days, flux, period, duration, t0, depth),
        "n_transits": int(np.sum(counts > 0)),
    }


def uv_shape_ratio(time_days, flux, period, duration, t0, depth) -> float:
    """Chi-square of a V model divided by chi-square of a box.

    Values above 1 mean the flat-bottomed box fits better (planet-like U).
    Values below 1 mean the triangle fits better (eclipsing-binary V).
    """
    if not np.isfinite(duration) or duration <= 0:
        return np.nan
    phase = (time_days - t0 + 0.5 * period) % period - 0.5 * period
    half = 0.5 * duration
    window = np.abs(phase) < 2.5 * half
    if np.count_nonzero(window) < 20:
        return np.nan
    inside = window & (np.abs(phase) < half)
    if np.count_nonzero(inside) < 8:
        return np.nan
    continuum = np.median(flux[window & ~inside])
    dip = continuum - flux[inside]
    x = phase[inside] / half
    box = np.ones_like(x)
    triangle = 1.0 - np.abs(x)

    def chi2(shape):
        denom = np.dot(shape, shape)
        if denom <= 0:
            return np.nan
        scale = np.dot(shape, dip) / denom
        resid = dip - scale * shape
        return float(np.mean(resid**2))

    box_chi = chi2(box)
    vee_chi = chi2(triangle)
    if not np.isfinite(box_chi) or box_chi <= 0 or not np.isfinite(vee_chi):
        return np.nan
    if not np.isfinite(depth):
        return vee_chi / box_chi
    return vee_chi / box_chi


def folded_views(time_days, flux, period, duration, t0):
    phase = (time_days - t0 + 0.5 * period) % period / period - 0.5
    global_view = _bin_median(phase, flux, GLOBAL_BINS, -0.5, 0.5)
    if np.isfinite(duration) and duration > 0:
        local_phase = ((time_days - t0 + 0.5 * period) % period - 0.5 * period) / duration
        local_view = _bin_median(local_phase, flux, LOCAL_BINS, -2.0, 2.0)
    else:
        local_view = np.full(LOCAL_BINS, np.nan)
    return global_view, local_view


def _bin_median(coord, flux, n_bins, left, right):
    edges = np.linspace(left, right, n_bins + 1)
    index = np.digitize(coord, edges) - 1
    out = np.full(n_bins, np.nan)
    valid = (index >= 0) & (index < n_bins) & np.isfinite(flux)
    for i in range(n_bins):
        chosen = flux[valid & (index == i)]
        if chosen.size:
            out[i] = np.median(chosen)
    good = np.isfinite(out)
    if good.sum() >= 4 and not np.all(good):
        x = np.arange(n_bins)
        out[~good] = np.interp(x[~good], x[good], out[good])
    return out


def time_series_features(flux: np.ndarray) -> dict:
    centered = flux - np.median(flux)
    mad = np.median(np.abs(centered))
    return {
        "rms": float(np.sqrt(np.mean(centered**2))),
        "mad": float(mad),
        "skew": float(skew(flux, bias=False)),
        "kurt": float(kurtosis(flux, fisher=True, bias=False)),
    }


def process_star(kic: int, file_name: str, label: int, flags: pd.Series) -> dict:
    time_in, flux_in, err_in, n_raw, outlier_frac = load_star_arrays(DATA_DIR / file_name)
    if len(flux_in) < 200:
        raise RuntimeError(f"KIC {kic} has only {len(flux_in)} points after cleaning")
    lc = as_lightcurve(time_in, flux_in, err_in)

    flat = flatten_lc(lc)
    time_days = np.asarray(flat.time.value, dtype=float)
    flux = np.asarray(flat.flux.value, dtype=float)
    flux_err = np.asarray(flat.flux_err.value, dtype=float)
    finite = np.isfinite(time_days) & np.isfinite(flux) & np.isfinite(flux_err) & (flux_err > 0)
    time_days, flux, flux_err = time_days[finite], flux[finite], flux_err[finite]

    first = run_bls(time_days, flux, flux_err)
    mask = transit_mask(time_days, first["period"], first["duration"], first["t0"])
    # flatten_lc expects a mask aligned with the light curve it receives.
    # ``flat`` may have dropped nothing, so rebuild from the cleaned curve
    # when the boolean mask still matches; otherwise keep the first pass.
    if mask.shape[0] == len(lc):
        flat2 = flatten_lc(lc, transit_mask=mask)
        time_days = np.asarray(flat2.time.value, dtype=float)
        flux = np.asarray(flat2.flux.value, dtype=float)
        flux_err = np.asarray(flat2.flux_err.value, dtype=float)
        finite = np.isfinite(time_days) & np.isfinite(flux) & np.isfinite(flux_err) & (flux_err > 0)
        time_days, flux, flux_err = time_days[finite], flux[finite], flux_err[finite]
        best = run_bls(time_days, flux, flux_err)
    else:
        best = first

    shapes = shape_features(
        best["bls"], time_days, flux, best["period"], best["duration"], best["t0"]
    )
    global_view, local_view = folded_views(
        time_days, flux, best["period"], best["duration"], best["t0"]
    )
    FOLDED_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        FOLDED_DIR / f"{kic}.npz",
        global_view=global_view,
        local_view=local_view,
        period=best["period"],
        duration=best["duration"],
        t0=best["t0"],
    )

    depth = best["depth"]
    snr = best["snr"]
    row = {
        "file": file_name,
        "kic": kic,
        "label": int(label),
        "n_points_raw": int(n_raw),
        "n_points_used": int(len(flux)),
        "baseline_days": float(time_days.max() - time_days.min()),
        **time_series_features(flux),
        "outlier_frac": outlier_frac,
        "bls_period": best["period"],
        "bls_duration": best["duration"],
        "bls_depth": depth,
        "log10_bls_depth": float(np.log10(depth)) if depth > 0 else np.nan,
        "bls_snr": snr,
        "log10_bls_snr": float(np.log10(snr)) if snr > 0 else np.nan,
        "bls_sde": best["sde"],
        "bls_loglike": best["loglike"],
        **shapes,
        "fpflag_ss": int(flags.get("fpflag_ss", 0)),
        "fpflag_co": int(flags.get("fpflag_co", 0)),
        "fpflag_ec": int(flags.get("fpflag_ec", 0)),
        "fpflag_nt": int(flags.get("fpflag_nt", 0)),
        "fp_primary": flags.get("fp_primary", "none"),
        "koi_n": int(flags.get("koi_n", 0)),
    }
    return row


def done_kics(path: Path) -> set[int]:
    if not path.exists():
        return set()
    done = pd.read_csv(path, usecols=["kic"])
    return set(done["kic"].astype(int))


def append_row(path: Path, row: dict) -> None:
    frame = pd.DataFrame([row], columns=COLUMNS)
    frame.to_csv(path, mode="a", header=not path.exists(), index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Recompute transit features from local CSVs")
    parser.add_argument("--limit", type=int, default=0, help="Process at most this many stars")
    parser.add_argument("--kics", type=str, default="", help="Comma-separated KIC list")
    args = parser.parse_args()

    sample = load_sample(DATA_DIR)
    try:
        koi = download_koi_table(KOI_TABLE)
    except Exception as exc:
        print(f"KOI table not available, flags left empty: {exc}", flush=True)
        koi = pd.DataFrame(columns=["kepid", "koi_disposition", "kepoi_name"])
    flags = fp_lookup(koi)
    flag_map = flags.set_index("kepid").to_dict(orient="index")

    if args.kics:
        wanted = {int(item) for item in args.kics.split(",") if item}
        sample = sample[sample["kic"].isin(wanted)]
    finished = done_kics(OUT_TABLE)
    pending = sample[~sample["kic"].isin(finished)]
    if args.limit:
        pending = pending.head(args.limit)

    FAIL_LOG.parent.mkdir(parents=True, exist_ok=True)
    print(f"pending {len(pending)} stars, already done {len(finished)}", flush=True)

    for n, rec in enumerate(pending.itertuples(index=False), start=1):
        info = flag_map.get(int(rec.kic), {})
        info = {
            "fpflag_ss": int(info.get("fpflag_ss", 0)),
            "fpflag_co": int(info.get("fpflag_co", 0)),
            "fpflag_ec": int(info.get("fpflag_ec", 0)),
            "fpflag_nt": int(info.get("fpflag_nt", 0)),
            "koi_n": int(info.get("koi_n", 0)),
        }
        info["fp_primary"] = primary_flag(info) if rec.label == 0 else "none"
        if rec.label != 0:
            info["koi_n"] = int(info["koi_n"])
        started = time.time()
        try:
            row = process_star(int(rec.kic), rec.file, int(rec.label), info)
            append_row(OUT_TABLE, row)
            print(
                f"[{n}/{len(pending)}] KIC {rec.kic} label {rec.label} "
                f"snr {row['bls_snr']:.2f} sde {row['bls_sde']:.2f} "
                f"P {row['bls_period']:.3f} d  {time.time() - started:.1f}s",
                flush=True,
            )
        except Exception as exc:
            print(f"[{n}/{len(pending)}] KIC {rec.kic} FAILED {exc}", flush=True)
            with FAIL_LOG.open("a", encoding="utf-8") as handle:
                handle.write(f"{rec.kic}\t{exc}\n")
                handle.write(traceback.format_exc() + "\n")


if __name__ == "__main__":
    main()
