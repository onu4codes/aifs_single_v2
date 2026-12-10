#!/usr/bin/env python

import argparse
import datetime
import gc
import logging
import pickle
import shutil
import sys
from pathlib import Path

import earthkit.data as ekd
import numpy as np
import xarray as xr
from scipy.sparse import load_npz

# Configuration
logging.basicConfig(level=logging.INFO)
ekd.config.set({"cache-policy": "user"})

# Repo root: this file is scripts/inference/run_AIFS_v2.py
REPO_ROOT = Path(__file__).resolve().parents[2]

# Allow importing get_ERA5 from its sibling folder scripts/ic_prep/
sys.path.insert(0, str(REPO_ROOT / "scripts" / "ic_prep"))

EKR_PATH = REPO_ROOT / "EKR" / "mir_16_linear"
LSM_GRIB_PATH = REPO_ROOT / "EKR" / "lsm.grib"

TFM_N320_LATLON = load_npz(
    EKR_PATH / "7f0be51c7c1f522592c7639e0d3f95bcbff8a044292aa281c1e73b842736d9bf.npz"
)
TFM_LATLON_N320 = load_npz(
    EKR_PATH / "9533e90f8433424400ab53c7fafc87ba1a04453093311c0b5bd0b35fedc1fb83.npz"
)

IC_DIR = REPO_ROOT / "IC" / "IC_state"
WAVE_IC_DIR = Path("/net/spaces/monsoon/ECMWF_WAVE_DATASET")
FCST_DIR = Path("/net/spaces/monsoon/dconnelly/aifs_single_v2")
FCST_DIR.mkdir(exist_ok=True, parents=True)

CHECKPOINT_PATH = REPO_ROOT / "checkpoints" / "aifs-single-mse-2.0.ckpt"  # relative to the working directory (REPO_ROOT)

# Lead time and bounding box for the saved output (lon in 0-360)
FORECAST_HOURS = 40 * 24
LAT_MIN, LAT_MAX = -11, 40
LON_MIN, LON_MAX = 38, 160
SAVE_FIELDS = [
    "tp", "2t", "2d", "sp", "tcw",
    "stl1", "stl2", "swvl1", "swvl2",
    "q_1000", "q_850", "q_925", "q_500",
    "t_1000", "t_850", "t_925",
    "u_50", "u_200", "u_850",
    "v_50", "v_200", "v_850",
    "z_200", "z_500", "z_850", 
]

latitudes = np.linspace(90, -90, 721)
longitudes = np.linspace(0, 359.75, 1440)


def forecast_path(date):
    return FCST_DIR / f"init_{date.strftime('%Y%m%dT%H')}.zarr"


def partial_forecast_path(date):
    return FCST_DIR / f"init_{date.strftime('%Y%m%dT%H')}_partial.zarr"


# ---------------------------------------------------------------------------
# Input state
# ---------------------------------------------------------------------------

def get_state(date):
    from get_ic_ens import get_ERA5

    fields_era5 = get_ERA5(date)
    wave_path = WAVE_IC_DIR / f"input_state_{date.strftime('%Y%m%dT%H')}.pkl"
    if not wave_path.exists():
        raise FileNotFoundError(f"Wave input state for {date} not found at {wave_path}.")
    with open(wave_path, "rb") as f:
        input_state = pickle.load(f)

    input_state["fields"].update(fields_era5)

    logging.info("Modifying input state for AIFSv2 compatibility...")
    mwd = input_state["fields"].pop("mwd")
    mwd_rad = np.deg2rad(mwd)

    input_state["fields"]["cos_mwd"] = np.cos(mwd_rad)
    input_state["fields"]["sin_mwd"] = np.sin(mwd_rad)

    logging.info("Popping unnecessary fields...")
    input_state["fields"].pop("q_10", None)
    input_state["fields"].pop("q_50", None)

    logging.info("Applying land-sea mask to soil fields...")
    mask = np.equal(ekd.from_source("file", LSM_GRIB_PATH)[0].to_numpy(flatten=True), 0)

    input_state["fields"]["sd"][:, mask] = np.nan
    input_state["fields"]["swvl1"][:, mask] = np.nan
    input_state["fields"]["swvl2"][:, mask] = np.nan

    logging.info("Input state preparation complete.")
    return input_state


def load_state(date):
    date_f = date.strftime("%Y%m%dT%H")
    logging.info(f"Loading input state for date: {date_f}")
    ic_path = IC_DIR / f"input_state_{date_f}.pkl"
    if not ic_path.exists():
        logging.info(f"Input state for {date_f} not found at {ic_path}, generating new state.")
        return get_state(date)
    with open(ic_path, "rb") as f:
        state = pickle.load(f)
    logging.info(f"Input state loaded for date: {date_f}")
    return state


# ---------------------------------------------------------------------------
# Forecast
# ---------------------------------------------------------------------------

def process_step(state, save_vars=None):
    data_vars = {}
    for field, data in state["fields"].items():
        if save_vars is None or field in save_vars:
            logging.info(f"Processing field {field} for saving")
            flat_data = data.flatten()
            values = (TFM_N320_LATLON * flat_data.reshape(-1, 1)).reshape(721, 1440)
            data_vars[field] = (["lat", "lon"], values.astype(np.float32))
        else:
            logging.debug(f"Skipping field {field} for saving")

    ds = xr.Dataset(data_vars, coords={"lat": latitudes, "lon": longitudes})

    # Clip to the bounding box here, so the global field is never kept.
    # lat is descending (90 -> -90), so slice with max first.
    ds = ds.sel(lat=slice(LAT_MAX, LAT_MIN), lon=slice(LON_MIN, LON_MAX))

    ds = ds.expand_dims("step")
    ds["step"] = [state["date"]]
    return ds


def run_forecast(checkpoint, input_state, date, forecast_hours, save_fields):
    from anemoi.inference.runners.simple import SimpleRunner

    save_path = forecast_path(date)
    partial_path = partial_forecast_path(date)

    logging.info(f"Running forecast for date: {date} with checkpoint: {checkpoint}")
    runner = SimpleRunner(checkpoint, device="cuda")

    full_ds = xr.concat(
        [
            process_step(state, save_vars=save_fields)
            for state in runner.run(input_state=input_state, lead_time=forecast_hours)
        ],
        dim="step",
    )
    full_ds = full_ds.expand_dims("time")
    full_ds["time"] = [np.datetime64(date)]
    full_ds["step"] = full_ds["step"] - full_ds["time"]

    # CF convention attributes
    full_ds["lat"].attrs["standard_name"] = "latitude"
    full_ds["lat"].attrs["units"] = "degrees_north"
    full_ds["lon"].attrs["standard_name"] = "longitude"
    full_ds["lon"].attrs["units"] = "degrees_east"
    full_ds["time"].attrs["standard_name"] = "time"

    # Write to a partial store first, then rename, so an interrupted run
    # never leaves a store that looks finished
    if partial_path.exists():
        logging.warning(f"Partial output {partial_path} already exists. Removing it.")
        shutil.rmtree(partial_path)

    logging.info(f"Saving forecast to {save_path}...")
    full_ds.to_zarr(partial_path, zarr_format=2, mode="w")
    partial_path.rename(save_path)

    del runner
    del full_ds
    gc.collect()


def run(date):
    # Skip before downloading ERA5 if this forecast is already saved
    if forecast_path(date).exists():
        logging.info(f"Forecast for {date} already exists at {forecast_path(date)}, nothing to do.")
        return

    input_state = load_state(date)
    run_forecast(CHECKPOINT_PATH, input_state, date, FORECAST_HOURS, SAVE_FIELDS)
    logging.info(f"Forecast run completed for initialization date: {date}")


# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Run one AIFS v2 deterministic forecast for an initialization date"
    )
    parser.add_argument(
        "--date", type=str, required=True,
        help="Init Date (YYYYMMDDTHH): run one forecast",
    )
    args = parser.parse_args()

    date = datetime.datetime.strptime(args.date, "%Y%m%dT%H")
    run(date)

    logging.info("Exiting inference script.")


if __name__ == "__main__":
    main()