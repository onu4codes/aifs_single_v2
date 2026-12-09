#!/usr/bin/env python

import datetime
import logging
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import xarray as xr
from scipy.sparse import load_npz

# Repo root: this file is scripts/ic_prep/get_ic_ens.py
REPO_ROOT = Path(__file__).resolve().parents[2]

ERA5_PATH = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
EKR_PATH = REPO_ROOT / "EKR" / "mir_16_linear"
TFM_FILE = "9533e90f8433424400ab53c7fafc87ba1a04453093311c0b5bd0b35fedc1fb83.npz"

SFC_VARS = {
    "10m_u_component_of_wind": "10u",
    "10m_v_component_of_wind": "10v",
    "2m_dewpoint_temperature": "2d",
    "2m_temperature": "2t",
    "mean_sea_level_pressure": "msl",
    "skin_temperature": "skt",
    "surface_pressure": "sp",
    "total_column_water": "tcw",
    "land_sea_mask": "lsm",
    "geopotential_at_surface": "z",
    "slope_of_sub_gridscale_orography": "slor",
    "standard_deviation_of_orography": "sdor",
    "soil_temperature_level_1": "stl1",
    "soil_temperature_level_2": "stl2",
    "volumetric_soil_water_layer_1": "swvl1",
    "volumetric_soil_water_layer_2": "swvl2",
    "snow_depth": "sd",
}
PL_VARS = {
    "geopotential": "z",
    "temperature": "t",
    "u_component_of_wind": "u",
    "v_component_of_wind": "v",
    "specific_humidity": "q",
}

LEVELS = [1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50, 10]


@lru_cache(maxsize=1)
def _era5_store():
    """Open the ERA5 Zarr store on first use, not at import time."""
    logging.info("Opening ERA5 store...")
    return xr.open_zarr(ERA5_PATH, chunks=None, storage_options={"token": "anon"})


@lru_cache(maxsize=1)
def _tfm_latlon_n320():
    """Load the regridding matrix on first use, not at import time."""
    return load_npz(EKR_PATH / TFM_FILE)


def get_ERA5(init_date: datetime.datetime) -> dict:
    """Fetches ERA5 data for a given initialization date and prepares the input state for model inference.
    Args:
        init_date (datetime): The initialization date for which to fetch the ERA5 data.
    Returns:
        dict: A dictionary containing the ERA5 fields on the N320 grid.
    """
    full_era5 = _era5_store()
    tfm = _tfm_latlon_n320()

    # AIFS requires data from 6 hours before the initialization date
    init_date_minus_6 = init_date - datetime.timedelta(hours=6)

    logging.info("Getting pressure level data...")
    pl_ds = (
        full_era5[list(PL_VARS.keys())]
        .sel(time=[init_date_minus_6, init_date], level=LEVELS)
        .compute()
        .rename(PL_VARS)
    )

    logging.info("Getting surface level data...")
    sfc_ds = (
        full_era5[list(SFC_VARS.keys())]
        .sel(time=[init_date_minus_6, init_date])
        .compute()
        .rename(SFC_VARS)
    )

    # AIFS model expects data on a N320 grid,
    # so we need to regrid the ERA5 data
    logging.info("Processing surface level data...")
    fields_sfc = defaultdict(list)
    for date in sfc_ds.time:
        sfc_ds_date = sfc_ds.sel(time=date)
        for param in SFC_VARS.values():
            values = sfc_ds_date[param].to_numpy().flatten()
            values = tfm * values
            fields_sfc[param].append(values)

    for param, values in fields_sfc.items():
        fields_sfc[param] = np.stack(values)

    logging.info("Processing pressure level data...")
    fields_pl = defaultdict(list)
    for date in pl_ds.time:
        pl_ds_date = pl_ds.sel(time=date)
        for param in PL_VARS.values():
            for level in LEVELS:
                values = pl_ds_date[param].sel(level=level).to_numpy().flatten()
                values = tfm * values
                fields_pl[f"{param}_{level}"].append(values)

    for param, values in fields_pl.items():
        fields_pl[param] = np.stack(values)

    logging.info("Making input state...")
    # Combine the surface and pressure level fields into a single dictionary
    # This dictionary will be used as the input state for the model
    fields = {}
    fields.update(fields_sfc)
    fields.update(fields_pl)

    return fields