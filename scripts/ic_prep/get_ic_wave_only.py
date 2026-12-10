#!/usr/bin/env python

import datetime
import logging
import pickle
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import earthkit.data as ekd
import numpy as np
from ecmwfapi import ECMWFDataServer
from scipy.sparse import load_npz

# Repo root, derived from this file's location (scripts/ic_prep/get_ic_wave_only.py
# -> repo root is two levels up). This makes all paths below work regardless of
# the current working directory the script is launched from.
REPO_ROOT = Path(__file__).resolve().parents[2]

# Allow importing submit_job.py from its sibling folder scripts/job_submission/
sys.path.insert(0, str(REPO_ROOT / "scripts" / "job_submission"))
from submit_job import submit

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)

EKR_PATH = REPO_ROOT / "EKR" / "mir_16_linear"
TFM_LATLON_N320 = load_npz(
    EKR_PATH / "9533e90f8433424400ab53c7fafc87ba1a04453093311c0b5bd0b35fedc1fb83.npz"
)

IC_DIR = Path("/net/spaces/monsoon/ECMWF_WAVE_DATASET")
IC_DIR.mkdir(exist_ok=True, parents=True)

PARAM_WAVE = [
    "wmb",
    "h1012",
    "h1214",
    "h1417",
    "h1721",
    "h2125",
    "h2530",
    "mwd",
    "cdww",
    "mwp",
    "swh",
]

EXP_VERS = {
    tuple(range(1980, 1990)): "ix7j",
    tuple(range(1990, 2000)): "ildl",
    tuple(range(2000, 2019)): "ik27",
    tuple(range(2019, 2024)): "ijxo",
    tuple(range(2024, 2026)): "iocj",
    tuple(range(2026, 2027)): "j5rf",
}


MONTHS = [5, 6, 7, 8]  # May, June, July, August
WEEKDAYS = [0, 3]      # Monday = 0, Thursday = 3


def get_expver(year):
    for year_range, expver in EXP_VERS.items():
        if year in year_range:
            return expver
    raise ValueError(f"Year {year} is out of range for all defined expvers.")


def get_mars_request(date):
    request = {
        "class": "rd",
        "dataset": "research",
        "date": date.strftime("%Y%m%d"),
        "time": date.strftime("%H"),
        "levtype": "sfc",
        "param": "/".join(PARAM_WAVE),
        "stream": "wave",
        "type": "an",
        "grid": "0.25/0.25",
        "REPRES": "LL",
        "expver": get_expver(date.year),
    }
    logger.debug("Generated MARS request for %s: %s", date, request)
    return request


def retrieve_wave_grib(date, target):
    ECMWFDataServer().retrieve({**get_mars_request(date), "target": str(target)})


def get_wave(date):
    fields = defaultdict(list)
    for d in [date - datetime.timedelta(hours=6), date]:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / f"wave_{d.strftime('%Y%m%dT%H')}.grib"
            retrieve_wave_grib(d, target)
            for f in ekd.from_source("file", str(target)):
                # Shift -180/180 to 0/360
                assert f.to_numpy().shape == (721, 1440)
                values = np.roll(f.to_numpy(), -f.shape[1] // 2, axis=1)
                # Interpolate to N320
                values = TFM_LATLON_N320 * values.flatten()

                name = f.metadata("param")
                fields[name].append(values)

    for param, values in fields.items():
        fields[param] = np.stack(values)
    return fields


def get_state(date):
    fields = {}
    fields_wave = get_wave(date)
    fields.update(fields_wave)

    input_state = dict(date=date, fields=fields)

    return input_state


def get_dates(year):
    dates = []
    for month in MONTHS:
        day = datetime.datetime(year, month, 1)
        while day.month == month:
            if day.weekday() in WEEKDAYS:
                dates.append(day)
            day += datetime.timedelta(days=1)
    return dates


def parse_years(argv):
    if len(argv) < 2:
        print(f"Usage: {Path(argv[0]).name} <YYYY> [YYYY ...]", file=sys.stderr)
        sys.exit(1)
    try:
        return [int(y) for y in argv[1:]]
    except ValueError as e:
        print(f"Error: years must be integers ({e})", file=sys.stderr)
        sys.exit(1)


def process_year(year):
    """Prepare and submit every date of one year.

    Returns (job_ids, failed_dates, reused_count).
    """
    job_ids, failed, reused = [], [], 0

    for date in get_dates(year):
        stamp = date.strftime("%Y%m%dT%H")
        save_path = IC_DIR / f"input_state_{stamp}.pkl"

        if save_path.exists():
            logger.info("Input state for %s already exists, reusing it.", date)
            reused += 1
        else:
            try:
                input_state = get_state(date)
            except Exception:
                logger.exception("Error preparing input state for %s", date)
                failed.append(date)
                continue

            with open(save_path, "wb") as f:
                pickle.dump(input_state, f)
            logger.info("Input state for %s saved to %s.", date, save_path)

        job_id = submit(stamp)
        if job_id:
            job_ids.append(job_id)
            logger.info("Submitted job %s for %s.", job_id, date)
        else:
            logger.error("No job ID returned for %s.", date)
            failed.append(date)

    return job_ids, failed, reused


def main():
    years = parse_years(sys.argv)
    logger.info("Processing years: %s", years)

    for year in years:
        job_ids, failed, reused = process_year(year)
        logger.info(
            "Year %d: %d submitted, %d reused, %d failed.",
            year, len(job_ids), reused, len(failed),
        )
        if failed:
            logger.warning(
                "Year %d: %d date(s) failed: %s",
                year, len(failed), [d.strftime("%Y-%m-%d %H:%M") for d in failed],
            )


if __name__ == "__main__":
    main()