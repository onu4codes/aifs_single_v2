import argparse
import datetime
import logging
import re
import subprocess
import time
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format=(
        "%(asctime)s - %(levelname)s - %(name)s - %(pathname)s:%(lineno)d - %(message)s"
    ),
)

# Repo root: this file is scripts/job_submission/submit_job.py
REPO_ROOT = Path(__file__).resolve().parents[2]

SUBMIT_SCRIPT = REPO_ROOT / "scripts" / "slurm" / "submit_aifs_run.sh"

MAX_RETRIES = 5  # Max number of submission attempts
RETRY_DELAY_SECONDS = 5  # Initial wait time in seconds between retries
BACKOFF_FACTOR = 1  # Factor by which the delay increases

# Used only by the standalone mode to check that inputs exist before submitting
WAVE_IC_DIR = Path("/net/spaces/monsoon/ECMWF_WAVE_DATASET")


def _sbatch(command, JOB_NAME):
    """Run an sbatch command with retries. Returns the job id, or None on failure."""
    job_id_str = None

    for attempt in range(MAX_RETRIES):
        logging.info(
            f"Attempt {attempt + 1} of {MAX_RETRIES} to submit job: {JOB_NAME}"
        )
        logging.debug(f"Executing command: {command}")
        try:
            process = subprocess.run(
                command, shell=True, capture_output=True, text=True, check=False
            )
            stdout_str = process.stdout.strip()
            stderr_str = process.stderr.strip()

            logging.debug(f"Attempt {attempt + 1} - Return code: {process.returncode}")
            logging.debug(f"Attempt {attempt + 1} - Stdout: {stdout_str}")
            logging.debug(f"Attempt {attempt + 1} - Stderr: {stderr_str}")

            current_attempt_job_id = None

            if process.returncode == 0 and "Submitted batch job" in stdout_str:
                match = re.search(r"Submitted batch job (\d+)", stdout_str)
                if match:
                    current_attempt_job_id = match.group(1)

            if current_attempt_job_id:
                job_id_str = current_attempt_job_id
                logging.info(
                    f"Successfully submitted job {job_id_str} for {JOB_NAME} on attempt {attempt + 1}."
                )
                logging.info(
                    f"Slurm stderr (may contain verification info): {stderr_str}"
                )
                break
            else:
                logging.warning(
                    f"Job submission failed on attempt {attempt + 1} for {JOB_NAME}."
                )
                logging.warning(
                    f"RC: {process.returncode}, Stdout: '{stdout_str}', Stderr: '{stderr_str}'"
                )

                if attempt < MAX_RETRIES - 1:
                    current_delay = RETRY_DELAY_SECONDS * (BACKOFF_FACTOR**attempt)
                    logging.info(
                        f"Waiting {current_delay} seconds before next attempt (attempt {attempt + 1} failed, next is {attempt + 2})..."
                    )
                    time.sleep(current_delay)
                else:
                    logging.error(
                        f"Job {JOB_NAME} submission failed after {MAX_RETRIES} attempts."
                    )
                    logging.error(f"Last command executed: {command}")
                    logging.error(f"Last stdout: {stdout_str}")
                    logging.error(f"Last stderr: {stderr_str}")

        except Exception as e:
            logging.error(
                f"A Python exception occurred during submission attempt {attempt + 1} for {JOB_NAME}: {e}"
            )
            if attempt < MAX_RETRIES - 1:
                current_delay = RETRY_DELAY_SECONDS * (BACKOFF_FACTOR**attempt)
                logging.info(
                    f"Waiting {current_delay} seconds before next attempt due to script error (attempt {attempt + 1} failed, next is {attempt + 2})..."
                )
                time.sleep(current_delay)
            else:
                logging.error(
                    f"Job {JOB_NAME} submission failed after {MAX_RETRIES} attempts, with the last attempt failing due to a script error."
                )
                break

    if job_id_str:
        logging.info(f"The job {job_id_str} ({JOB_NAME}) has been queued.")
    else:
        logging.error(
            f"Ultimately failed to submit job {JOB_NAME} after {MAX_RETRIES} attempts."
        )
    return job_id_str


def submit(DATE_F):
    """Submit one AIFS forecast job. Returns the Slurm job id, or None."""
    logging.info("IC download script was successful, new data available")
    logging.info(f"Initializing compute job for date: {DATE_F}")

    # sbatch does not create the log directory; without it job output is lost
    log_dir = REPO_ROOT / "logs"
    log_dir.mkdir(exist_ok=True)

    JOB_NAME = f"AIFS_{DATE_F}"

    command = (
        f"sbatch "
        f"--job-name={JOB_NAME} "
        f"--chdir={REPO_ROOT} "
        f"--output={log_dir}/{JOB_NAME}.o%j "
        f"--error={log_dir}/{JOB_NAME}.e%j "
        f"--export=ALL,DATE_F={DATE_F} "
        f"{SUBMIT_SCRIPT}"
    )
    return _sbatch(command, JOB_NAME)


def get_dates(start_date, end_date=None):
    if end_date is None:
        end_date = start_date

    start = datetime.datetime.strptime(start_date, "%Y%m%d")
    end = datetime.datetime.strptime(end_date, "%Y%m%d")

    if end < start:
        raise ValueError(f"end_date {end_date} is before start_date {start_date}.")

    delta = end - start
    return [start + datetime.timedelta(days=i) for i in range(delta.days + 1)][::-1]


def main():
    parser = argparse.ArgumentParser(
        description="Submit AIFS forecast jobs for existing wave input states."
    )
    parser.add_argument(
        "--start_date", type=str, required=True, help="Start Date (YYYYMMDD)"
    )
    parser.add_argument(
        "--end_date", type=str, help="End Date (YYYYMMDD), defaults to start_date"
    )
    args = parser.parse_args()

    dates = get_dates(args.start_date, args.end_date)
    for date in dates:
        date_f = date.strftime("%Y%m%dT%H")
        wave_path = WAVE_IC_DIR / f"input_state_{date_f}.pkl"
        if not wave_path.exists():
            logging.warning(
                f"No wave input state at {wave_path}, skipping {date_f} "
                f"(the job would fail with FileNotFoundError)."
            )
            continue
        submit(date_f)


if __name__ == "__main__":
    main()