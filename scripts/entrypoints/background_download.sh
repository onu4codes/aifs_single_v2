#!/bin/bash -l
#
# Launches the IC download in a detached tmux session so it survives
# SSH disconnects. NOTE: the tmux session is pinned to the login node
# this is launched from — see docs/tmux_notes.md for reattach details
# and cluster-specific caveats.
#
# Usage: ./background_download.sh <YYYY> [YYYY YYYY ...]
#
# Requires: the conda environment at the path below to already exist.
# Create it once via:
#   conda env create -f environment/AIFSv2.yml

script_path="$(readlink -f "$0")"
script_dir="$(dirname "$script_path")"
session_name="aifs_download_$(date +%Y%m%d_%H%M%S)_$$"

if [[ $# -lt 1 ]]; then
    echo "Usage: ./background_download.sh <YYYY> [YYYY YYYY ...]" >&2
    exit 1
fi

YEARS="$@"

shell_quote() {
    printf "%q" "$1"
}

if [[ "${AIFS_DOWNLOAD_IN_TMUX:-}" != "1" ]]; then
    if ! command -v tmux >/dev/null 2>&1; then
        echo "Error: tmux is required to run the download in the background." >&2
        exit 1
    fi

    # The tmux server may have been started with a stale environment, so the
    # session explicitly sets the CA bundle (needed for ECMWF's HTTPS
    # certificate) and clears conda variables left over from other activations.
    tmux_command="cd $(shell_quote "$script_dir") && export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt SSL_CERT_DIR=/etc/ssl/certs && unset CONDA_PREFIX_2 CONDA_PREFIX_3 && AIFS_DOWNLOAD_IN_TMUX=1 bash -l $(shell_quote "$script_path") $YEARS; status=\$?; echo; echo \"background_download.sh exited with status \$status\"; exec bash -l"

    tmux new-session -d -s "$session_name" "$tmux_command"

    echo "Started download in tmux session: $session_name"
    echo "Attach with: tmux attach -t $session_name"
    exit 0
fi

if command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
fi

# CONDA_ENV_NAME="${AIFS_CONDA_ENV:-AIFSv2}"
conda activate /net/spaces/scratch/marchakitus-scratch2/conda-envs/AIFSv2

python ../ic_prep/get_ic_wave_only.py $YEARS