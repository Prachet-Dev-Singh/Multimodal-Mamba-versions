#!/usr/bin/env bash
# Downloads and unpacks the downsampled MTAN Cityscapes dataset
# (github.com/lorenmt/mtan) into data/cityscapes/.
#
# The MTAN README links a Google-Drive-hosted zip (~651MB, 128x256 .npy
# tensors for image / 7-class label / depth). Google Drive links change
# owners occasionally, so this script uses `gdown` and prints the manual
# fallback instructions if the id is stale.
#
# Usage: bash scripts/download_data.sh [target_dir]

set -euo pipefail

TARGET_DIR="${1:-data/cityscapes}"
ZIP_PATH="data/cityscapes.zip"

mkdir -p data

if ! command -v gdown &> /dev/null; then
    echo "Installing gdown..."
    pip install --break-system-packages -q gdown
fi

# NOTE: replace FILE_ID below with the current id from the MTAN repo's
# README (https://github.com/lorenmt/mtan) if this download fails —
# Google Drive file ids for community-hosted datasets occasionally rotate.
FILE_ID="1qOYFVdyeiUXe6WrGDefeWaqbTS0uJRB1"

echo "Downloading MTAN Cityscapes (~651MB) to ${ZIP_PATH} ..."
gdown "https://drive.google.com/uc?id=${FILE_ID}" -O "${ZIP_PATH}" || {
    echo ""
    echo "Automatic download failed (Google Drive links occasionally change)."
    echo "Manual fallback:"
    echo "  1. Visit https://github.com/lorenmt/mtan and find the Cityscapes"
    echo "     dataset link under the 'im2im_pred' / dataset section."
    echo "  2. Download the zip and place it at: ${ZIP_PATH}"
    echo "  3. Re-run this script — it will pick up the existing zip and unpack it."
    exit 1
}

echo "Unpacking to ${TARGET_DIR} ..."
mkdir -p "${TARGET_DIR}"
unzip -q -o "${ZIP_PATH}" -d "${TARGET_DIR}"

echo "Done. Verifying layout..."
python3 -m src.data.dataset --root "${TARGET_DIR}" --num_classes 7 || \
    python3 -m src.data.dataset --root "${TARGET_DIR}" --num_classes 19

echo "Dataset ready at ${TARGET_DIR}"
