#!/usr/bin/env bash
# Part 1 — Script 0
# ==================
# Run PyWiFeS data reduction for a single night.
#
# Prerequisites:
#   pip install pywifes
#   (or see https://github.com/PyWiFeS/pywifes)
#
# Usage:
#   bash scripts/part1_rv/reduce_wifes.sh UT-2025-03 ScoCen/new_params_for_extraction.json5
#
# Arguments:
#   $1  Observing night directory (e.g. UT-2025-03) under ScoCen/
#   $2  Extraction parameters JSON5 file (default: ScoCen/new_params_for_extraction.json5)

set -euo pipefail

NIGHT="${1:?Usage: reduce_wifes.sh <night_dir> [params.json5]}"
PARAMS="${2:-ScoCen/new_params_for_extraction.json5}"
DATA_DIR="ScoCen/${NIGHT}"
OUTPUT_DIR="ScoCen/spectrum_extraction"

echo "=== PyWiFeS reduction for ${NIGHT} ==="
echo "  Data dir:   ${DATA_DIR}"
echo "  Params:     ${PARAMS}"
echo "  Output dir: ${OUTPUT_DIR}"
mkdir -p "${OUTPUT_DIR}"

# 1. Prepare the star list for this night
python scripts/part1_rv/run_prepare_star.sh "${DATA_DIR}" "${OUTPUT_DIR}"

# 2. Run PyWiFeS reduction (blue + red)
python -m pywifes.pipeline \
    --data-dir  "${DATA_DIR}" \
    --output-dir "${OUTPUT_DIR}" \
    --params    "${PARAMS}"

echo "=== Done. Reduced cubes are in ${OUTPUT_DIR} ==="
