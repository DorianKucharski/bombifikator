#!/usr/bin/env bash
set -euo pipefail

POD="${POD:-runpod}"
POD_ROOT="${POD_ROOT:-/root/bombifikator}"

REFERENCES=$(python3 -c "import tomllib; edit = tomllib.load(open('config/config.toml','rb'))['transform']['edit_painting']; print(' '.join(edit['references'].values()))")
for REFERENCE in ${REFERENCES}; do
    if [ ! -f "${REFERENCE}" ]; then
        echo "missing edit reference ${REFERENCE}" >&2
        exit 1
    fi
done
for REFERENCE in ${REFERENCES}; do
    rsync -Rrlt "${REFERENCE}" "${POD}:${POD_ROOT}/"
done
