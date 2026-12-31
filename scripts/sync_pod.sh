#!/usr/bin/env bash
set -euo pipefail

POD="${POD:-runpod}"
POD_ROOT="${POD_ROOT:-/root/bombifikator}"

ssh "${POD}" "mkdir -p ${POD_ROOT}/data/input ${POD_ROOT}/data/references/cards ${POD_ROOT}/data/codex/characters"
rsync -rlt --delete \
    --exclude data --exclude .venv --exclude .git --exclude __pycache__ --exclude '*.pyc' \
    ./ "${POD}:${POD_ROOT}/"
rsync -rlt config/.env "${POD}:${POD_ROOT}/config/.env"
rsync -rlt data/input/ "${POD}:${POD_ROOT}/data/input/"
rsync -rlt data/references/cards/ "${POD}:${POD_ROOT}/data/references/cards/"
rsync -rlt data/codex/characters/ "${POD}:${POD_ROOT}/data/codex/characters/"

LORAS=$(python3 -c "import tomllib; characters = tomllib.load(open('config/config.toml','rb'))['transform']['characters']; print(' '.join(entry['lora_path'] for entry in characters.values()))")
for LORA in ${LORAS}; do
    if [ ! -f "${LORA}" ]; then
        echo "missing LoRA ${LORA}" >&2
        exit 1
    fi
    ssh "${POD}" "mkdir -p ${POD_ROOT}/$(dirname "${LORA}")"
    rsync -rlt --info=progress2 "${LORA}" "${POD}:${POD_ROOT}/${LORA}"
done

REFERENCES=$(python3 -c "import tomllib; edit = tomllib.load(open('config/config.toml','rb'))['transform'].get('edit_painting', {}); print(' '.join(edit.get('references', {}).values()))")
for REFERENCE in ${REFERENCES}; do
    if [ ! -f "${REFERENCE}" ]; then
        echo "missing edit reference ${REFERENCE}" >&2
        exit 1
    fi
    rsync -Rrlt "${REFERENCE}" "${POD}:${POD_ROOT}/"
done
