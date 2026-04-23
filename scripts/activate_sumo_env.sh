#!/usr/bin/env bash

if [[ -z "${VIRTUAL_ENV:-}" ]]; then
  echo "Activate the Python virtual environment first: source .venv/bin/activate" >&2
  return 1 2>/dev/null || exit 1
fi

SUMO_HOME_CANDIDATE="$(
  python - <<'PY'
import os
import sumo

print(os.path.dirname(sumo.__file__))
PY
)"

if [[ ! -d "${SUMO_HOME_CANDIDATE}" ]]; then
  echo "Could not find SUMO under ${SUMO_HOME_CANDIDATE}" >&2
  return 1 2>/dev/null || exit 1
fi

export SUMO_HOME="${SUMO_HOME_CANDIDATE}"
export PATH="${VIRTUAL_ENV}/bin:${PATH}"

echo "SUMO_HOME=${SUMO_HOME}"
