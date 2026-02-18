#!/usr/bin/env bash
set -euo pipefail

VENV_DIR="${1:-.venv}"
GET_PIP_PATH="${GET_PIP_PATH:-/tmp/get-pip.py}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if [[ ! -d "${VENV_DIR}" ]]; then
  "${PYTHON_BIN}" -m venv --without-pip "${VENV_DIR}"
fi

if [[ ! -x "${VENV_DIR}/bin/pip" ]]; then
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL "https://bootstrap.pypa.io/get-pip.py" -o "${GET_PIP_PATH}"
  elif command -v wget >/dev/null 2>&1; then
    wget -qO "${GET_PIP_PATH}" "https://bootstrap.pypa.io/get-pip.py"
  else
    echo "Neither curl nor wget is available to download get-pip.py" >&2
    exit 1
  fi

  "${VENV_DIR}/bin/python" "${GET_PIP_PATH}"
fi

"${VENV_DIR}/bin/pip" install --upgrade pip==25.0.1 setuptools==75.8.2 wheel==0.45.1
"${VENV_DIR}/bin/pip" install -r requirements.txt
