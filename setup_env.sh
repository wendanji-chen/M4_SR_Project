#!/usr/bin/env bash

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${PROJECT_ROOT}/venv"
PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "Project root: ${PROJECT_ROOT}"
echo "Using Python: ${PYTHON_BIN}"

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "Python executable not found: ${PYTHON_BIN}" >&2
  exit 1
fi

PYTHON_VERSION="$("${PYTHON_BIN}" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
echo "Detected Python version: ${PYTHON_VERSION}"

if [ "${PYTHON_VERSION}" != "3.12" ]; then
  echo "Warning: this project is tested with Python 3.12; other versions may fail to install some pinned packages." >&2
fi

if [ ! -d "${VENV_DIR}" ]; then
  echo "Creating virtual environment at ${VENV_DIR}"
  "${PYTHON_BIN}" -m venv "${VENV_DIR}"
fi

echo "Activating virtual environment"
source "${VENV_DIR}/bin/activate"

echo "Upgrading pip/setuptools/wheel"
python -m pip install --upgrade pip setuptools wheel

echo "Installing dependencies from requirements.txt"
python -m pip install -r "${PROJECT_ROOT}/requirements.txt"

echo
echo "Environment is ready."
echo "Activate it with: source venv/bin/activate"
