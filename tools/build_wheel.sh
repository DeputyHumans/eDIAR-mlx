#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
# Use `uv run --no-project --with build python -m build --wheel` if build is not installed.
python -m build --wheel
