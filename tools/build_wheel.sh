#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
# Use `uv run --with build python -m build --wheel` if build is not installed.
python -m build --wheel
