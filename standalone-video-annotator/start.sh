#!/usr/bin/env sh
set -eu

PROJECT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)

if [ -x "$PROJECT_DIR/.venv/bin/python" ]; then
  PYTHON_COMMAND="$PROJECT_DIR/.venv/bin/python"
else
  PYTHON_COMMAND=${PYTHON_COMMAND:-python3}
fi

cd "$PROJECT_DIR"
exec "$PYTHON_COMMAND" -m app.server "$@"
