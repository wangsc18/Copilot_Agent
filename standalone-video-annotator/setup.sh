#!/usr/bin/env sh
set -eu

PROJECT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
PYTHON_COMMAND=${PYTHON_COMMAND:-python3}

"$PYTHON_COMMAND" -c 'import sys; assert sys.version_info >= (3, 11), "Python 3.11+ is required"'

if [ -x "$PROJECT_DIR/.venv/bin/python" ] \
  && "$PROJECT_DIR/.venv/bin/python" -c 'import sys; assert sys.version_info >= (3, 11)' >/dev/null 2>&1; then
  :
else
  # A copied virtual environment is not portable across operating systems or
  # CPU architectures. Rebuild only this generated directory when invalid.
  "$PYTHON_COMMAND" -m venv --clear "$PROJECT_DIR/.venv"
fi

"$PROJECT_DIR/.venv/bin/python" -m compileall -q "$PROJECT_DIR/app"

echo "Environment ready. Start with: ./start.sh --open"
