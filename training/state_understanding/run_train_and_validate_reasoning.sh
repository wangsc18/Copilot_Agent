#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

bash run_train_reasoning.sh
bash run_validate_reasoning.sh
