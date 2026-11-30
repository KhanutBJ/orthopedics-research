#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TMP="${1:-/tmp/pelvis_smoke}"
rm -rf "$TMP" && mkdir -p "$TMP"
python "$ROOT/tests/make_fake_data.py" "$TMP/fake"
cd "$ROOT/src"
python prepare.py --root "$TMP/fake" --out "$TMP/cubes" --size 112
python auto.py --data "$TMP/cubes" --out "$TMP/run" --epochs 1 --bs 2
python ssm.py --data "$TMP/cubes" --out "$TMP/ssm.npz"
python eval_auto.py --data "$TMP/cubes" --out "$TMP/ev" --auto auto="$TMP/run/best.pt" --ssm "$TMP/ssm.npz"
echo "smoke test finished: pipeline runs end to end on synthetic data"
