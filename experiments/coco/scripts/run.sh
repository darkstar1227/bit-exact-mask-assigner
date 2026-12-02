#!/bin/bash
# Run a script against one Ultralytics tree. usage: PY=<python> W=<workdir> run.sh <base|fix> <script.py> [args...]
# W holds tree_base/ (Ultralytics 8.4.220 wheel), tree_fix/ (same + the #27435 line), deps/, polars_shim/, cfg/.
W=${W:-$PWD}; T=$1; shift
export PYTHONPATH=$W/tree_$T:$W/deps:$W/polars_shim YOLO_CONFIG_DIR=$W/cfg YOLO_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 \
  MPLCONFIGDIR=$W/cfg/mpl
exec "${PY:?set PY to the python interpreter}" "$@"
