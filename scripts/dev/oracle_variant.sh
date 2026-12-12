#!/bin/bash
# usage: oracle_variant.sh TASK TAG MAX_SIM 'JSON_OVERRIDES' [extra dev_run args]
TASK=$1; TAG=$2; MAXS=$3; OVR=$4; shift 4
export PY=${PY:-/path/to/isaac_sim/bin/python}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1}
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
LOG=dev_out/logs/${TASK}_oracle_${TAG}.log; mkdir -p dev_out/logs
MB_DEV_OVERRIDES="$OVR" $PY -u scripts/dev/dev_run.py --mode oracle --task $TASK --max_sim $MAXS --tag $TAG --out dev_out "$@" > $LOG 2>&1
echo "== $TASK oracle $TAG"
grep -E "^\[DEV\] (oracle|pre-settle)|Traceback|Error:|FINAL|ON_MAT|IN_BOWL|Outcome" $LOG | grep -v -E "omni|Warning" | tail -6 | cut -c1-600
python3 - "$LOG" <<'PY'
import sys, json
rows = [json.loads(l[8:]) for l in open(sys.argv[1]) if l.startswith("[STATS] ")]
ride_windows = 0
items = {}
for r in rows:
    for g, f in r.items():
        if isinstance(f, dict) and f.get("near_tip_lifted"):
            ride_windows += 1
            for it in f["near_tip_lifted"]:
                nm = it.split(":")[1]
                items[nm] = items.get(nm, 0) + 1
print(f"windows={len(rows)} windows_with_lifted_items_near_tip={ride_windows} items={sorted(items.items(), key=lambda x: -x[1])[:10]}")
if rows:
    last = rows[-1]
    print("final:", json.dumps({g: {k: f.get(k) for k in ('lin_p50', 'lin_p95', 'n_moving_1mm', 'near_tip_lifted')} for g, f in last.items() if isinstance(f, dict)}))
PY
