#!/bin/bash
# usage: idle_variant.sh TASK TAG SECONDS 'JSON_OVERRIDES' [extra dev_run args]
TASK=$1; TAG=$2; SEC=$3; OVR=$4; shift 4
export PY=${PY:-/path/to/isaac_sim/bin/python}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1}
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
LOG=dev_out/logs/${TASK}_${TAG}.log; mkdir -p dev_out/logs
MB_DEV_OVERRIDES="$OVR" $PY -u scripts/dev/dev_run.py --mode idle --task $TASK --seconds $SEC --tag $TAG --out dev_out "$@" > $LOG 2>&1
echo "== $TASK $TAG"
grep -E "pre-settle|Traceback|Error:|rror" $LOG | grep -v -E "omni|Warning|\[Error\] \[omni" | head -5
grep "^\[STATS\]" $LOG | tail -4 | python3 -c "
import sys,json
for l in sys.stdin:
    r=json.loads(l[8:])
    out=[str(r['t'])]
    for g,f in r.items():
        if not isinstance(f,dict): continue
        out.append(f\"{g}: v50={f['lin_p50']} v95={f['lin_p95']} vmax={f['lin_max']} w95={f['ang_p95']} d95={f.get('disp_p95_mm')} dmax={f.get('disp_max_mm')} mov={f.get('n_moving_1mm')} top={f.get('top')}\")
    print(' | '.join(out))
"
