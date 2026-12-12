#!/usr/bin/env bash
# Launch the RoboRookie Meta Quest 3S 6-DoF First-Person WebXR Teleop Gateway.
#
# Usage:
#   SIM_PYTHON=/path/to/isaac_sim/bin/python \
#     bash tools/quest_vr/start_quest_vr.sh [cabinet_gold|cat_litter|foam_parcel|valet_tokens|fruit_basket] [seed]
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${DIR}/../.." && pwd)"

PY="${SIM_PYTHON:-$(command -v python3 || command -v python)}"
export OMNI_KIT_ACCEPT_EULA=YES
export ROBOROOKIE_ROOT="${ROBOROOKIE_ROOT:-${REPO_ROOT}}"
export ROBOROOKIE_ASSETS_DIR="${ROBOROOKIE_ASSETS_DIR:-${REPO_ROOT}/assets}"

TASK="${1:-cabinet_gold}"
SEED="${2:-0}"
HTTP_PORT="${VR_HTTP_PORT:-8442}"
HTTPS_PORT="${VR_HTTPS_PORT:-8443}"
WORKER_PORT="${VR_WORKER_PORT:-18961}"
ADVERTISE_IP="${VR_ADVERTISE_IP:-$(hostname -I 2>/dev/null | awk '{print $1}' || echo 127.0.0.1)}"

if command -v adb >/dev/null 2>&1; then
  if adb devices | awk '$2 == "device" { found = 1 } END { exit !found }'; then
    adb reverse "tcp:${HTTP_PORT}" "tcp:${HTTP_PORT}" && echo "[USB ADB] Reversed http://localhost:${HTTP_PORT} -> Quest 3S"
    adb reverse "tcp:${HTTPS_PORT}" "tcp:${HTTPS_PORT}" && echo "[USB ADB] Reversed https://localhost:${HTTPS_PORT} -> Quest 3S"
  else
    echo "[USB ADB] No authorized Quest device over ADB (use Wi-Fi https://${ADVERTISE_IP}:${HTTPS_PORT} or allow USB debugging)."
  fi
fi

exec "${PY}" -u "${DIR}/quest_vr_gateway.py" \
  --task "${TASK}" --seed "${SEED}" \
  --http_port "${HTTP_PORT}" --https_port "${HTTPS_PORT}" --worker_port "${WORKER_PORT}" \
  --advertise_ip "${ADVERTISE_IP}" \
  --sim_python "${PY}" \
  --repo_root "${ROBOROOKIE_ROOT}"
