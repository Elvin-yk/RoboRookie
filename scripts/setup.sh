#!/usr/bin/env bash
# One-command setup for RoboRookie:
#   1. Download & verify self-contained OpenUSD + ARX X5 assets (skips if already valid)
#   2. Auto-detect CUDA 12/13 and install NVIDIA cuRobo v2 into --sim_python (skips if present)
#   3. Sync the lightweight agent client via uv and run offline pytest checks
#
# Usage:
#   bash scripts/setup.sh --sim_python /path/to/isaac_sim/bin/python
#   HF_ENDPOINT=https://hf-mirror.com bash scripts/setup.sh --sim_python /path/to/isaac_sim/bin/python
#   bash scripts/setup.sh [--sim_python <py>] [--dir <assets_dir>] [--cuda cu12|cu13] [--skip-assets] [--skip-curobo] [--skip-tests]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

SIM_PYTHON="${SIM_PYTHON:-}"
ASSETS_DIR="${ROBOROOKIE_ASSETS_DIR:-${REPO_ROOT}/assets}"
CUDA_EXTRA=""
SKIP_ASSETS=0
SKIP_CUROBO=0
SKIP_TESTS=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --sim_python)
      SIM_PYTHON="$2"
      shift 2
      ;;
    --dir)
      ASSETS_DIR="$2"
      shift 2
      ;;
    --cuda)
      CUDA_EXTRA="$2"
      shift 2
      ;;
    --skip-assets)
      SKIP_ASSETS=1
      shift
      ;;
    --skip-curobo)
      SKIP_CUROBO=1
      shift
      ;;
    --skip-tests)
      SKIP_TESTS=1
      shift
      ;;
    -h|--help)
      sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "[setup] Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

CHECK_PY="${SIM_PYTHON:-$(command -v python3 || command -v python || true)}"

# 1. Assets (idempotent: skip download if strict-size manifest already passes)
if [[ "${SKIP_ASSETS}" -eq 0 ]]; then
  if [[ -n "${CHECK_PY}" ]] && "${CHECK_PY}" "${REPO_ROOT}/roborookie/assets_check.py" --dir "${ASSETS_DIR}" --strict-size >/dev/null 2>&1; then
    echo "[setup] Assets already verified in ${ASSETS_DIR}; skipping download."
  else
    INIT_ARGS=(--dir "${ASSETS_DIR}")
    if [[ -n "${SIM_PYTHON}" ]]; then
      INIT_ARGS+=(--sim_python "${SIM_PYTHON}")
    fi
    bash "${SCRIPT_DIR}/init_assets.sh" "${INIT_ARGS[@]}"
  fi
fi

# 2. NVIDIA cuRobo v2 IK inside Isaac Sim Python env
if [[ "${SKIP_CUROBO}" -eq 0 ]]; then
  if [[ -z "${SIM_PYTHON}" ]]; then
    echo "[setup] --sim_python not provided; skipping cuRobo v2 install."
    echo "        Re-run with: bash scripts/setup.sh --sim_python /path/to/isaac_sim/bin/python"
  elif [[ ! -x "${SIM_PYTHON}" ]] && ! command -v "${SIM_PYTHON}" >/dev/null 2>&1; then
    echo "[setup] ERROR: --sim_python not executable: ${SIM_PYTHON}" >&2
    exit 1
  elif "${SIM_PYTHON}" -c "from curobo.inverse_kinematics import InverseKinematics" >/dev/null 2>&1; then
    echo "[setup] NVIDIA cuRobo v2 already installed in ${SIM_PYTHON}; skipping."
  else
    if [[ -z "${CUDA_EXTRA}" ]]; then
      CUDA_VER="$("${SIM_PYTHON}" -c "import torch; print(torch.version.cuda or '')" 2>/dev/null || true)"
      if [[ -z "${CUDA_VER}" ]] && command -v nvidia-smi >/dev/null 2>&1; then
        CUDA_VER="$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA Version: \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -n 1 || true)"
      fi
      if [[ "${CUDA_VER}" == 13.* ]]; then
        CUDA_EXTRA="cu13"
      else
        CUDA_EXTRA="cu12"
      fi
      echo "[setup] Detected CUDA=${CUDA_VER:-unknown} -> installing cuRobo v2 [${CUDA_EXTRA}]"
    fi

    TMP_CUROBO="$(mktemp -d)"
    trap 'rm -rf "${TMP_CUROBO}"' EXIT
    git clone --depth 1 https://github.com/NVlabs/curobo.git "${TMP_CUROBO}/curobo"
    "${SIM_PYTHON}" -m pip install --no-build-isolation "${TMP_CUROBO}/curobo[${CUDA_EXTRA}]"
    "${SIM_PYTHON}" -c "from curobo.inverse_kinematics import InverseKinematics; print('[setup] cuRobo v2 import OK')"
  fi
fi

# 3. Lightweight agent client via uv
if command -v uv >/dev/null 2>&1; then
  echo "[setup] Syncing client dependencies with uv..."
  (cd "${REPO_ROOT}" && uv sync --group dev)
  if [[ "${SKIP_TESTS}" -eq 0 ]]; then
    echo "[setup] Running offline verification tests..."
    (cd "${REPO_ROOT}" && uv run pytest -v)
  fi
else
  echo "[setup] WARNING: uv not found (https://docs.astral.sh/uv/); skipping client uv sync & pytest." >&2
fi

echo ""
echo "[setup] Done! Next steps:"
if [[ -n "${SIM_PYTHON}" ]]; then
  echo "  Terminal 1: ${SIM_PYTHON} roborookie/env_server.py --task cabinet_gold --seed 0 --port 18900 --pilot"
else
  echo "  Terminal 1: /path/to/isaac_sim/bin/python roborookie/env_server.py --task cabinet_gold --seed 0 --port 18900 --pilot"
fi
echo "  Terminal 2: uv run roborookie-agent --env_url http://127.0.0.1:18900 --provider anthropic --model claude-opus-5-5"
