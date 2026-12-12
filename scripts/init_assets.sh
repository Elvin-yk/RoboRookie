#!/usr/bin/env bash
# Download RoboRookie v2 OpenUSD / PBR assets from Hugging Face into ./assets
# (or $ROBOROOKIE_ASSETS_DIR / --dir <path>), then verify EVERY canonical file
# against roborookie/assets_manifest.json with automatic HTTP /resolve/
# fallback if Hugging Face / hf-mirror returns HTTP 429 or a partial tree.
#
# Usage:
#   bash scripts/init_assets.sh
#   bash scripts/init_assets.sh --dir /data/roborookie_assets --sim_python /path/to/isaac_sim/bin/python
#   HF_ENDPOINT=https://hf-mirror.com bash scripts/init_assets.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

HF_REPO_ID="${HF_REPO_ID:-Elvinky/RoboRookie-Assets}"
# Pinned release commit on Elvinky/RoboRookie-Assets (override via --revision or HF_REVISION)
HF_REVISION="${HF_REVISION:-5d74aa73793c85e4159287685bc7069752dfd5da}"
TARGET_DIR="${ROBOROOKIE_ASSETS_DIR:-${REPO_ROOT}/assets}"
SIM_PYTHON=""
MAX_WORKERS="${HF_MAX_WORKERS:-6}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dir)
      TARGET_DIR="$2"
      shift 2
      ;;
    --repo)
      HF_REPO_ID="$2"
      shift 2
      ;;
    --revision)
      HF_REVISION="$2"
      shift 2
      ;;
    --sim_python)
      SIM_PYTHON="$2"
      shift 2
      ;;
    -h|--help)
      sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "[init_assets] Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

mkdir -p "${TARGET_DIR}"

echo "[init_assets] Repo      : https://huggingface.co/datasets/${HF_REPO_ID} (${HF_REVISION})"
echo "[init_assets] Target dir: ${TARGET_DIR}"
if [[ -n "${HF_ENDPOINT:-}" ]]; then
  echo "[init_assets] HF_ENDPOINT: ${HF_ENDPOINT}"
fi

pick_python() {
  local cand
  for cand in "${SIM_PYTHON}" python3 python; do
    [[ -n "${cand}" ]] || continue
    if command -v "${cand}" >/dev/null 2>&1 || [[ -x "${cand}" ]]; then
      echo "${cand}"
      return 0
    fi
  done
  return 1
}

pick_hf_python() {
  local cand
  for cand in "${SIM_PYTHON}" python3 python; do
    [[ -n "${cand}" ]] || continue
    if command -v "${cand}" >/dev/null 2>&1 || [[ -x "${cand}" ]]; then
      if "${cand}" -c "import huggingface_hub" >/dev/null 2>&1; then
        echo "${cand}"
        return 0
      fi
    fi
  done
  return 1
}

CHECK_PY="$(pick_python || true)"
if [[ -z "${CHECK_PY}" ]]; then
  echo "[init_assets] ERROR: python3 is required for asset verification and download." >&2
  exit 1
fi

# Primary download via huggingface_hub / hf CLI (non-fatal on 429/partial: verified & repaired below!)
if HF_PY="$(pick_hf_python)"; then
  echo "[init_assets] Downloading via ${HF_PY} (huggingface_hub.snapshot_download)..."
  "${HF_PY}" - "${HF_REPO_ID}" "${HF_REVISION}" "${TARGET_DIR}" "${MAX_WORKERS}" <<'PY' || true
import sys
from huggingface_hub import snapshot_download

repo_id, revision, local_dir, max_workers = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
try:
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        revision=revision,
        local_dir=local_dir,
        max_workers=max_workers,
    )
except Exception as e:
    print(f"[init_assets] snapshot_download warning (will verify & repair missing files): {e}", file=sys.stderr)
PY
elif command -v hf >/dev/null 2>&1; then
  echo "[init_assets] Downloading via hf CLI..."
  hf download "${HF_REPO_ID}" --repo-type dataset --revision "${HF_REVISION}" --local-dir "${TARGET_DIR}" || true
elif command -v huggingface-cli >/dev/null 2>&1; then
  echo "[init_assets] Downloading via huggingface-cli..."
  huggingface-cli download "${HF_REPO_ID}" --repo-type dataset --revision "${HF_REVISION}" --local-dir "${TARGET_DIR}" || true
else
  echo "[init_assets] huggingface_hub / hf CLI not found; using direct manifest /resolve/ downloader..."
fi

# Strict full-manifest completeness & byte-size verification with automatic /resolve/ fallback.
# Catches silent partial snapshot_download returns (e.g. HF/hf-mirror HTTP 429 returning exit 0 with 3/52 SimReady dirs).
echo "[init_assets] Verifying complete canonical asset manifest (1246 files)..."
if ! PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}" "${CHECK_PY}" -m roborookie.assets_check \
    --dir "${TARGET_DIR}" --strict-size; then
  echo "[init_assets] Incomplete assets detected; repairing missing/truncated files directly via /resolve/${HF_REVISION}/..."
  PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}" "${CHECK_PY}" -m roborookie.assets_check \
    --dir "${TARGET_DIR}" \
    --strict-size \
    --repair \
    --repo "${HF_REPO_ID}" \
    --revision "${HF_REVISION}" \
    --workers "${MAX_WORKERS}"
fi

# Optionally pre-link local Isaac Sim core .mdl shaders (also performed automatically at runtime)
if [[ -n "${SIM_PYTHON}" ]]; then
  echo "[init_assets] Linking local Isaac Sim core .mdl shaders via ${SIM_PYTHON}..."
  "${SIM_PYTHON}" - "${TARGET_DIR}" <<'PY'
import os
import sys
from pathlib import Path

assets_root = Path(sys.argv[1]).resolve()
import isaacsim
mdl_base = Path(isaacsim.__file__).resolve().parent / "kit" / "mdl" / "core" / "Base"
mdl_files = list(mdl_base.glob("*.mdl")) if mdl_base.is_dir() else []

roots = []
sr = assets_root / "simready"
if sr.is_dir():
    roots.extend(d / "simready_usd" for d in sr.iterdir() if (d / "simready_usd").is_dir())
rt = assets_root / "rotten_apples"
if rt.is_dir():
    roots.extend(d for d in rt.iterdir() if d.is_dir() and d.name.startswith("rotten_apple_"))

created = 0
for r in roots:
    sa = r / "source_assets"
    sa.mkdir(exist_ok=True)
    for m in mdl_files:
        dst = sa / m.name
        if dst.is_symlink() and not dst.exists():
            dst.unlink()
        if not dst.exists():
            os.symlink(m, dst)
            created += 1
    tex_dir = r / "Textures"
    if tex_dir.is_dir():
        for tf in tex_dir.iterdir():
            if tf.is_file():
                dst = sa / tf.name
                if dst.is_symlink() and not dst.exists():
                    dst.unlink()
                if not dst.exists():
                    os.symlink(os.path.join("..", "Textures", tf.name), dst)
                    created += 1
print(f"[init_assets] Linked {created} MDL/texture entries from {mdl_base}")
PY
fi

echo "[init_assets] Done! All canonical assets verified at ${TARGET_DIR}"
if [[ "${TARGET_DIR}" != "${REPO_ROOT}/assets" ]]; then
  echo "[init_assets] Export before running: export ROBOROOKIE_ASSETS_DIR=\"${TARGET_DIR}\""
fi
