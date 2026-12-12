# Self-contained RoboRookie simulator sidecar image built on official NVIDIA Isaac Sim 5.1.0.
# Includes IsaacLab (headless rendering kit + core libs) and NVIDIA cuRobo v2 IK.
# RoboRookie source and v1.0 USD assets are mounted read-only at runtime into `sim` only
# (`main` agent container never sees them).
ARG BASE_IMAGE=nvcr.io/nvidia/isaac-sim:5.1.0
FROM ${BASE_IMAGE}

USER root
ENV DEBIAN_FRONTEND=noninteractive \
    ACCEPT_EULA=Y \
    OMNI_KIT_ACCEPT_EULA=YES \
    OMNI_KIT_ALLOW_ROOT=1 \
    PYTHONNOUSERSITE=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        git curl ca-certificates libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

ARG PIP_INDEX_URL=https://pypi.org/simple
ARG ISAACLAB_REPO=https://github.com/isaac-sim/IsaacLab.git
ARG ISAACLAB_REF=v2.3.2
ARG CUROBO_REPO=https://github.com/NVlabs/curobo.git
ENV PIP_INDEX_URL=${PIP_INDEX_URL}

# Preserve Isaac Sim 5.1's bundled numpy/torch/packaging ABI while adding IsaacLab (sparse: apps + source/isaaclab only)
# Remove .git after sparse-checkout so setuptools-scm never triggers promisor git-archive fetches.
RUN printf 'numpy==1.26.0\npackaging==23.0\ntorch==2.7.0+cu128\n' > /tmp/isaac-constraints.txt && \
    git clone --depth 1 --filter=blob:none --sparse --branch "${ISAACLAB_REF}" \
        "${ISAACLAB_REPO}" /opt/IsaacLab && \
    git -C /opt/IsaacLab sparse-checkout set apps source/isaaclab && \
    rm -rf /opt/IsaacLab/.git && \
    /isaac-sim/python.sh -m pip install --no-cache-dir --no-deps --no-build-isolation -e /opt/IsaacLab/source/isaaclab && \
    /isaac-sim/python.sh -m pip install --no-cache-dir --no-build-isolation -c /tmp/isaac-constraints.txt \
        wheel imageio-ffmpeg prettytable==3.3.0 gymnasium==1.2.0 flatdict==4.0.1 einops "pyglet<2"

# Install standalone NVIDIA cuRobo v2.0.0 IK pinned to official `curobov2_release` +
# `warp-lang==1.12.1` (copied into omni.warp.core as a real directory—OmniWarpCoreExtension
# unlinks symlinks on startup—so Isaac Sim 5.1's warp.context/types.array shims and
# cuRobo v2's wp.func(..., module=...) both run on one unified Warp 1.12.1 runtime).
ARG CUROBO_REF=457b658dbb773bf0ea2215831a1946285563fd60
RUN printf 'warp-lang==1.12.1\n' >> /tmp/isaac-constraints.txt && \
    git init /tmp/curobo && \
    git -C /tmp/curobo remote add origin "${CUROBO_REPO}" && \
    git -C /tmp/curobo sparse-checkout set --no-cone \
        '/*' '!/docs/' '!/benchmark/' '!/cpp_runtime/' '!/curobo/content/assets/' '!/curobo/examples/' '!/curobo/tests/' && \
    git -C /tmp/curobo fetch --depth 1 --filter=blob:none origin "${CUROBO_REF}" && \
    git -C /tmp/curobo checkout --quiet FETCH_HEAD && \
    CUROBO_SHA="$(git -C /tmp/curobo rev-parse --short HEAD)" && \
    rm -rf /tmp/curobo/.git && \
    printf 'recursive-include curobo *\n' > /tmp/curobo/MANIFEST.in && \
    SETUPTOOLS_SCM_PRETEND_VERSION="2.0.0+g${CUROBO_SHA}" \
        /isaac-sim/python.sh -m pip install --no-cache-dir --no-build-isolation -c /tmp/isaac-constraints.txt \
        "warp-lang==1.12.1" "/tmp/curobo[cu12]" && \
    WARP_SP="$(/isaac-sim/python.sh -c 'import pathlib, sysconfig; print(pathlib.Path(sysconfig.get_path("platlib")) / "warp")')" && \
    test -f "$WARP_SP/__init__.py" && \
    for ext in /isaac-sim/extscache/omni.warp.core-*/warp; do \
        if [ -e "$ext" ] || [ -L "$ext" ]; then \
            rm -rf "$ext" && cp -a "$WARP_SP" "$ext" && test -d "$ext" && test ! -L "$ext" && test -f "$ext/__init__.py"; \
        fi; \
    done && \
    rm -rf /tmp/curobo /tmp/isaac-constraints.txt && \
    /isaac-sim/python.sh -c "import inspect, numpy, pathlib, torch, warp, isaaclab, curobo; from curobo.inverse_kinematics import InverseKinematics; assert numpy.__version__.startswith('1.26'), numpy.__version__; assert torch.__version__.startswith('2.7.0'), torch.__version__; assert warp.__version__.startswith('1.12.'), warp.__version__; assert 'module' in inspect.signature(warp.func).parameters; assert hasattr(warp, 'context') and hasattr(warp.types, 'array'); assert (pathlib.Path(curobo.__file__).parent / 'content/configs/task/ik/particle_ik.yml').is_file(); print('SIM_IMAGE_IMPORTS_OK:', numpy.__version__, torch.__version__, warp.__version__, pathlib.Path(warp.__file__).resolve())"

# Isaac Sim 5.1's pip_prebundle strips CUDA headers from nvidia-cuda-{nvrtc,runtime}-cu12;
# reinstall full wheels into site-packages so cuRobo's cuda.core/pathfinder finds nvrtc headers.
RUN /isaac-sim/python.sh -m pip install --no-cache-dir --force-reinstall --no-deps \
        nvidia-cuda-nvrtc-cu12 nvidia-cuda-runtime-cu12 && \
    /isaac-sim/python.sh -c "import cuda.pathfinder as pf; d = pf.find_nvidia_header_directory('nvrtc'); assert d, 'nvrtc headers missing'; print('NVRTC_HEADERS_OK:', d)"

RUN mkdir -p /opt/roborookie && \
    sed -i -E 's/^("isaaclab_(assets|tasks|mimic|rl)" = .*)/# \1/' /opt/IsaacLab/apps/isaaclab.python.headless.kit && \
    sed -i 's/^registryEnabled = true/registryEnabled = false/' /opt/IsaacLab/apps/isaaclab.python.headless.kit && \
    cat > /opt/roborookie/sim-python <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
export ISAACLAB_ROOT="${ISAACLAB_ROOT:-/opt/IsaacLab}"
export ROBOROOKIE_EXPERIENCE_KIT="${ROBOROOKIE_EXPERIENCE_KIT:-/opt/IsaacLab/apps/isaaclab.python.headless.rendering.kit}"
export ROBOROOKIE_ASSETS_DIR="${ROBOROOKIE_ASSETS_DIR:-/opt/roborookie/assets}"
export ISAAC_MDL_BASE_DIR="${ISAAC_MDL_BASE_DIR:-/isaac-sim/kit/mdl/core/Base}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/root/.cache}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-/root/.cache/nv}"
export WARP_CACHE_DIR="${WARP_CACHE_DIR:-/root/.cache/warp}"
export ACCEPT_EULA=Y
export OMNI_KIT_ACCEPT_EULA=YES
export OMNI_KIT_ALLOW_ROOT=1
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
export PYTHONPATH="/opt/roborookie/source${PYTHONPATH:+:${PYTHONPATH}}"
exec /isaac-sim/python.sh "$@"
EOF
RUN chmod 755 /opt/roborookie/sim-python

ENTRYPOINT []
CMD ["/opt/roborookie/sim-python", "--version"]
