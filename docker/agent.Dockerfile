# Strictly isolated RoboRookie Agent container (client-only: ZERO scenes, assets, or verifier).
# Runs RoboRookie's `nanobot-ai` harness and talks to `sim` solely over HTTP (http://sim:18900).
ARG BASE_IMAGE=python:3.12-slim
FROM ${BASE_IMAGE}

ARG PIP_INDEX_URL=https://pypi.org/simple

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/opt/roborookie-client

WORKDIR /workspace

RUN pip install --no-cache-dir -i "${PIP_INDEX_URL}" "nanobot-ai>=0.4.2"

# Copy ONLY protocol & nanobot harness (never scenes/, agent_env.py, verifier.py, or assets/)
RUN mkdir -p /opt/roborookie-client/roborookie
COPY roborookie/protocol.py /opt/roborookie-client/roborookie/protocol.py
COPY roborookie/nanobot_harness.py /opt/roborookie-client/roborookie/nanobot_harness.py
RUN printf '"""Client-only RoboRookie package (isolated container)."""\n__version__ = "1.0.0"\n' \
    > /opt/roborookie-client/roborookie/__init__.py
