# FreeHand + the drawing identifier's command line, in a container.
# Built from the repository root:  docker build -f freehand/Dockerfile -t drawid-freehand .
# The project's dependencies are installed here once; at run time `drawid` runs the source
# of the project copy mounted at /work (PYTHONPATH), so the agent runs the code it may change.
FROM python:3.12-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends git curl ca-certificates libgl1 libglib2.0-0 tesseract-ocr \
 && rm -rf /var/lib/apt/lists/*

ARG FREEHAND_SPEC=freehand-ai
RUN pip install --no-cache-dir "$FREEHAND_SPEC"

# dependencies only (Tesseract OCR and the cloud VLM clients; no PyTorch: the image stays small)
COPY pyproject.toml /src/pyproject.toml
COPY drawing_identifier /src/drawing_identifier
RUN pip install --no-cache-dir "/src[anthropic,openai,gemini]" pytesseract pytest \
 && pip uninstall -y drawing-identifier \
 && rm -rf /src

COPY freehand/entrypoint.sh /usr/local/bin/drawid-freehand
RUN chmod 755 /usr/local/bin/drawid-freehand \
 && printf '#!/bin/sh\nexec python -m drawing_identifier.cli "$@"\n' > /usr/local/bin/drawid \
 && chmod 755 /usr/local/bin/drawid

ENV FREEHAND_HOME=/freehand-home \
    PYTHONPATH=/work \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1
WORKDIR /work
ENTRYPOINT ["drawid-freehand"]
