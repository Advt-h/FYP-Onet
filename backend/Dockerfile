# Backend image for a Hugging Face Docker Space (free "CPU basic" tier:
# 2 vCPU, 16 GB RAM). See DEPLOY.md at the repository root.
FROM python:3.11-slim

# Spaces run the container as uid 1000; build as that user too, so the model
# caches written at build time are the ones found at run time.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PRELOAD_MODELS=true
WORKDIR /home/user/app

# CPU-only torch first. The default PyPI wheel bundles ~2.5 GB of CUDA
# libraries a CPU Space can't use; with this installed, requirements.txt's
# torch pin is already satisfied and pip skips it.
COPY --chown=user requirements.txt .
RUN (pip install --user torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu \
     || pip install --user torch==2.13.0) \
 && pip install --user -r requirements.txt

COPY --chown=user . .

# Download CareerBERT and the certification NER model, and pre-compute the
# embedding cache for every catalog skill, at build time rather than on the
# first user's request. SECRET_KEY here only satisfies config import; the
# real one comes from the Space's secrets at run time.
RUN SECRET_KEY=build-time-only python scripts/deploy_warmup.py

EXPOSE 7860
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
