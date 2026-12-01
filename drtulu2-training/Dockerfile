# Build the pinned CUDA base with ./install_scripts/build_docker.sh.
FROM drtulu2-prime-rl:171c669da
COPY --chown=appuser:appuser drtulu2-client/pyproject.toml /tmp/client/
COPY --chown=appuser:appuser drtulu2-client/drtulu2/ /tmp/client/drtulu2/
RUN uv pip install --python /app/.venv/bin/python --no-deps /tmp/client && \
    uv pip install --python /app/.venv/bin/python literegistry-tool-client==0.1.2
COPY drtulu2-training/data/ /opt/drtulu2/data/
COPY drtulu2-training/configs/ /opt/drtulu2/configs/
COPY drtulu2-training/run_training.sh /usr/local/bin/run_training.sh
