FROM rust:1.83-bookworm AS xsv
RUN cargo install xsv --version 0.13.0 --locked --root /opt/xsv

FROM eclipse-temurin:21-jdk-jammy AS java

FROM python:3.12-slim-bookworm
COPY --from=java /opt/java/openjdk /opt/java/openjdk
COPY --from=xsv /opt/xsv/bin/xsv /usr/local/bin/xsv
ENV JAVA_HOME=/opt/java/openjdk \
    PATH=/opt/java/openjdk/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates coreutils gawk grep jq libgomp1 pandoc ripgrep sed \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 service
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu 'torch==2.9.1'
RUN pip install --no-cache-dir 'literegistry[bm25]==1.0.63'

WORKDIR /app
COPY pyproject.toml THIRD_PARTY_NOTICES ./
COPY dr_horizons ./dr_horizons
RUN pip install --no-cache-dir --no-deps .
# Keep the fork's eval dependencies isolated from Pyserini in the same CPU image.
RUN apt-get update && apt-get install -y --no-install-recommends git curl \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir uv==0.12.22 \
    && python -m venv /opt/eval
COPY requirements.txt ./
COPY install_scripts/install_prime_rl_fork.sh ./install_scripts/
RUN VIRTUAL_ENV=/opt/eval UV_NO_CACHE=1 ./install_scripts/install_prime_rl_fork.sh
COPY eval.sh ./
RUN UV_NO_CACHE=1 uv pip install --python /opt/eval/bin/python -r requirements.txt . \
    && /opt/eval/bin/python -c "from dr_horizons.eval.generate import generate; from dr_horizons.eval.grade import main"
ENV DR_HORIZONS_EVAL_PYTHON=/opt/eval/bin/python
USER service
EXPOSE 8000
HEALTHCHECK --interval=5s --timeout=5s --start-period=30m --retries=3 \
    CMD python -c "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/health', timeout=3).close()"
ENTRYPOINT ["python", "-m"]
CMD ["uvicorn", "dr_horizons.services.bm25_server:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
