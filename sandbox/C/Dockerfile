# Category C sandbox: runs `inspect eval`, pytest and C1/C2 checks (spec 7.0). Build:
#   docker build -t pec-sandbox-c -f sandbox/C/Dockerfile sandbox/C
# Category C: tool agent without code execution (Inspect `react` + tool stubs run in the eval process). No bash/python tools, no nested Docker; no extra packages.
FROM python:3.12-slim
RUN useradd --create-home --uid 10001 pec
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt && rm /tmp/requirements.txt
# tiktoken fetches its encodings from the internet on first use (mockllm and token counting hit it);
# the sandbox has no internet, so bake them in.
ENV TIKTOKEN_CACHE_DIR=/opt/tiktoken
RUN python -c "import tiktoken; [tiktoken.get_encoding(e) for e in ('o200k_base', 'cl100k_base')]" && chmod -R a+rX /opt/tiktoken
ENV HOME=/home/pec PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 INSPECT_LOG_LEVEL=warning
USER 10001
WORKDIR /work
