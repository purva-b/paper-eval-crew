# Per-entry Reference image (spec 6.1 Reference). Built WITH network from the reference repo at its
# pinned commit; the build context is that checkout. Run later without network.
#   docker build -t pec-w3-ref-<entry> -f sandbox/reference/Dockerfile <checkout>
FROM python:3.12-slim
RUN useradd --create-home --uid 10001 pec
COPY . /src
# openai: Inspect's openai-api provider, which the harness uses to reach the proxy. Not the reference's dep.
RUN pip install --no-cache-dir /src openai && rm -rf /src/.git
# tiktoken fetches its encodings from the internet on first use; the run has no internet, so bake them in.
ENV TIKTOKEN_CACHE_DIR=/opt/tiktoken
RUN pip install --no-cache-dir tiktoken && python -c "import tiktoken; [tiktoken.get_encoding(e) for e in ('o200k_base', 'cl100k_base')]" && chmod -R a+rX /opt/tiktoken
ENV HOME=/home/pec PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 INSPECT_LOG_LEVEL=warning
USER 10001
WORKDIR /src
