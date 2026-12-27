# W5: category-A sandbox plus the packages the eval template imports (inspect-evals-utils, pytest).
# Build: docker build -t pec-w5-sandbox-a -f sandbox/w5/Dockerfile sandbox/w5   (needs the pec-w3-sandbox-a image)
FROM pec-w3-sandbox-a
USER root
RUN pip install --no-cache-dir "inspect-evals-utils[huggingface]==0.3.0" pytest
USER 10001
