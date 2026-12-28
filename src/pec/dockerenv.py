"""W5: Docker naming. Import this BEFORE `pec.nodes.reference` (it copies PREFIX at import).

Wave-1 code names containers, networks and images `pec-w3-*`. Parallel workers share one Docker, so a worker sets
PEC_DOCKER_PREFIX (W5 used `pec-w5-`) and every name this process creates starts with it. Unset: names stay as in
`sandbox.py`. The category-A image with the template's packages is `pec-sandbox-a` (sandbox/A/Dockerfile), the one category-A
image everywhere (not prefixed), or PEC_SANDBOX_IMAGE.
"""

import os

from pec import sandbox

if os.environ.get("PEC_DOCKER_PREFIX"):
    sandbox.PREFIX = os.environ["PEC_DOCKER_PREFIX"]
PREFIX = sandbox.PREFIX
SANDBOX_IMAGE = os.environ.get("PEC_SANDBOX_IMAGE", "pec-sandbox-a")
