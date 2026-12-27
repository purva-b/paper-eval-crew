"""W5: Docker naming for this build. Import this BEFORE `pec.nodes.reference` (it copies PREFIX at import).

Wave-1 code names containers, networks and images `pec-w3-*`. Worker W5 uses `pec-w5-*` so parallel workers
on one Docker never touch each other's objects (BUILD_BRIEF2). Override with PEC_DOCKER_PREFIX.
"""

import os

from pec import sandbox

PREFIX = os.environ.get("PEC_DOCKER_PREFIX", "pec-w5-")
sandbox.PREFIX = PREFIX
SANDBOX_IMAGE = os.environ.get("PEC_SANDBOX_IMAGE", f"{PREFIX}sandbox-a")
