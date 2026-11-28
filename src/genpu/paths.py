"""Filesystem locations used across GenPU.

Every script and job reads its default paths from here, so moving the project to another
machine means setting environment variables, not editing code:

    GENPU_DATA      project data: preprocessed shards, slices, geometry sidecars, checkpoints
    HF_HOME         Hugging Face cache holding the raw CERN/ColliderML-Release-1 download
    GENPU_DATA_DIR  directory the raw-shard loader globs (default: $HF_HOME)

The defaults are the original Princeton Della locations. See README.md ("Data").
"""
import os

GENPU_DATA = os.environ.get("GENPU_DATA", "/scratch/gpfs/IOJALVO/lv7805/genpu_data")
HF_HOME = os.environ.get("HF_HOME", "/scratch/gpfs/IOJALVO/lv7805/genpu_cache")
# The raw-shard loader prefers GENPU_DATA_DIR, then HF_HOME (same precedence as genpu.data).
GENPU_DATA_DIR = os.environ.get("GENPU_DATA_DIR", HF_HOME)
