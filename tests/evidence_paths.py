"""Generated test artifacts never overwrite historical delivery evidence."""
import os, uuid
from pathlib import Path

PROJECT=Path(__file__).resolve().parents[2]
ROOT=Path(os.getenv('TEST_EVIDENCE_ROOT',str(PROJECT/'docs/test-runs'/uuid.uuid4().hex))).resolve()

def artifact_dir(name):
    folder=(ROOT/name).resolve()
    if ROOT not in folder.parents:
        raise ValueError('Test artifact path must stay under this run')
    folder.mkdir(parents=True,exist_ok=True)
    return folder
