# MultiMolecule
# Copyright (C) 2024-Present MultiMolecule

import subprocess
import sys


def test_import_preserves_rng():
    script = """
import torch
torch.manual_seed(42)
state = torch.get_rng_state()
import multimolecule.tokenisers
assert torch.equal(torch.get_rng_state(), state)
"""
    subprocess.run([sys.executable, "-c", script], check=True)
