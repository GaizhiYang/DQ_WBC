"""Reuse the previous 1,800-scene V4 evaluator, optionally masking feedback only at inference."""
import sys, os, runpy
from pathlib import Path
sys.path.insert(0, str(Path.cwd()/'DQ_high-level'))
import eval_level03_multi
from modules.hybrid_grasp import HybridGraspMixin
key = os.environ['TEST_KEY']
original = HybridGraspMixin._read_feedback
def masked(self, post):
    assert self.execution_feedback == 'both'
    v, base = original(self, post)
    if key in ('NoR', 'Zero'):
        v[:, :3] = 0
    if key in ('NoJ', 'Zero'):
        v[:, 3:] = 0
    return v, base
HybridGraspMixin._read_feedback = masked
runpy.run_path(str(Path('doc/assets/wide_v4_20261222/probe.py').resolve()), run_name='__main__')
