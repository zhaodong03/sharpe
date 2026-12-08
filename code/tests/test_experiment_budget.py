import json
import os
from pathlib import Path
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
from experiment_budget import reserve

class TrialBudgetTests(unittest.TestCase):
    def test_concurrent_reservations_cannot_exceed_trial_cap(self):
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, {'WORK_DIR':d,'SHARPE_TRIAL_BUDGET_DIR':d,'SHARPE_TRIAL_HLS_CAP':'7'}):
            with ThreadPoolExecutor(max_workers=8) as pool:
                admitted=list(pool.map(lambda _:reserve('hls'),range(40)))
            self.assertEqual(sum(admitted),7)
            self.assertEqual(json.loads((Path(d)/'trial_budget.json').read_text())['hls'],7)
    def test_exhausted_hls_budget_never_launches_docker(self):
        from bambu_evaluator import evaluate_with_bambu
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, {'WORK_DIR':d,'SHARPE_TRIAL_BUDGET_DIR':d,'SHARPE_TRIAL_HLS_CAP':'1'}):
            self.assertTrue(reserve('hls'))
            with patch('bambu_evaluator.subprocess.run') as run:
                result=evaluate_with_bambu('unused.c','top')
                self.assertEqual(result['failure_category'],'budget_exhausted')
                run.assert_not_called()
