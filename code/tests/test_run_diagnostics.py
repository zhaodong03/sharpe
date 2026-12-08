import csv
import ast
import re
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run_full_sharpe as driver
import bambu_evaluator as evaluator
import sharpe
import inject_pragmas


class RunIsolationTests(unittest.TestCase):
    def test_old_better_result_cannot_contaminate_new_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = root / '3d-rendering/work_old'
            old.mkdir(parents=True)
            (old / 'results.csv').write_text('cycles\n12\n')

            def fake_run(cmd, **kwargs):
                if cmd[0] == 'docker':
                    return subprocess.CompletedProcess(cmd, 0)
                fresh = Path(kwargs['env']['WORK_DIR']) / 'work_new'
                fresh.mkdir()
                (fresh / 'results.csv').write_text('cycles,status\n60,success\n1,failed\n')
                return subprocess.CompletedProcess(cmd, 0)

            with patch.object(driver, 'OUT_ROOT', tmp), \
                 patch.object(driver, 'REPO_ROOT', tmp), \
                 patch.object(driver.ra, 'stage_headers', return_value=([], {})), \
                 patch.object(driver.ra, 'unstage_headers'), \
                 patch.object(driver.subprocess, 'run', side_effect=fake_run):
                row = driver.run_one('3d-rendering', False)
            self.assertEqual(row['cycles'], '60')
            self.assertEqual((old / 'results.csv').read_text(), 'cycles\n12\n')

    def test_failed_run_without_new_results_has_no_old_qor(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = Path(tmp) / '3d-rendering/work_old'
            old.mkdir(parents=True)
            (old / 'results.csv').write_text('cycles\n12\n')
            with patch.object(driver, 'OUT_ROOT', tmp), \
                 patch.object(driver, 'REPO_ROOT', tmp), \
                 patch.object(driver.ra, 'stage_headers', return_value=([], {})), \
                 patch.object(driver.ra, 'unstage_headers'), \
                 patch.object(driver.subprocess, 'run', return_value=subprocess.CompletedProcess([], 1)):
                row = driver.run_one('3d-rendering', False)
            self.assertFalse(row['synthesizable'])
            self.assertEqual(row['cycles'], '')


class DiagnosticsTests(unittest.TestCase):
    def test_repair_call_guard_ignores_comments_and_literals_but_rejects_calls(self):
        source = '// Approximate exp(x)\n/* exp(y) */\nconst char *s="exp(z)";\ndouble f(double x){return hls_exp(x);}'
        self.assertFalse(sharpe._calls_intrinsic(source, 'exp'))
        self.assertTrue(sharpe._calls_intrinsic(source+'\ndouble g(double x){return std::exp (x);}', 'exp'))

    def test_exhausted_search_space_does_not_count_current_point_as_unexplored(self):
        tree = ast.parse((ROOT/'src/explorer.py').read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Explorer')
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'get_info')
        scope={}
        exec(compile(ast.Module(body=[method],type_ignores=[]),'explorer.py','exec'),scope)
        from types import SimpleNamespace
        fake=SimpleNamespace(ds_config={'P':[1,2,4,8]},pragma_names=['P'],
                             load_history=lambda design,pragma:{'2':{},'4':{},'8':{}})
        self.assertEqual(scope['get_info'](fake,{'P':'1'})['remaining space'],0)

    def test_new_space_searches_only_supported_unroll_options(self):
        source = ('void f(int a[8]) {\n'
                  'LOOP: for(int i=0;i<8;i++) a[i]++;\n}\n')
        annotated, space = inject_pragmas.inject(source, kernel_name='f')
        self.assertEqual(list(space), ['__PARA__L0'])
        self.assertNotIn('PIPELINE', annotated)
        self.assertEqual(space['__PARA__L0']['default'], 1)

    def test_legacy_pipeline_is_rejected_but_off_remains_compatible(self):
        tree = ast.parse((ROOT / 'src/util.py').read_text())
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                        and n.name == '_translate_accel_to_hls')
        scope = {'re': re}
        exec(compile(ast.Module(body=[function], type_ignores=[]), 'util.py', 'exec'), scope)
        translate = scope['_translate_accel_to_hls']
        for option in ('', 'flatten'):
            with self.assertRaisesRegex(ValueError, 'Unsupported loop pipeline'):
                translate(f'#pragma ACCEL PIPELINE {option}\nfor (;;) {{}}\n')
        self.assertEqual(translate('#pragma ACCEL PIPELINE off\nfor (;;) {}\n'),
                         'for (;;) {}\n')

    def test_translated_unroll_is_after_label_and_preserves_goto_target(self):
        # Importing src/util.py also parses CLI flags and creates DSE work dirs.
        # Load just this pure transformation to avoid those unrelated effects.
        tree = ast.parse((ROOT / 'src/util.py').read_text())
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                        and n.name == '_translate_accel_to_hls')
        scope = {'re': re}
        exec(compile(ast.Module(body=[function], type_ignores=[]), 'util.py', 'exec'), scope)
        source = ('void f(int a[8]) {\n#pragma ACCEL PARALLEL FACTOR=2\n'
                  'TRIANGLES: for(int i=0;i<8;i++) a[i]++;\n}\n')
        result = scope['_translate_accel_to_hls'](source)
        self.assertIn('TRIANGLES:\n#pragma HLS unroll factor=2\nfor(', result)
        self.assertEqual(result.count('TRIANGLES:'), 1)
        self.assertEqual(scope['_translate_accel_to_hls'](result), result)

    def test_published_kernel_is_actual_best_input_not_raw_mapper_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw, best, host = root/'raw.cpp', root/'best.c', root/'host.cpp'
            raw.write_text('void probe() { /* raw */ }')
            best.write_text('void probe() { /* synthesized repair */ }')
            host.write_text('int main() {}')
            with patch.object(sharpe, 'OUTPUT_DIR', str(root/'output')), \
                 patch.object(sharpe, 'HW_KERNEL_RAW', str(raw)), \
                 patch.object(sharpe, 'SW_HOST_RAW', str(host)), \
                 patch.object(sharpe, 'KERNEL_READY_CPP', str(root/'missing.cpp')), \
                 patch.object(sharpe, 'KERNEL_READY_JSON', str(root/'missing.json')):
                sharpe.save_outputs({'hw_kernel_name': 'probe'}, str(best))
            self.assertEqual((root/'output/probe.cpp').read_bytes(), best.read_bytes())
            self.assertEqual((root/'output/probe_raw.cpp').read_bytes(), raw.read_bytes())

    def test_cpp_mangled_top_is_resolved_without_selecting_helper(self):
        report = ("Scheduling Information of function helper:\n"
                  "Number of control steps: 12\nTime to perform scheduling\n"
                  "Scheduling Information of function _Z9cpp_probePi:\n"
                  "Number of control steps: 91\nTime to perform scheduling\n")
        result=evaluator.parse_bambu_report(report,'cpp_probe')
        self.assertEqual(result['cycles'],91)
        self.assertEqual(result['report_function'],'_Z9cpp_probePi')
        self.assertEqual(result['top_function'],'cpp_probe')

    def test_nonfinite_top_area_does_not_fall_back_to_helper(self):
        report = ("Module binding information of function helper:\n"
                  "Total estimated area: 263\nTime to perform module binding\n"
                  "Module binding information of function probe:\n"
                  "Total estimated area: inf\nEstimated number of DSPs: 192\n"
                  "Time to perform module binding\n")
        result = evaluator.parse_bambu_report(report, 'probe')
        self.assertIsNone(result['estimated_area'])
        self.assertEqual(result['area_report'], 'inf')
        self.assertEqual(result['dsps'], 192)

    def test_static_helper_cycles_are_not_top_latency(self):
        report = ("State Transition Graph Information of function helper:\n"
                  "  Maximum number of cycles 12\nTime to perform creation\n"
                  "Scheduling Information of function probe:\n"
                  "  Number of control steps: 91\nTime to perform scheduling\n"
                  "State Transition Graph Information of function probe:\n"
                  "  Number of states: 95\nTime to perform creation\n")
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'top.c'
            source.write_text('void probe() {}')
            with patch.object(evaluator.subprocess, 'run', return_value=subprocess.CompletedProcess([], 0, '', report)):
                result = evaluator.evaluate_with_bambu(str(source), 'probe')
            self.assertEqual(result['cycles'], 91)
            self.assertEqual(result['latency_source'], 'control_steps')
            self.assertIsNone(result['static_max_cycles'])

    def test_bambu_failure_preserves_both_streams_and_exit_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'top.c'
            source.write_text('void probe() {}')
            result = subprocess.CompletedProcess([], 1, 'compiler progress', 'pragma rejected')
            with patch.object(evaluator.subprocess, 'run', return_value=result):
                metrics = evaluator.evaluate_with_bambu(str(source), 'probe')
            self.assertEqual(metrics['status'], 'failed')
            self.assertEqual((Path(tmp) / 'bambu.stdout.log').read_text(), result.stdout)
            self.assertEqual((Path(tmp) / 'bambu.stderr.log').read_text(), result.stderr)
            self.assertEqual(json.loads((Path(tmp) / 'bambu.invocation.json').read_text())['returncode'], 1)

    def test_partial_failures_are_saved_on_successful_dse_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = subprocess.CompletedProcess([], 0, 'baseline OK\npoint 1 failed', 'compiler diagnostic')
            with patch.dict(os.environ, {'WORK_DIR': tmp}), \
                 patch.object(sharpe.subprocess, 'run', return_value=result):
                success, _ = sharpe.run_llm_dse(1)
            self.assertTrue(success)
            self.assertEqual(next(Path(tmp).rglob('*.stdout.log')).read_text(), result.stdout)
            self.assertEqual(next(Path(tmp).rglob('*.stderr.log')).read_text(), result.stderr)

    def test_timeout_preserves_partial_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {'WORK_DIR': tmp}), \
                 patch.object(sharpe.subprocess, 'run', side_effect=subprocess.TimeoutExpired([], 1, output=b'partial', stderr=b'timed out')):
                success, _ = sharpe.run_llm_dse(1)
            self.assertFalse(success)
            self.assertEqual(next(Path(tmp).rglob('*.stdout.log')).read_text(), 'partial')


if __name__ == '__main__':
    unittest.main()
