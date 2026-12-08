"""CTC contract: estimate provenance, unknowns, and refinement decisions."""
import ast
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from partition_metrics import compute_partition_metrics, ctc_improvement, format_ctc_feedback


class CTCMetricsTests(unittest.TestCase):
    def metric(self, code='void k(float a[16]) {}', ops=64, **kwargs):
        return compute_partition_metrics(code, 'k', ops, **kwargs)

    def test_ratio_and_direction(self):
        old = self.metric()
        new = self.metric('void k(float a[8]) {}')
        self.assertEqual(old['boundary_bytes_B'], 64)
        self.assertEqual(old['ctc_bytes_per_op'], 1)
        self.assertEqual(new['ctc_bytes_per_op'], .5)
        self.assertTrue(ctc_improvement(new, old)[0])
        self.assertFalse(ctc_improvement(old, new)[0])
        self.assertFalse(ctc_improvement(new, old, .5)[0])

    def test_macro_dimensions_and_typedef_chain(self):
        m = self.metric('void k(const Item a[N][2], double out[4]) {}', ops=8,
                        headers_text='#define N 3\ntypedef unsigned short Base; typedef Base Item;')
        self.assertEqual(m['boundary_bytes_B'], 44)
        self.assertEqual(m['ctc_bytes_per_op'], 5.5)

    def test_unknown_is_not_one_element(self):
        for param in ['float *a', 'float a[N]', 'float a[]', 'float a[4][N]',
                      'float a[0]', 'float a[-1]', 'Mystery a[16]',
                      'float *a[4]', 'float (&a)[16]', 'void (*callback)(int)']:
            with self.subTest(param=param):
                m = self.metric(f'void k({param}, int known[4]) {{}}')
                self.assertIsNone(m['boundary_bytes_B'])
                self.assertIsNone(m['ctc_bytes_per_op'])
                self.assertEqual(m['classification'], 'unknown')
                self.assertIn('unresolved_interface', m['unknown_reasons'])

    def test_dimension_arithmetic_uses_c_integer_semantics(self):
        for dimension, elements in [('(5/2)*2', 4), ('2*3', 6), ('7+(-5%2)', 6)]:
            with self.subTest(dimension=dimension):
                m = self.metric(f'void k(float a[{dimension}]) {{}}')
                self.assertEqual(m['boundary_bytes_B'], 4 * elements)
        self.assertIsNone(self.metric('void k(float a[3**2]) {}')['ctc_bytes_per_op'])

    def test_pointer_typedef_is_not_primitive_payload(self):
        for header in ['typedef float *P;', 'typedef float *Ptr; typedef Ptr P;']:
            self.assertIsNone(self.metric('void k(P a) {}', headers_text=header)['ctc_bytes_per_op'])

    def test_integer_widths_and_hls_payload_model(self):
        m = self.metric('void k(unsigned long a[2], Bits b[3]) {}',
                        headers_text='typedef ap_uint<9> Bits;')
        self.assertEqual(m['boundary_bytes_B'], 22)
        self.assertIn('LP64', m['type_width_model'])

    def test_invalid_operation_estimates(self):
        for ops in [None, '', 0, -1, True, 1.5, '1.5', float('inf'), float('nan'), 'unknown']:
            with self.subTest(ops=ops):
                m = self.metric(ops=ops)
                self.assertIsNone(m['ctc_bytes_per_op'])
                self.assertIsNone(m['est_ops_W'])
        self.assertEqual(self.metric(ops='64')['ctc_bytes_per_op'], 1)

    def test_same_code_cannot_win_by_inflating_operations(self):
        original = self.metric('void k(float a[16]) { a[0] += 1; }')
        inflated = self.metric('void k ( float a [16] ) { /* new explanation */ a[0] += 1; }', 640)
        self.assertEqual(original['source_fingerprint'], inflated['source_fingerprint'])
        self.assertEqual(ctc_improvement(inflated, original), (False, 'operation_estimate_only'))

    def test_changed_workload_context_has_distinct_identity(self):
        code = 'void k(float a[N]) {}'
        old = self.metric(code, headers_text='#define N 16')
        new = self.metric(code, headers_text='#define N 32')
        self.assertNotEqual(old['source_fingerprint'], new['source_fingerprint'])

    def test_unknown_cannot_displace_known(self):
        known, unknown = self.metric(), self.metric('void k(float *a) {}')
        self.assertEqual(ctc_improvement(unknown, known), (False, 'unknown_ctc'))
        self.assertEqual(ctc_improvement(known, unknown), (True, 'first_available_estimate'))

    def test_comments_cannot_supply_a_type_or_dimension(self):
        m = self.metric('void k(Item a[N]) {}',
                        headers_text='// typedef float Item;\n/*\n#define N 16\n*/')
        self.assertIsNone(m['ctc_bytes_per_op'])

    def test_feedback_is_explicitly_estimated_and_unknown_safe(self):
        text = format_ctc_feedback(self.metric('void k(float *a) {}'))
        self.assertIn('ESTIMATED COMMUNICATION-TO-COMPUTATION', text)
        self.assertNotIn('MEASURED CTC', text)
        self.assertIn('unknown', text)
        self.assertIn('not modeled', text)
        self.assertIn('changing est_ops alone', text.lower())

    def test_actual_mapper_prompt_and_refinement_wiring(self):
        tree = ast.parse((ROOT/'sharpe.py').read_text())
        prompt = next(ast.literal_eval(n.value) for n in tree.body
                      if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and
                      t.id == '_MAPPER_BASE_SYSTEM_PROMPT' for t in n.targets))
        self.assertIn('MINIMIZE THE COMMUNICATION-TO-COMPUTATION', prompt)
        self.assertNotIn('compute-to-communication', prompt.lower())
        self.assertNotIn('MEASURED CTC', prompt)
        self.assertTrue(any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                            and n.func.id == 'ctc_improvement' for n in ast.walk(tree)))


if __name__ == '__main__':
    unittest.main()
