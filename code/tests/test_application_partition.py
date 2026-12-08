"""Real compiler tests for variable boundaries and generated software validation."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verifier import verify_kernel


class ApplicationPartitionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.driver = self.root/'driver.cpp'
        self.driver.write_text('#include <stdio.h>\nvoid app(int a[4]);\nint main(){int a[4]={1,2,3,4};app(a);FILE*f=fopen("outputs.txt","w");for(int i=0;i<4;i++)fprintf(f,"%d\\n",a[i]);fclose(f);}')
        self.reference = self.root/'original.cpp'
        self.reference.write_text('void app(int a[4]){for(int i=0;i<4;i++)a[i]=(a[i]+1)*2;}')
        self.desc = self.root/'verify.json'
        self.desc.write_text(json.dumps({'sources':[str(self.driver)], 'candidate_sources':[str(self.driver)],
            'original_kernel':str(self.reference), 'original_top':'app', 'defines':[],
            'partition_mode':'application'}))

    def check(self, kernel, host, name='hw'):
        hw, sw = self.root/'hw.cpp', self.root/'sw.cpp'
        hw.write_text(kernel); sw.write_text(host)
        return verify_kernel(str(hw),name,str(self.desc),str(self.root/'check'),generated_host=str(sw))

    def test_two_different_legal_boundaries(self):
        for hw, sw in [
            ('void hw(int a[4]){for(int i=0;i<4;i++)a[i]++;}',
             'void hw(int a[4]);void app(int a[4]){hw(a);for(int i=0;i<4;i++)a[i]*=2;}'),
            ('void hw(int a[4]){for(int i=0;i<4;i++)a[i]*=2;}',
             'void hw(int a[4]);void app(int a[4]){for(int i=0;i<4;i++)a[i]++;hw(a);}')]:
            result=self.check(hw,sw)
            self.assertTrue(result.ok,result.detail)
            self.assertEqual(json.loads((self.root/'check/hw_execution.json').read_text())['calls'],1)

    def test_actual_generated_software_error_is_rejected(self):
        result=self.check('void hw(int a[4]){for(int i=0;i<4;i++)a[i]++;}',
                          'void hw(int a[4]);void app(int a[4]){hw(a);for(int i=0;i<4;i++)a[i]*=3;}')
        self.assertEqual(result.status,'mismatch',result.detail)

    def test_missing_hardware_call_is_rejected(self):
        result=self.check('void hw(int a[4]){}',self.reference.read_text())
        self.assertEqual(result.status,'partition_error')
        self.assertIn('never executed',result.detail)

    def test_decorative_hardware_call_is_rejected(self):
        result=self.check('void hw(int a[4]){}','void hw(int a[4]);'+self.reference.read_text().replace('{for','{hw(a);for'))
        self.assertEqual(result.status,'partition_error')
        self.assertIn('unchanged',result.detail)

    def test_incorrect_or_empty_hardware_is_rejected(self):
        result=self.check('void hw(int a[4]){}',
                          'void hw(int a[4]);void app(int a[4]){hw(a);for(int i=0;i<4;i++)a[i]*=2;}')
        self.assertFalse(result.ok)

    def test_repaired_or_final_kernel_is_rechecked_with_same_host(self):
        host='void hw(int a[4]);void app(int a[4]){hw(a);for(int i=0;i<4;i++)a[i]*=2;}'
        self.assertTrue(self.check('void hw(int a[4]){for(int i=0;i<4;i++)a[i]++;}',host).ok)
        self.assertFalse(self.check('void hw(int a[4]){for(int i=0;i<4;i++)a[i]+=2;}',host).ok)

    def test_generated_main_mode(self):
        d=json.loads(self.desc.read_text());d['candidate_sources']=[];self.desc.write_text(json.dumps(d))
        host=self.driver.read_text().replace('app(a);','hw(a);').replace('void app(int a[4]);','void hw(int a[4]);')
        result=self.check('void hw(int a[4]){for(int i=0;i<4;i++)a[i]=(a[i]+1)*2;}',host)
        self.assertTrue(result.ok,result.detail)

    def test_application_mode_cannot_silently_fall_back_without_host(self):
        result=verify_kernel(str(self.reference),'app',str(self.desc),str(self.root/'check'))
        self.assertEqual(result.status,'descriptor_error')

    def test_nonvoid_hardware_can_be_selected(self):
        result=self.check('int hw(int x){return x+1;}',
                          'int hw(int);void app(int a[4]){for(int i=0;i<4;i++)a[i]=hw(a[i])*2;}')
        self.assertTrue(result.ok,result.detail)

    def test_cpp_comments_and_literals_do_not_create_a_fake_top(self):
        result=self.check('// void hw(int x) {}\nconst char*s="void hw() {}";\nvoid hw(int a[4]){for(int i=0;i<4;i++)a[i]=(a[i]+1)*2;}',
                          'void hw(int a[4]);void app(int a[4]){hw(a);}')
        self.assertTrue(result.ok,result.detail)

    def test_explicit_pragma_top_cannot_fall_back_to_a_helper(self):
        import inject_pragmas
        with self.assertRaisesRegex(ValueError,'Requested HW top'):
            inject_pragmas.inject('void helper(int a[4]) {\nfor(int i=0;i<4;i++)a[i]++;\n}\n','missing_top')

    def test_dse_checks_the_actual_rewritten_input_before_hls(self):
        import ast
        root=Path(__file__).resolve().parents[1]
        tree=ast.parse((root/'src/util.py').read_text())
        function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='eval_design')
        calls={}
        for n in ast.walk(function):
            if isinstance(n,ast.Call) and isinstance(n.func,ast.Name):
                calls[n.func.id]=n.lineno
        self.assertLess(calls['intercept_and_update_c_code'],calls['verify_kernel'])
        self.assertLess(calls['verify_kernel'],calls['evaluate_with_bambu'])
        self.assertIn('SHARPE_HLS_TOP',ast.get_source_segment((root/'src/util.py').read_text(),function))

    def test_dse_source_repair_is_rejected_before_backend_call(self):
        import ast, os, re, shutil
        from unittest.mock import patch
        import bambu_evaluator
        root=Path(__file__).resolve().parents[1]
        tree=ast.parse((root/'src/util.py').read_text())
        function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='eval_design')
        input_file=self.root/'input.cpp';input_file.write_text('')
        host=self.root/'host.cpp'
        host.write_text('void hw(int a[4]);void app(int a[4]){hw(a);for(int i=0;i<4;i++)a[i]*=2;}')
        def intercept(response,path):
            Path(path).write_text('void hw(int a[4]){for(int i=0;i<4;i++)a[i]+=9;}')
        scope={'__file__':str(root/'src/util.py'),'os':os,'json':json,'re':re,'shutil':shutil,
               'Tuple':tuple,'Dict':dict,'List':list,'KERNEL_NAME':'top',
               'C_CODE_FILE':str(input_file),'_last_llm_output':'',
               '_translate_accel_to_hls':lambda text:text,'intercept_and_update_c_code':intercept}
        exec(compile(ast.Module(body=[function],type_ignores=[]),'util.py','exec'),scope)
        env={'SHARPE_VERIFY_DESCRIPTOR':str(self.desc),'SHARPE_GENERATED_HOST':str(host),
             'SHARPE_HLS_TOP':'hw','SHARPE_KERNEL_LANGUAGE':'c++'}
        with patch.dict(os.environ,env), patch.object(bambu_evaluator,'evaluate_with_bambu') as backend:
            result,warnings=scope['eval_design'](str(self.root/'dse'),'void hw(int a[4]){for(int i=0;i<4;i++)a[i]++;}',{},0)
        self.assertEqual(result,{})
        self.assertIn('functional verification failed',warnings[0])
        backend.assert_not_called()


if __name__=='__main__':unittest.main()
