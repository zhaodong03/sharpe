import json
from pathlib import Path
import tempfile
import unittest
from verifier import verify_kernel


class ExternalOracleTests(unittest.TestCase):
    def test_separate_reference_units_and_merged_candidate_are_compared(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            host=root/'host.c'
            host.write_text('#include <stdio.h>\nint kernel(int);int main(void){FILE*f=fopen("outputs.txt","w");for(int i=-3;i<4;i++)fprintf(f,"%d\\n",kernel(i));fclose(f);return 0;}')
            helper=root/'helper.c';helper.write_text('int helper(int x){return x*2;}')
            original=root/'original.c';original.write_text('int helper(int);int kernel(int x){return helper(x)+1;}')
            merged=root/'merged.c';merged.write_text('int helper(int x){return x*2;}int kernel(int x){return helper(x)+1;}')
            descriptor=root/'verify.json'
            descriptor.write_text(json.dumps({'name':'external','sources':[str(host),str(helper)],'candidate_sources':[str(host)],
                'original_kernel':str(original),'original_top':'kernel','compiler':'cc','std':'gnu99','defines':[],'cxxflags':['-x','c']}))
            result=verify_kernel(str(merged),'kernel',str(descriptor),work_dir=str(root/'pass'))
            self.assertTrue(result.ok,result.detail)
            merged.write_text('int kernel(int x){return 0;}')
            result=verify_kernel(str(merged),'kernel',str(descriptor),work_dir=str(root/'negative'))
            self.assertEqual(result.status,'mismatch')

    def test_packaged_host_honors_declared_numeric_tolerance(self):
        from host_integration import retain_and_verify_host
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);output=root/'output';output.mkdir()
            host=root/'host.c'
            host.write_text('#include <stdio.h>\ndouble kernel(double);int main(void){FILE*f=fopen("outputs.txt","w");fprintf(f,"%.17g\\n",kernel(2));fclose(f);return 0;}')
            original=root/'original.c';original.write_text('double kernel(double x){return x*2;}')
            candidate=output/'kernel.cpp';candidate.write_text('double kernel(double x){return x*2+1e-10;}')
            descriptor=root/'verify.json';descriptor.write_text(json.dumps({'name':'numeric','sources':[str(host)],
                'original_kernel':str(original),'original_top':'kernel','compiler':'cc','std':'gnu99',
                'defines':[],'cxxflags':['-x','c'],'abs_tol':1e-9}))
            result=retain_and_verify_host(str(descriptor),str(candidate),output,root/'integration')
            self.assertEqual(result['status'],'pass')

    def test_numeric_comparison_rejects_nonfinite_tokens(self):
        from verifier import _numeric_compare
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);g=root/'g';c=root/'c'
            g.write_text('1 nan 3');c.write_text('1 3')
            ok,detail=_numeric_compare(str(g),str(c),1e-6,1e-6)
            self.assertFalse(ok)
            self.assertIn('Nonfinite',detail)

    def test_explicit_missing_descriptor_is_a_failure(self):
        result=verify_kernel('unused','kernel','/no/such/sharpe/descriptor.json')
        self.assertEqual(result.status,'descriptor_error')
        self.assertFalse(result.ok)


if __name__=='__main__':unittest.main()
