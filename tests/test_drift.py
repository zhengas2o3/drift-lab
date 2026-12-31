import math, random, subprocess, sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drift_lab.core import *
from drift_lab.core import psi_from_proportions, js_from_proportions, quantile, summary

class TestNumeric(unittest.TestCase):
    def test_identical_ks_zero(self): self.assertEqual(ks_statistic([1,2,3],[1,2,3]),0.0)
    def test_disjoint_ks_one(self): self.assertEqual(ks_statistic([1,2],[3,4]),1.0)
    def test_ks_known(self): self.assertAlmostEqual(ks_statistic([1,2,3,4],[3,4,5,6]),0.5)
    def test_ks_pvalue_identical(self): self.assertEqual(ks_pvalue(0,100,100),1.0)
    def test_ks_pvalue_small_for_large_d(self): self.assertLess(ks_pvalue(0.5,200,200),0.001)
    def test_wasserstein_shift(self): self.assertAlmostEqual(wasserstein1([0,1,2],[1,2,3]),1.0)
    def test_wasserstein_identical(self): self.assertEqual(wasserstein1([1,5,9],[9,1,5]),0.0)
    def test_wasserstein_unequal_n(self): self.assertAlmostEqual(wasserstein1([0],[0,2]),1.0)
    def test_psi_identical_near_zero(self):
        rng=random.Random(1); xs=[rng.gauss(0,1) for _ in range(2000)]
        self.assertLess(psi_numeric(xs,xs),1e-9)
    def test_psi_shift_large(self):
        rng=random.Random(1); a=[rng.gauss(0,1) for _ in range(2000)]; b=[rng.gauss(2,1) for _ in range(2000)]
        self.assertGreater(psi_numeric(a,b),0.25)
    def test_psi_label(self):
        self.assertEqual(psi_label(0.05),"stable"); self.assertEqual(psi_label(0.2),"moderate shift")
        self.assertEqual(psi_label(0.3),"significant shift")
    def test_js_identical(self): self.assertAlmostEqual(jensen_shannon([1,2,3],[1,2,3]),0.0)
    def test_js_bounds(self):
        v=jensen_shannon([0]*50,[10]*50); self.assertGreater(v,0.6); self.assertLessEqual(v,math.log(2)+1e-9)
    def test_js_props_disjoint(self): self.assertAlmostEqual(js_from_proportions([1,0],[0,1]),math.log(2))
    def test_quantile(self):
        self.assertEqual(quantile([0,10],0.5),5); self.assertEqual(quantile([1,2,3],0),1)
    def test_summary(self):
        s=summary([1,2,3,4]); self.assertEqual(s["n"],4); self.assertAlmostEqual(s["mean"],2.5)
        self.assertAlmostEqual(s["median"],2.5)
    def test_compare_keys(self):
        r=compare_numeric([1,2,3,4,5]*20,[2,3,4,5,6]*20)
        for k in ("ks_statistic","psi","wasserstein1","jensen_shannon","standardized_mean_difference"): self.assertIn(k,r)
        self.assertAlmostEqual(r["mean_shift"],1.0); self.assertAlmostEqual(r["wasserstein1"],1.0)
    def test_empty_raises(self):
        with self.assertRaises(ValueError): compare_numeric([],[1])
    def test_nonfinite_raises(self):
        with self.assertRaises(ValueError): ks_statistic([float("nan")],[1])
    def test_psi_props_zero(self): self.assertAlmostEqual(psi_from_proportions([0.5,0.5],[0.5,0.5]),0.0)

class TestCategorical(unittest.TestCase):
    def test_identical(self):
        r=compare_categorical(["a","b"]*50,["a","b"]*50)
        self.assertEqual(r["total_variation"],0.0); self.assertAlmostEqual(r["chi_square"],0.0)
    def test_shift(self):
        r=compare_categorical(["a"]*90+["b"]*10,["a"]*10+["b"]*90)
        self.assertAlmostEqual(r["total_variation"],0.8); self.assertGreater(r["chi_square"],100)
    def test_new_and_missing(self):
        r=compare_categorical(["a","b"],["a","c"])
        self.assertEqual(r["new_categories"],["c"]); self.assertEqual(r["missing_categories"],["b"])
    def test_df(self): self.assertEqual(compare_categorical(["a","b","c"],["a","b","c"])["degrees_of_freedom"],2)
    def test_empty_raises(self):
        with self.assertRaises(ValueError): compare_categorical([],["a"])

class TestCLI(unittest.TestCase):
    def run_cli(self,*args):
        root=Path(__file__).resolve().parents[1]
        return subprocess.run([sys.executable,"-m","drift_lab",*args],cwd=root,capture_output=True,text=True)
    def test_demo(self):
        r=self.run_cli("demo","--n","200"); self.assertEqual(r.returncode,0,r.stderr); self.assertIn("psi",r.stdout)
    def test_demo_json(self):
        import json; r=self.run_cli("--json","demo","--n","200")
        # first line is demo banner; json starts after
        data=json.loads(r.stdout[r.stdout.index("{"):]); self.assertIn("ks_statistic",data)
    def test_numeric_examples(self):
        r=self.run_cli("numeric","examples/reference.csv","examples/current.csv","--column","value")
        self.assertEqual(r.returncode,0,r.stderr); self.assertIn("wasserstein1: 0.5",r.stdout)

if __name__=="__main__": unittest.main()
