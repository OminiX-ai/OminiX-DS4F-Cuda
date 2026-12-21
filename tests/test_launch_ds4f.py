"""No GPU. Inspect the command and import roots passed to a recording interpreter."""
from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent / "OminiX-ds4f-SGLang-base"


class LaunchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        p = Path(tmp.name)
        (p / "config.json").write_text("{}")
        binary = p / "capture"
        binary.write_text("""#!/usr/bin/env python3
import json, os, sys
print(json.dumps([os.getcwd(), os.environ['PYTHONPATH'].split(':')[0], sys.argv[1:],
    os.environ.get('SGLANG_ENABLE_PCIE_IPC_ALLREDUCE'), os.environ.get('NCCL_P2P_READ_ENABLE'),
    os.environ.get('SGLANG_INT8_AG_ALLREDUCE_MIN_TOKENS'),
    os.environ.get('NCCL_P2P_LEVEL'), os.environ.get('NCCL_IB_DISABLE'), os.environ.get('NCCL_IB_HCA'),
    {k: os.environ.get(k) for k in (
        'SGLANG_ENABLE_MAXQ_SERVER_CONFIG_FALLBACK',
        'SGLANG_OPT_SM120_MHC_BF16X3',
        'SGLANG_OPT_SM120_WOA_TRITON_MXFP8',
        'SGLANG_OPT_SM120_TARGET_LM_HEAD_MXFP8',
        'SGLANG_ENABLE_SM120_ROUTED_MXFP8_GATHER',
        'SGLANG_SM120_ROUTED_MXFP8_FUSED_PACK',
        'SGLANG_ENABLE_OASP_KV_PIN',
    )}]))
""")
        binary.chmod(0o700)
        self.env = dict(os.environ, DEEPSEEK_MODEL_PATH=str(p), SGLANG_PYTHON=str(binary),
                        SGLANG_INT8_AG_ALLREDUCE_MIN_TOKENS="769", NCCL_IB_HCA="mlx5_0",
                        PYTHONDONTWRITEBYTECODE="1")
        self.env.pop("DEEPSEEK_PROJECT_ROOT", None)
        self.env.pop("SGLANG_BASE_ROOT", None)

    def launch(self, *args):
        return json.loads(subprocess.check_output(args, env=self.env, cwd="/tmp"))

    def test_optimized_and_base_are_distinct(self):
        for option, expected, port in [("opt", ROOT/"sglang-opt", "31010"), ("base", BASE/"upstream/main", "31000")]:
            with self.subTest(option=option):
                cwd, pythonpath, argv, ar, read, int8, p2p, ib_dis, ib_hca, sm120 = self.launch(
                    sys.executable, ROOT/"scripts/start_ds4f.py", "--engine", option)
                self.assertEqual((cwd, pythonpath), (str(expected), str(expected/"python")))
                self.assertEqual(argv[argv.index("--port")+1],port)
                self.assertIn("--enable-cache-report",argv)
                self.assertEqual(argv[argv.index("--tp")+1],"8")
                self.assertEqual(argv[argv.index("--ep-size")+1],"8")
                self.assertEqual(argv[argv.index("--cuda-graph-max-bs-prefill")+1],
                                 argv[argv.index("--chunked-prefill-size")+1])
                self.assertGreaterEqual(int(argv[argv.index("--cuda-graph-prefill-max-context")+1]),8192)
                for key,val in [("--cuda-graph-backend-prefill","breakable"),("--cuda-graph-backend-decode","full"),("--speculative-algorithm","DSPARK")]:
                    self.assertEqual(argv[argv.index(key)+1],val)
                self.assertFalse(any(a.startswith("--disable-") for a in argv))
                self.assertEqual([ar, read, int8], [None, None, None])
                self.assertEqual([p2p, ib_dis, ib_hca], ["NODE", "1", None])
                self.assertTrue(all(v is None for v in sm120.values()))

    def test_dp_engram_changes_only_lookup(self):
        cmd=[sys.executable,ROOT/"scripts/start_ds4f.py","--engine","base","--seed","1214",
             "--phase1-graphs","--attention-dp","8","--dp-lm-head"]
        default=self.launch(*cmd)[2]
        pos=default.index("--engram-config")+1
        cpu={"placement":"cpu","replication":"per_node"}
        self.assertEqual(json.loads(default[pos]),cpu)
        self.assertEqual(self.launch(*cmd,"--engram-lookup","auto")[2],default)
        for name in ("all_reduce","all_to_all","reduce_scatter"):
            got=self.launch(*cmd,"--engram-lookup",name)[2]
            self.assertEqual(json.loads(got[pos]),dict(cpu,lookup=name))
            got[pos]=default[pos]
            self.assertEqual(got,default)

    def test_invalid_dp_engram_combinations(self):
        for flags,why in [(["--attention-dp","8"],"DSpark with Attention DP"),
                          (["--engram-lookup","all_to_all"],"requires Attention DP"),
                          (["--engram-lookup","reduce_scatter"],"requires Attention DP")]:
            p=subprocess.run([sys.executable,ROOT/"scripts/start_ds4f.py","--engine","base",*flags],
                             env=self.env,text=True,capture_output=True)
            self.assertEqual(p.returncode,2)
            self.assertIn(why,p.stderr)

    def test_fixed_seed_on_both_engines(self):
        for engine in ['opt','base']:
            argv=self.launch(sys.executable,ROOT/'scripts/start_ds4f.py','--engine',engine,
                             '--phase1-graphs','--seed','1214')[2]
            self.assertEqual(argv[argv.index('--random-seed')+1],'1214')
            self.assertIn('DSPARK',argv)
            self.assertFalse(any(k.startswith('--disable-') for k in argv))

    def test_fixed_prefill_shapes(self):
        for engine in ['opt','base']:
            for size in (4096,8192):
                argv=self.launch(sys.executable,ROOT/"scripts/start_ds4f.py","--engine",engine,
                    "--phase1-graphs","--chunk",str(size))[2]
                shapes=list(map(int,argv[argv.index('--cuda-graph-bs-prefill')+1:]))
                self.assertEqual(shapes,sorted(set(shapes)))
                self.assertEqual(shapes[-1],size)
                self.assertTrue({6,12,17,37,40,52,92,96,133,142,174,193,256,338,340,512,4096}.issubset(shapes))

    def test_optional_a05(self):
        result = self.launch(sys.executable,ROOT/"scripts/start_ds4f.py","--engine","base","--a05")
        self.assertEqual(result[3:6],["1","1",None])

    def test_nccl_sys_p2p_blocked_by_default(self):
        p = subprocess.run([sys.executable, ROOT/"scripts/start_ds4f.py", "--engine", "opt", "--p2p-level", "SYS"],
                           env=self.env, text=True, capture_output=True)
        self.assertEqual(p.returncode, 2)
        self.assertIn("NCCL_P2P_LEVEL=SYS", p.stderr)
        res = self.launch(sys.executable, ROOT/"scripts/start_ds4f.py", "--engine", "opt",
                          "--p2p-level", "SYS", "--allow-unsafe-sys-p2p")
        self.assertEqual(res[6:9], ["SYS", "1", None])

    def test_sm120_opt_profile_tp8_and_dp8(self):
        # Rejected on baseline B0
        p = subprocess.run([sys.executable, ROOT/"scripts/start_ds4f.py", "--engine", "base", "--sm120-opt-profile"],
                           env=self.env, text=True, capture_output=True)
        self.assertEqual(p.returncode, 2)
        self.assertIn("B0 cannot load candidate options", p.stderr)

        # TP8 opt-profile enables universal kernels + per_numa_vmm, keeps TP8 lm_head BF16
        res_tp = self.launch(sys.executable, ROOT/"scripts/start_ds4f.py", "--engine", "opt", "--sm120-opt-profile")
        argv_tp, sm120_tp = res_tp[2], res_tp[9]
        engram_tp = json.loads(argv_tp[argv_tp.index("--engram-config") + 1])
        self.assertEqual(engram_tp["replication"], "per_numa_vmm")
        self.assertEqual(sm120_tp["SGLANG_OPT_SM120_WOA_TRITON_MXFP8"], "1")
        self.assertEqual(sm120_tp["SGLANG_OPT_SM120_MHC_BF16X3"], "1")
        self.assertEqual(sm120_tp["SGLANG_ENABLE_OASP_KV_PIN"], "1")
        self.assertIsNone(sm120_tp["SGLANG_OPT_SM120_TARGET_LM_HEAD_MXFP8"])
        self.assertIsNone(sm120_tp["SGLANG_ENABLE_SM120_ROUTED_MXFP8_GATHER"])

        # DP8 opt-profile additionally activates MXFP8 lm_head & fused routed MXFP8 gather
        res_dp = self.launch(sys.executable, ROOT/"scripts/start_ds4f.py", "--engine", "opt",
                             "--attention-dp", "8", "--dp-lm-head", "--sm120-opt-profile")
        sm120_dp = res_dp[9]
        self.assertEqual(sm120_dp["SGLANG_OPT_SM120_TARGET_LM_HEAD_MXFP8"], "1")
        self.assertEqual(sm120_dp["SGLANG_ENABLE_SM120_ROUTED_MXFP8_GATHER"], "1")
        self.assertEqual(sm120_dp["SGLANG_SM120_ROUTED_MXFP8_FUSED_PACK"], "1")

    def test_dev_4gpu_mode(self):
        res = self.launch(sys.executable, ROOT/"scripts/start_ds4f.py", "--engine", "opt",
                          "--dev-4gpu", "--attention-dp", "4", "--dp-lm-head", "--sm120-opt-profile")
        argv, sm120 = res[2], res[9]
        self.assertEqual(argv[argv.index("--tp") + 1], "4")
        self.assertEqual(argv[argv.index("--ep-size") + 1], "4")
        self.assertEqual(argv[argv.index("--attn-dp-size") + 1], "4")
        self.assertEqual(argv[argv.index("--mem-fraction-static") + 1], "0.92")
        self.assertEqual(sm120["SGLANG_OPT_SM120_TARGET_LM_HEAD_MXFP8"], "1")
        self.assertEqual(sm120["SGLANG_ENABLE_SM120_ROUTED_MXFP8_GATHER"], "1")
        p = subprocess.run([sys.executable, ROOT/"scripts/start_ds4f.py", "--engine", "opt",
                            "--dev-4gpu", "--attention-dp", "8", "--dp-lm-head"],
                           env=self.env, text=True, capture_output=True)
        self.assertEqual(p.returncode, 2)
        self.assertIn("--dev-4gpu supports --attention-dp up to 4", p.stderr)

    def test_phase1_model_identity(self):
        manifest = json.loads((ROOT/"configs/models/1214.json").read_text())
        self.assertEqual(manifest["checkpoint"], "deepseek-ai/DeepSeek-V4.1-Flash-1214")
        for engine, options in [("base", []), ("opt", []), ("opt", ["--ipc"])]:
            with self.subTest(engine=engine, options=options):
                cwd, pythonpath, args, *_ = self.launch(
                    sys.executable, ROOT/"scripts/start_ds4f.py",
                    "--engine", engine, "--phase1-graphs", *options)
                tree = BASE/"upstream/main" if engine == "base" else ROOT/"sglang-opt"
                self.assertEqual((cwd, pythonpath), (str(tree), str(tree/"python")))
                self.assertEqual(args[args.index("--tp")+1], "8")
                self.assertEqual(args[args.index("--ep-size")+1], "8")
                self.assertEqual(args[args.index("--served-model-name")+1], manifest["checkpoint"])
                self.assertEqual(Path(args[args.index("--model-path")+1]),
                                 Path(self.env["DEEPSEEK_MODEL_PATH"]).resolve())

    def test_1214_controls(self):
        cmd = (sys.executable, ROOT/"scripts/start_ds4f.py")
        args = self.launch(*cmd)[2]
        self.assertEqual(args[args.index("--served-model-name")+1], "deepseek-ai/DeepSeek-V4.1-Flash-1214")
        self.assertEqual(args[args.index("--speculative-algorithm")+1], "DSPARK")
        self.assertEqual(args[args.index("--speculative-dspark-block-size")+1], "5")
        for field in ("--disable-radix-cache", "--disable-prefill-cuda-graph", "--disable-decode-cuda-graph"):
            self.assertNotIn(field, args)
        args = self.launch(*cmd, "--dspark", "3")[2]
        self.assertEqual(args[args.index("--speculative-dspark-block-size")+1], "3")
