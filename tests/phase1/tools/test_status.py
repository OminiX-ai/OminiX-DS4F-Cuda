"""Test read-only status and service commands. The fake systemctl never touches a service."""
import os
from pathlib import Path
import runpy
import signal
import subprocess
import tempfile
import unittest

M=Path(__file__).resolve().parents[3]
classify=runpy.run_path(str(M/'.agents/skills/ds4f-cuda-run/scripts/status.py'))['classify']


class StatusTests(unittest.TestCase):
    def test_observations(self):
        s=dict(own_compute=list(range(8)),other_compute=[])
        for phase,proc,engine,gpus,expected in [
            ("RUNNING","S",44,s,"EIGHT_OWNED"),("RUNNING","T",44,s,"DISPATCH_STOPPED"),
            ("RUNNING","",0,s,"DISPATCH_UNAVAILABLE"),
            ("RUNNING","S",44,s|{"other_compute":[7]},"GPU_CONFLICT"),
            ("RUNNING","S",44,s|{"own_compute":[3]},"CHECK_ENGINE_OR_LOADING"),
            ("REVIEW","",0,s,"REVIEW"),("BLOCKED","",0,s,"BLOCKED"),("WAIT_GPU","S",0,s,"WAIT_GPU")]:
            self.assertEqual(classify(phase,proc,engine,gpus),expected)

    @unittest.skipUnless(Path('/proc/self/stat').exists(),'Linux-only process state')
    def test_service_resume(self):
        with tempfile.TemporaryDirectory() as base:
            tmp=Path(base)
            stub=tmp/'systemctl'
            stub.write_text('#!/bin/bash\necho "$@" >> "$LOG"\nif [[ $2 == show ]];then echo "$TEST_PID";fi\n')
            stub.chmod(0o700)
            log=tmp/'actions'
            child=subprocess.Popen(['sleep','30'])
            def action(name,pid):
                log.write_text('')
                env=dict(os.environ,TEST_PID=str(pid),LOG=str(log),PATH=base+':'+os.environ['PATH'])
                subprocess.run(['bash',str(M/'ops/phase1/services.sh'),'g1',name],env=env,check=True,timeout=6)
                return log.read_text()
            try:
                self.assertNotIn('SIGCONT',action('resume',child.pid))
                child.send_signal(signal.SIGSTOP)
                os.waitpid(child.pid,os.WUNTRACED)
                self.assertIn('--kill-whom=main --signal=SIGCONT omx-plan',action('resume',child.pid))
                self.assertNotIn('SIGCONT',action('start',child.pid))
                self.assertIn('stop omx-recheck omx-plan',action('pause',child.pid))
                self.assertNotIn('SIGCONT',action('resume',0))
            finally:
                child.kill()
                child.wait()


if __name__=='__main__':
    unittest.main()
