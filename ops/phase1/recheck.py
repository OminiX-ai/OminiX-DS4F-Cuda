"""Wait for the existing plan to stop. Only one complete greedy mismatch can rearm it."""
import json
import time
from supervisor import DB, P, LIMIT, calibration_sources, active, switch


def main():
    while True:
        if not DB.exists():
            time.sleep(5)
            continue
        state=json.loads(DB.read_text())
        if (state.get('calibration') or state.get('proposals') or
                state['phase'] in ('PAUSED','REVIEW','NO_GAIN','DONE') or
                time.time()-state.get('first_acquired',time.time())>=LIMIT):
            return
        if state['phase']=='BLOCKED':
            if not calibration_sources(state,P/'records'):
                return
            if not active('plan') and not active('phase1-engine'):
                switch('start','plan')
                for _ in range(60):
                    if json.loads(DB.read_text()).get('calibration'):
                        switch('restart','telemetry')
                        return
                    time.sleep(1)
                raise RuntimeError('calibration start not confirmed')
        time.sleep(5)


if __name__=='__main__':
    main()
