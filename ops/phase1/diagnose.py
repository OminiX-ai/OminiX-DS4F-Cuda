"""One explicitly armed follow-up to a failed, seeded 1214 comparison."""
import fcntl
import hashlib
import json
import sys
import time
from pathlib import Path

import supervisor as control
from trial import bench
from greedy_trace import compare

NAMES = ("t1-seed", "b0-seed", "b1-seed")


def valid(item):
    if not item or item.get("model") != bench.MODEL or not control.verified_seed(item):
        return False
    flags = item["optimizations"]["flags"]
    cases = item.get("agent", {}).get("records", [])
    checks = item.get("checks", [])
    expected = json.loads((bench.DATA/"encoding.json").read_text())
    return (all(item.get(k) for k in ("ok", "ids_ok", "features_ok"))
            and item["agent"].get("ok") and len(cases) == 12 and all(r["ok"] for r in cases)
            and flags["tp_size"] == flags["ep_size"] == 8
            and flags["speculative_algorithm"] == "DSPARK" and flags["disable_radix_cache"] is False
            and flags["prefill"] == "breakable" and flags["decode"] == "full"
            and len(expected) == len(checks) == 5
            and all(x["id"] == e["id"] and x["prompt_ids"] == e["ids"] and x["tokens"]
                    for x,e in zip(checks,expected))
            and all(item[k]["own_compute"] == list(range(8)) and not item[k]["other_compute"]
                    for k in ("allocation_start", "allocation_end")))


def references(state, root):
    refs = []
    for name in NAMES:
        last = state["runs"][name]["attempts"][-1]
        folder = root/last["id"]
        item = json.loads((folder/"result.json").read_text())
        if (not last.get("ok") or last.get("resource_conflict") or control.conflict(folder)
                or item["id"] != last["id"] or not valid(item)):
            raise ValueError("missing or invalid " + name)
        refs.append(item)
    t1, base, opt = refs
    if (not control.compare(t1,opt) or control.compare(base,opt)
            or any(x["optimizations"]["flags"] != opt["optimizations"]["flags"] for x in refs)):
        raise ValueError("not a stable cross-engine mismatch")
    return refs


def prepare(state, root, now):
    if (state.get("phase") != "BLOCKED" or state.get("current",{}).get("reason") != control.GATE_REASON
            or state.get("calibration",{}).get("seed") != 1214 or "diagnosis" in state
            or state.get("proposals") or state.get("scores")
            or now >= state.get("first_acquired",0) + control.LIMIT):
        raise ValueError("ineligible or expired plan")
    t1, base, opt = references(state,root)
    return dict(start=now, deadline=state["first_acquired"]+control.LIMIT,
                original=[t1["id"],base["id"],opt["id"]],
                original_gate=state["current"], seeded=compare(base,opt),
                comparisons={}, probes={})


def arm():
    # Use the same lock as run.sh. Keep the original plan byte-for-byte.
    with (control.P/"run/plan.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        if any(control.active(x) for x in ("plan","phase1-engine","gateway","recheck")):
            raise ValueError("managed job is still active")
        data = control.DB.read_bytes()
        state = json.loads(data)
        meta = prepare(state,control.DB.parent,time.time())
        meta["parent_sha256"] = hashlib.sha256(data).hexdigest()
        previous = control.DB.parent/"evidence"/("plan-"+meta["parent_sha256"]+".json")
        if not previous.exists():
            with previous.open("xb") as f:
                f.write(data)
        if previous.read_bytes()!=data or control.DB.read_bytes()!=data:
            raise ValueError("plan changed")
        state["diagnosis"] = meta
        control.persist(state,"DIAGNOSING",next="diag-cross-seed")
        print(json.dumps(meta))


def diagnose(state, run, persist):
    """No route from a diagnostic to automatic adoption or an official score."""
    meta = state["diagnosis"]
    _, old_base, old_opt = references(state,control.DB.parent)
    if meta["original"][1:] != [old_base["id"], old_opt["id"]]:
        raise ValueError("seeded reference changed")
    flags = old_base["optimizations"]["flags"]
    comparisons = meta["comparisons"]
    def measure(label, engine, args=(), smoke=False):
        result = run(state,"diag-"+label,engine=engine,args=list(args),smoke=smoke)
        if not valid(result):
            meta["probes"][label] = {"ok":False}
            return None
        seen = result["optimizations"]["flags"]
        expected = dict(flags)
        if "--chunk" in args:
            size = int(args[args.index("--chunk")+1])
            expected.update(prefill_max=size,prefill_shapes=[n for n in flags["prefill_shapes"] if n<=size])
        if seen != expected:
            meta["probes"][label] = {"ok":False,"id":result["id"],"reason":"runtime flags"}
            return None
        meta["probes"][label] = dict(id=result["id"],ok=True,
            replayed=sum(bool(x.get("reproduced")) for x in result.get("trace",[])))
        comparisons[label+"-b0"] = compare(old_base,result)
        comparisons[label+"-b1"] = compare(old_opt,result)
        control.save(control.DB,state)
        return result

    # Reuse a completed attempt after disconnect. All new IDs are disjoint from B0/B1.
    cross = measure("cross","cross")
    base = measure("base","base",smoke=True)
    opt = measure("opt","opt",smoke=True)
    if base and opt:
        comparisons["base-opt"] = compare(base,opt)
    if cross and base:
        comparisons["base-cross"] = compare(base,cross)
    if cross and opt:
        comparisons["cross-opt"] = compare(cross,opt)
    if not (control.compare(old_base,base) and control.compare(old_opt,opt)):
        reason = "reproduction_incomplete"
    elif not cross:
        reason = "cross_unavailable"
    elif not control.compare(base,cross):
        reason = "same_stack_divergence"
    else:
        repeated = measure("repeat","cross",smoke=True)
        if control.compare(base,repeated):
            reason = "cross_reproduced"
            # A successful bridge is still experimental. Only quick probes are
            # permitted; the original B1 and its failing comparison are frozen.
            for label,args in (("chunk",["--chunk","4096"]),("ipc",["--ipc"]),("read",["--p2p-read"])):
                probe = measure(label,"cross",args)
                if not probe:
                    continue
                def metric(item):
                    return next(m for m in item["oasp"]["metrics"]
                                if (m["length"],m["concurrency"]) == (8192,16))
                a,b = metric(cross),metric(probe)
                eligible = (control.compare(cross,probe) and a["inputs"] == b["inputs"]
                            and a["sent"] == b["sent"] == a["ok"] == b["ok"] == 16
                            and a["peak_inflight"] == b["peak_inflight"] == 16)
                meta["probes"][label].update(consistent=eligible,reference=a["tok_s"],candidate=b["tok_s"])
                control.save(control.DB,state)
        else:
            reason = "cross_unstable"
    meta.update(outcome=reason,finished=time.time())
    persist(state,"BLOCKED",reason=control.GATE_REASON,diagnostic=reason)


if __name__ == "__main__":
    if sys.argv[1:] != ["arm"]:
        raise SystemExit("Usage: diagnose.py arm")
    arm()
