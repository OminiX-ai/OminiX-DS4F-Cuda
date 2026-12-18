"""Count CPU-side update scopes once and check both cache paths on identical tokens."""
import json
import os
import time
from pathlib import Path
import capacity_profile_probe as probe

out={"pid":os.getpid(),"start":time.time(),"rows":[]}
for mode in ["dynamic","static"]:
    probe.measure(mode,4096,1,3)
    probe.lib["release"]()
    row,lp=probe.measure(mode,4096,1,8,profile=True)
    assert row["update_calls"]==8*probe.lib["model"].config.num_hidden_layers
    if mode=="dynamic":
        reference=lp
    row["kl_vs_dynamic"]=(reference.exp()*(reference-lp)).sum(-1).tolist()
    row["top1_vs_dynamic"]=(reference.argmax(-1)==lp.argmax(-1)).tolist()
    out["rows"].append(row)
    probe.lib["release"]()
Path(probe.lib["a"].output).write_text(json.dumps(out,indent=2))
