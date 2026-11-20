"""Engine config for the front end: the launch record's model args plus the benchmark's flags. usage: cfg.py BIN PORT LOG OUT"""
import json
import os
import sys
exe, port, log, out = sys.argv[1:5]
c = json.load(open(os.path.expanduser("~/.local/state/strata/launch/q36-3050.json")))
c.update(exe=exe, port=int(port), log=log, drafting="mtp", mtp=True)
c["args"] = c["args"] + ["--kv", "q4_0", "--mtp", "1", "--pool-workers", "11"]
json.dump(c, open(out, "w"), indent=1)
