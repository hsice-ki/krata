"""Engine config with the MTP block off: the launch record's model args plus --kv q4_0 and the 11 pool workers. usage: cfg_nomtp.py BIN PORT LOG OUT"""
import json
import os
import sys
exe, port, log, out = sys.argv[1:5]
c = json.load(open(os.path.expanduser("~/.local/state/strata/launch/q36-3050.json")))
c.update(exe=exe, port=int(port), log=log, drafting="off", mtp=False)
c["args"] = c["args"] + ["--kv", "q4_0", "--mtp", "0", "--pool-workers", "11"]
json.dump(c, open(out, "w"), indent=1)
