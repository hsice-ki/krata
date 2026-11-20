#!/bin/sh
# The "server" for the managed run: timestamps the engine log and records vmstat during load, then becomes the front end.
W=$HOME/krata-work/coord-timing; O=$W/out; V=$HOME/krata-work/vram-audit
PY=$HOME/krata-work/strata-prototype/venv-strata/bin/python
: > $O/engine.log
( tail -F $O/engine.log 2>/dev/null | while IFS= read -r l; do echo "$(date +%s.%N) $l"; done > $O/engine.ts ) &
( vmstat -t 1 > $O/vmstat.txt ) &
cd $V/Strata/terminal && exec $PY serve/server.py --engine strata --config $O/cfg.json --port 8130
