#!/bin/sh
cd "$HOME/krata-work/strata-prototype" || exit 1
flock /tmp/krata-gpu0.lock ./serve_one.sh "$PWD/bin/strata-am" am-on 1 8096 > run-am-on.out 2>&1
flock /tmp/krata-gpu0.lock ./serve_one.sh "$PWD/bin/strata-am" am-off 0 8096 > run-am-off.out 2>&1
flock /tmp/krata-gpu0.lock ./serve_one.sh "$PWD/bin/strata-unmod" unmod 0 8096 > run-unmod.out 2>&1
echo ALL_DONE > run-all.done
