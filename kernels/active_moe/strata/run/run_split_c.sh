#!/bin/sh
cd "$HOME/krata-work/strata-prototype" || exit 1
flock /tmp/krata-gpu0.lock ./serve_one.sh "$PWD/bin/strata-unmod" unmod2 0 8096 > run-unmod2.out 2>&1
flock /tmp/krata-gpu0.lock ./run_split.sh "$PWD/bin/strata-split" split-n1-on2 1 1 > run-split-n1-on2.out 2>&1
flock /tmp/krata-gpu0.lock ./run_split.sh "$PWD/bin/strata-split" split-n1-off2 0 1 > run-split-n1-off2.out 2>&1
echo DONE > run-split-c.done
