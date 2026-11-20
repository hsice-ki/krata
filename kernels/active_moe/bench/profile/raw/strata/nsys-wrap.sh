#!/bin/sh
exec "$HOME/cuda-12.8/target-linux-x64/nsys" profile --trace=cuda,osrt --cuda-graph-trace=node --sample=none --cpuctxsw=none --duration=90 --force-overwrite=true -o "~/krata-work/profile-whole-model/strata_prof/strata_decode" "~/krata-work/strata-prototype/bin/strata-unmod" "$@"
