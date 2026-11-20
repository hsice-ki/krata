#!/bin/sh
R=$HOME/krata-work/cpu-expert-path/run
STRATA_POOL_SYNC=1 STRATA_CPU_PHASE=1 $R/q.sh t4-sync $R/strata_job.sh t4-sync 8110 sync ""
$R/q.sh t4-numa2 $R/strata_job.sh t4-numa2 8110 numa2 ""
