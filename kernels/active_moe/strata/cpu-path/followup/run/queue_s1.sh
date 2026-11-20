#!/bin/sh
R=$HOME/krata-work/cpu-expert-path/run
$R/q.sh s1-unmod $R/strata_job.sh s1-unmod 8110 unmod ""
$R/q.sh s1-il $R/strata_job.sh s1-il 8110 il ""
$R/q.sh s1-cnil $R/strata_job.sh s1-cnil 8110 cnil ""
$R/q.sh s1-patch $R/strata_job.sh s1-patch 8110 numa2 ""
$R/q.sh s1-unmod2 $R/strata_job.sh s1-unmod2 8110 unmod ""
