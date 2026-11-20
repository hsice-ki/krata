#!/bin/sh
R=$HOME/krata-work/cpu-expert-path/run
DRAFTING=mtp $R/q.sh s3b-patch-mtp1 $R/strata_job.sh s3b-patch-mtp1 8110 numa2 "--mtp 1"
