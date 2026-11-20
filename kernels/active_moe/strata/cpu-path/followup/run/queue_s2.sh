#!/bin/sh
W=$HOME/krata-work/cpu-expert-path
R=$W/run
$R/q.sh l2-default $R/llama_job.sh l2-default "" ""
$R/q.sh l2-numad $R/llama_job.sh l2-numad "" "--numa distribute"
$R/q.sh l2-il $R/llama_job.sh l2-il "numactl --interleave=all" ""
$R/q.sh l2-t12 $R/llama_job.sh l2-t12 "" "-t 12 -tb 12"
$R/q.sh l2-t24 $R/llama_job.sh l2-t24 "" "-t 24 -tb 24"
$R/q.sh l2-t48 $R/llama_job.sh l2-t48 "" "-t 48 -tb 48"
