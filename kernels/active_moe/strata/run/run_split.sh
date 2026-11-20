#!/bin/sh
# usage: run_split.sh <binary> <label> <ACTIVE_MOE flag> <GPU_EXPERT_LAYERS N> ; under flock
export STRATA_Q36_GPU_EXPERT_LAYERS=$4
./serve_one.sh "$1" "$2" "$3" 8096
