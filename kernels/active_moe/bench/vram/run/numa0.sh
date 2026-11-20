#!/bin/sh
# Wrapper: runs the real engine on NUMA node 0 only (owner rule, 2026-11-20). usage: numa0.sh <real strata binary> args...
BIN=$1; shift
exec numactl --cpunodebind=0 --membind=0 env STRATA_NUMA_POOL=0 "$BIN" "$@"
