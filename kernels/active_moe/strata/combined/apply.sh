#!/bin/sh
# usage: apply.sh STRATA_TREE   (a Strata 0.1.62 tree at commit 58ee322); applies the series in order, stops at the first failure
set -e
TREE=$(cd "$1" && pwd); HERE=$(cd "$(dirname "$0")" && pwd)
cd "$TREE"
while read -r p; do
  echo "apply $p"
  git apply --whitespace=nowarn "$HERE/$p"
done < "$HERE/series"
