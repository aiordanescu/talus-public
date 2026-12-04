#!/bin/bash
# Host side: run bic-strix.sh in a 24 GiB-capped container (a model may be on the GPU); stop it if RAM runs low.
# usage: run-build.sh <part>   (WORK = work dir, see README.md; ROCM = TheRock 7.14.1 gfx1151 install)
set -u
WORK=${WORK:-$HOME/talus-looped}; ROCM=${ROCM:-$HOME/strata-looped/rocm/install}
cp "$(dirname "$0")/bic-strix.sh" $WORK/
PART=${1:-all}; NAME=talus-strix-build
docker rm -f $NAME >/dev/null 2>&1
( while sleep 5; do
    a=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
    docker ps --format '{{.Names}}' | grep -qx $NAME || break
    if [ "$a" -lt 8 ]; then echo "WATCHDOG: MemAvailable ${a}GiB, stopping $NAME"; docker stop -t 5 $NAME; break; fi
  done ) &
docker run --rm --name $NAME --memory 24g --memory-swap 24g --cpus 12 \
  -e JOBS=${JOBS:-8} -v $WORK:/w -v $ROCM:/rocm:ro \
  ubuntu:24.04 bash /w/bic-strix.sh $PART
rc=$?; echo "RC=$rc"; exit $rc
