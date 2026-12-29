#!/usr/bin/env bash
# Run via SSH on the assigned host, retaining per-role logs in the trial directory.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd -P)
root=$(cd "$here/../.." && pwd -P)
[[ "$here" == "$root/src/true-machine" ]] || exit 2
[[ $1 =~ ^[a-zA-Z0-9_-]+$ && ( $2 == control || $2 =~ ^[0-9]+$ ) ]] || exit 2
job="$root/jobs/$1"
role="$2"
test -d "$job" && test ! -f "$job/stop" || exit 2
log="$job/$role.log"
set -C
exec >"$log" 2>&1
set +C
date -u
hostname
trap 'echo "$?" > "$job/$role.status"' EXIT
timeout --kill-after=90s 2850s bash "$here/node.sh" "$@"
