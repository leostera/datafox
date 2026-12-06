#!/usr/bin/env bash
# Checks the real code's runs against the specs: the tests write a trace of each run to
# $SPOCK_TRACE_DIR, and `spock trace` checks every one against its spec's model.
set -euo pipefail
cd "$(dirname "$0")/.."
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
SPOCK_TRACE_DIR="$dir" cargo test --quiet --lib representation_traces_follow_the_spec
jobs=$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)
failed=$(find "$dir/representation" -name '*.jsonl' -print0 \
  | xargs -0 -P "$jobs" -n 1 sh -c \
    'spock trace specs/representation.spock "$1" --model three_nodes >/dev/null 2>&1 || echo "$1"' _)
count=$(find "$dir/representation" -name '*.jsonl' | wc -l | tr -d ' ')
if [ -n "$failed" ]; then
  echo "traces that don't follow specs/representation.spock:"
  for trace in $failed; do
    spock trace specs/representation.spock "$trace" --model three_nodes || true
  done
  exit 1
fi
echo "$count traces follow specs/representation.spock"
