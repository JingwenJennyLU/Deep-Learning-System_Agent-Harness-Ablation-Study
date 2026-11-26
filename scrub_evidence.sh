#!/usr/bin/env bash
set -euo pipefail
: "${DLS_QWEN_BASE_URL:?set DLS_QWEN_BASE_URL first}"

EP_URL="${DLS_QWEN_BASE_URL%/}"
EP_HOSTPORT="${EP_URL%/v1}"
EP_NOSCHEME="${EP_HOSTPORT#*://}"
EP_HOST="${EP_NOSCHEME%%:*}"

shopt -s nullglob
files=(evidence/*.txt evidence/*.json evidence/*.md transcripts/*.txt)
if [ ${#files[@]} -eq 0 ]; then echo "no files to scrub"; exit 0; fi

for f in "${files[@]}"; do
  sed -i.bak \
    -e "s#${EP_HOSTPORT}#ENDPOINT_REDACTED#g" \
    -e "s#${EP_HOST}#HOST_REDACTED#g" \
    -e 's#Bearer [A-Za-z0-9._-]\{8,\}#Bearer ***REDACTED***#g' \
    -e 's#sk-[A-Za-z0-9._-]\{8,\}#***REDACTED***#g' \
    "$f"
  rm -f "$f.bak"
done

if grep -rqF "$EP_HOST" evidence/ transcripts/ 2>/dev/null; then
  echo "LEAK: endpoint host still present"; exit 1
fi
echo "evidence clean (${#files[@]} files)"
