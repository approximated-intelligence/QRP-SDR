#!/usr/bin/env bash
set -euo pipefail
DIR="third_party/jlcpcb-parts-database/db_build"
TMP="${DIR}/.tmp_cache"
URL="https://yaqwsx.github.io/jlcparts/data"

rm -rf "$TMP" && mkdir -p "$TMP"
(
  cd "$TMP"
  wget --show-progress -q "${URL}/cache.zip"
  part=1
  while true; do
    suffix=$(printf "%02d" "$part")
    if wget --show-progress -q "${URL}/cache.z${suffix}"; then
      part=$((part + 1))
      continue
    fi
    rm -f "cache.z${suffix}"
    break
  done
  7z x -y cache.zip
  mv -f cache.sqlite3 "../cache.sqlite3"
)
rm -rf "$TMP"
echo "READY: ${DIR}/cache.sqlite3 ($(du -sh "${DIR}/cache.sqlite3" | cut -f1))"
