#!/usr/bin/env bash
# Monitor /var/log/syslog size; truncate when it exceeds a threshold.
#
# Usage:
#   bash scripts/watch_syslog_size.sh
#   bash scripts/watch_syslog_size.sh --max-gb 20 --interval 60
#   nohup bash scripts/watch_syslog_size.sh >> /tmp/watch_syslog.log 2>&1 &
#
# Requires passwordless sudo for truncate, or run under a sudo session that
# can execute: sudo truncate -s 0 /var/log/syslog

set -u

SYSLOG_PATH="/var/log/syslog"
MAX_GB=20
INTERVAL_SEC=60

while [[ $# -gt 0 ]]; do
  case "$1" in
    --max-gb)    MAX_GB="$2"; shift 2 ;;
    --interval)  INTERVAL_SEC="$2"; shift 2 ;;
    --path)      SYSLOG_PATH="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,12p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown arg: $1" >&2
      exit 1
      ;;
  esac
done

# Threshold in bytes (integer GB)
MAX_BYTES=$((MAX_GB * 1024 * 1024 * 1024))

echo "[$(date -Is)] watch_syslog_size: path=${SYSLOG_PATH} max=${MAX_GB}G interval=${INTERVAL_SEC}s"

while true; do
  if [[ ! -e "$SYSLOG_PATH" ]]; then
    echo "[$(date -Is)] WARN: ${SYSLOG_PATH} does not exist; sleeping"
    sleep "$INTERVAL_SEC"
    continue
  fi

  # Prefer stat; fall back to wc -c
  if size_bytes=$(stat -c '%s' "$SYSLOG_PATH" 2>/dev/null); then
    :
  else
    size_bytes=$(wc -c <"$SYSLOG_PATH" 2>/dev/null || echo 0)
  fi

  size_gb=$(awk -v b="$size_bytes" 'BEGIN { printf "%.2f", b / (1024*1024*1024) }')

  if (( size_bytes > MAX_BYTES )); then
    echo "[$(date -Is)] OVERSIZE: ${SYSLOG_PATH} is ${size_gb}G (>${MAX_GB}G); truncating..."
    if sudo truncate -s 0 "$SYSLOG_PATH"; then
      new_bytes=$(stat -c '%s' "$SYSLOG_PATH" 2>/dev/null || echo '?')
      echo "[$(date -Is)] truncated OK (now ${new_bytes} bytes)"
    else
      echo "[$(date -Is)] ERROR: sudo truncate failed" >&2
    fi
  else
    echo "[$(date -Is)] OK: ${size_gb}G (<=${MAX_GB}G)"
  fi

  sleep "$INTERVAL_SEC"
done
