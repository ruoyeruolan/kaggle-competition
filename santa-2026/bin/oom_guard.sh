#!/usr/bin/env bash
# OOM watchdog for the santa-2026 task. When MemAvailable drops below MIN_AVAIL_KB, SIGKILL the largest-RSS
# process that belongs to this task: its working directory or command line is inside the santa-2026 directory.
# Never Claude, tmux, shells, or processes of other projects (including other competition projects). Usage: oom_guard.sh [--dry-run]
set -u
MIN_AVAIL_KB=${MIN_AVAIL_KB:-$((3 * 1024 * 1024))}   # act below 3 GiB available (env override for testing)
POLL_SEC=2
TASK_PATH="/home/ryrl/projects/competition/santa-2026"
LOG="/home/ryrl/projects/competition/santa-2026/build/oom_guard.log"
DRY=${1:-}   # --dry-run: report victim and exit; --once: act once (threshold check applies) and exit

pick_victim() {
  local best_pid="" best_rss=0 pid comm cmd rss cwd
  for d in /proc/[0-9]*; do
    pid=${d#/proc/}
    [[ $pid == $$ ]] && continue
    comm=$(cat "$d/comm" 2>/dev/null) || continue
    case "$comm" in claude|node|tmux*|bash|zsh|sh|systemd*|timeout|time|oom_guard.sh) continue ;; esac
    cmd=$(tr '\0' ' ' < "$d/cmdline" 2>/dev/null) || continue
    cwd=$(readlink "$d/cwd" 2>/dev/null) || cwd=""
    [[ $cwd == "$TASK_PATH" || $cwd == "$TASK_PATH"/* || $cmd == *"$TASK_PATH/"* ]] || continue
    rss=$(awk '/^VmRSS:/{print $2}' "$d/status" 2>/dev/null) || continue
    [[ -n $rss && $rss -gt $best_rss ]] && { best_rss=$rss; best_pid=$pid; }
  done
  echo "$best_pid $best_rss"
}

echo "$(date -Is) guard start min_avail_kb=$MIN_AVAIL_KB dry=$DRY" >> "$LOG"
while true; do
  avail=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)
  if [[ $DRY == --dry-run || $avail -lt $MIN_AVAIL_KB ]]; then
    read -r vpid vrss <<< "$(pick_victim)"
    if [[ -n $vpid ]]; then
      msg="$(date -Is) avail_kb=$avail victim pid=$vpid rss_kb=$vrss cmd=$(tr '\0' ' ' < /proc/$vpid/cmdline 2>/dev/null | cut -c1-200)"
      if [[ $DRY == --dry-run ]]; then echo "DRY $msg"; exit 0; fi
      kill -9 "$vpid" 2>/dev/null && echo "KILLED $msg" >> "$LOG"
      [[ $DRY == --once ]] && exit 0
    elif [[ $DRY == --dry-run ]]; then echo "DRY no candidate"; exit 0; fi
  fi
  sleep "$POLL_SEC"
done
