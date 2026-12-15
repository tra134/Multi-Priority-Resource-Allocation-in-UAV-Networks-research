#!/usr/bin/env bash
# Launcher with a thermal, battery and RAM guard for the long local jobs (spec 20.11, A-98).
#
#   scripts/run_cool.sh --log LOGFILE [--allow-battery] -- COMMAND [ARGS...]
#
# The command runs under `taskset -c 12-19` and niceness 10 (absolute: `nice` is relative, so the launcher subtracts its own), with one thread per process (OMP, MKL, OpenBLAS, NumExpr).
# A guard in this same script checks every second (only the process tree of the command is ever touched):
#   - package temperature (thermal zone of type x86_pkg_temp, found by its type): pause the whole tree (SIGSTOP) at
#     >= 75 C, resume (SIGCONT) at <= 65 C;
#   - battery: pause at <= 10 % without mains, resume when mains is back;
#   - RAM: MemAvailable < 300 MB terminates the tree (SIGTERM, SIGKILL after 30 s); the run counts as a crash.
# Mains power is required at the start. --allow-battery is accepted only when the command contains the word `dryrun`
# and neither `run` nor `--final-test`.
# The log gets START, every PAUSE and RESUME, a RAM stop and END with exit_code, max_temp_c and the number of pauses.
# The exit code is the exit code of the command (exit 2: usage, 3: no mains, 4: no package sensor).
# Interrupt safety: a trapped signal (TERM, INT, HUP) first resumes the tree, then sends SIGTERM to it (python turns it into SystemExit, so a run is recorded as voided); the EXIT
# trap resumes every pid the guard has seen. If this launcher is killed with SIGKILL (cannot be trapped), the guard
# process notices that its parent is gone within one interval, resumes the tree and exits.
# The environment variables COOL_* below exist for the tests only (fake sysfs files, short interval); the effective values
# are written to the START line of the log.

CPUS=${COOL_CPUS:-12-19}
PAUSE_C=${COOL_PAUSE_C:-75}
RESUME_C=${COOL_RESUME_C:-65}
BAT_PCT=${COOL_BAT_PCT:-10}
MIN_MB=${COOL_MIN_MB:-300}
INTERVAL=${COOL_INTERVAL:-1}
THERMAL_ROOT=${COOL_THERMAL_ROOT:-/sys/class/thermal}
POWER_ROOT=${COOL_POWER_ROOT:-/sys/class/power_supply}
MEMINFO=${COOL_MEMINFO:-/proc/meminfo}
TERM_GRACE=${COOL_TERM_GRACE:-30}

usage() { echo "usage: $0 --log LOGFILE [--allow-battery] -- COMMAND [ARGS...]" >&2; exit 2; }

LOG=""
ALLOW_BAT=0
while [ $# -gt 0 ]; do
  case "$1" in
    --log) [ $# -ge 2 ] || usage; LOG=$2; shift 2 ;;
    --allow-battery) ALLOW_BAT=1; shift ;;
    --) shift; break ;;
    *) usage ;;
  esac
done
[ -n "$LOG" ] && [ $# -ge 1 ] || usage

ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }
log() { echo "$(ts) $*" >> "$LOG"; }

# ----------------------------------------------------------------------------------------------- sensors
ZONE=""
for z in "$THERMAL_ROOT"/thermal_zone*; do
  if [ "$(cat "$z/type" 2>/dev/null)" = "x86_pkg_temp" ]; then ZONE=$z; break; fi
done

temp_milli() { local t; t=$(cat "$ZONE/temp" 2>/dev/null) && [[ "$t" =~ ^-?[0-9]+$ ]] && echo "$t"; }

mains_online() {  # 0 (true) if a supply of type Mains is online
  local d
  for d in "$POWER_ROOT"/*; do
    [ "$(cat "$d/type" 2>/dev/null)" = "Mains" ] && [ "$(cat "$d/online" 2>/dev/null)" = "1" ] && return 0
  done
  return 1
}

battery_pct() {  # capacity of the first Battery supply, 100 if there is none
  local d c
  for d in "$POWER_ROOT"/*; do
    if [ "$(cat "$d/type" 2>/dev/null)" = "Battery" ]; then
      c=$(cat "$d/capacity" 2>/dev/null); [[ "$c" =~ ^[0-9]+$ ]] && { echo "$c"; return; }
    fi
  done
  echo 100
}

mem_avail_kb() { awk '/^MemAvailable:/ {print $2}' "$MEMINFO" 2>/dev/null; }

# ----------------------------------------------------------------------------------------------- start checks
if ! mains_online; then
  if [ "$ALLOW_BAT" = 1 ]; then
    has_dry=0
    for a in "$@"; do
      case "$a" in run|--final-test) echo "run_cool: --allow-battery is for dryrun only" >&2; log "REFUSED allow-battery with run"; exit 3 ;; dryrun) has_dry=1 ;; esac
    done
    [ "$has_dry" = 1 ] || { echo "run_cool: --allow-battery needs the command word dryrun" >&2; log "REFUSED allow-battery without dryrun"; exit 3; }
  else
    echo "run_cool: no mains power; refusing to start" >&2
    log "REFUSED no mains power"
    exit 3
  fi
fi
if [ -z "$ZONE" ] || [ -z "$(temp_milli)" ]; then
  echo "run_cool: no readable thermal zone of type x86_pkg_temp; refusing to start" >&2
  log "REFUSED no package temperature sensor"
  exit 4
fi

STATE=$(mktemp -d) || exit 2
: > "$STATE/pids"
temp_milli > "$STATE/maxtemp"

# ----------------------------------------------------------------------------------------------- process tree
tree_pids() { local c; echo "$1"; for c in $(pgrep -P "$1" 2>/dev/null); do tree_pids "$c"; done; }
sig_tree() { local s=$1 p; for p in $(tree_pids "$2"); do kill "-$s" "$p" 2>/dev/null; done; }
sig_seen() { local s=$1 p; for p in $(cat "$STATE/pids" 2>/dev/null); do kill "-$s" "$p" 2>/dev/null; done; }

# ----------------------------------------------------------------------------------------------- guard
guard() {  # guard ROOT_PID LAUNCHER_PID ; runs in a background subshell
  local root=$1 main=$2 temp_hold=0 bat_hold=0 paused=0 t pct mem maxt=0 reason n_pauses=0
  while kill -0 "$root" 2>/dev/null; do
    if ! kill -0 "$main" 2>/dev/null; then  # the launcher is gone (SIGKILL): never leave a paused tree behind
      sig_tree CONT "$root"; sig_seen CONT
      log "GUARD launcher vanished; tree resumed"
      return 0
    fi
    tree_pids "$root" > "$STATE/pids.new" && mv "$STATE/pids.new" "$STATE/pids"
    t=$(temp_milli)
    if [ -n "$t" ]; then
      [ "$t" -gt "$maxt" ] && { maxt=$t; echo "$t" > "$STATE/maxtemp"; }
      if [ "$t" -ge $((PAUSE_C * 1000)) ]; then temp_hold=1; elif [ "$t" -le $((RESUME_C * 1000)) ]; then temp_hold=0; fi
    fi
    if mains_online; then bat_hold=0; else
      pct=$(battery_pct)
      [ "$pct" -le "$BAT_PCT" ] && bat_hold=1
    fi
    reason=""
    [ "$temp_hold" = 1 ] && reason="temp"
    [ "$bat_hold" = 1 ] && reason="${reason:+$reason,}battery"
    if [ -n "$reason" ]; then
      if [ "$paused" = 0 ]; then
        paused=1; n_pauses=$((n_pauses + 1)); echo "$n_pauses" > "$STATE/pauses"
        log "PAUSE reason=$reason temp_c=$(awk -v t="${t:-0}" 'BEGIN{printf "%.1f", t/1000}') battery_pct=$(battery_pct)"
      fi
      sig_tree STOP "$root"  # repeated: also stops processes that appeared since the last second
    elif [ "$paused" = 1 ]; then
      paused=0
      sig_tree CONT "$root"
      log "RESUME temp_c=$(awk -v t="${t:-0}" 'BEGIN{printf "%.1f", t/1000}') battery_pct=$(battery_pct)"
    fi
    mem=$(mem_avail_kb)
    if [ -n "$mem" ] && [ "$mem" -lt $((MIN_MB * 1024)) ]; then
      log "RAM stop: MemAvailable=$((mem / 1024)) MB < $MIN_MB MB; terminating the process tree"
      echo 1 > "$STATE/ram_stop"
      sig_tree CONT "$root"; sig_tree TERM "$root"
      for _ in $(seq 1 $((TERM_GRACE * 10))); do kill -0 "$root" 2>/dev/null || break; sleep 0.1; done
      kill -0 "$root" 2>/dev/null && sig_tree KILL "$root"
      return 0
    fi
    sleep "$INTERVAL"
  done
  return 0
}

# ----------------------------------------------------------------------------------------------- run
CMD_PID=""
GUARD_PID=""
SIGNALLED=""
FINISHED=0

cleanup() {
  [ "$FINISHED" = 1 ] && return
  FINISHED=1
  [ -n "$GUARD_PID" ] && kill "$GUARD_PID" 2>/dev/null
  [ -n "$CMD_PID" ] && sig_tree CONT "$CMD_PID"
  sig_seen CONT
}

on_signal() {
  SIGNALLED=$1
  log "SIGNAL $1 received; resuming the tree and forwarding"
  [ -n "$GUARD_PID" ] && kill "$GUARD_PID" 2>/dev/null
  if [ -n "$CMD_PID" ]; then
    sig_tree CONT "$CMD_PID"
    sig_tree TERM "$CMD_PID"  # always TERM: a background command of a non-interactive shell ignores SIGINT
  fi
}
trap 'on_signal TERM' TERM
trap 'on_signal INT' INT
trap 'on_signal HUP' HUP
trap cleanup EXIT

log "START cpus=$CPUS pause_c=$PAUSE_C resume_c=$RESUME_C battery_pause_pct=$BAT_PCT min_ram_mb=$MIN_MB \
interval_s=$INTERVAL zone=$(basename "$ZONE") temp_c=$(awk -v t="$(temp_milli)" 'BEGIN{printf "%.1f", t/1000}') \
mains=$(mains_online && echo 1 || echo 0) battery_pct=$(battery_pct) cmd=$*"

NICE_INC=$((10 - $(nice))); [ "$NICE_INC" -lt 0 ] && NICE_INC=0  # absolute niceness 10, not 10 more than the caller
taskset -c "$CPUS" nice -n "$NICE_INC" env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 "$@" &
CMD_PID=$!
( guard "$CMD_PID" "$$" ) &
GUARD_PID=$!

wait "$CMD_PID"
RC=$?
if [ -n "$SIGNALLED" ]; then  # wait was interrupted by the trapped signal: wait for the command to end, then KILL it
  for _ in $(seq 1 $((TERM_GRACE * 10))); do kill -0 "$CMD_PID" 2>/dev/null || break; sleep 0.1; done
  kill -0 "$CMD_PID" 2>/dev/null && sig_tree KILL "$CMD_PID"
  wait "$CMD_PID"
  RC=$?
fi
kill "$GUARD_PID" 2>/dev/null
wait "$GUARD_PID" 2>/dev/null
sig_seen CONT  # the command is over: nothing may stay stopped

MAXT=$(cat "$STATE/maxtemp" 2>/dev/null || echo 0)
T_END=$(temp_milli); [ -n "$T_END" ] && [ "$T_END" -gt "$MAXT" ] && MAXT=$T_END
NP=$(cat "$STATE/pauses" 2>/dev/null || echo 0)
RAMSTOP=$([ -f "$STATE/ram_stop" ] && echo 1 || echo 0)
log "END exit_code=$RC max_temp_c=$(awk -v t="$MAXT" 'BEGIN{printf "%.1f", t/1000}') pauses=$NP ram_stop=$RAMSTOP signal=${SIGNALLED:-none}"
FINISHED=1
rm -rf "$STATE"
exit "$RC"
