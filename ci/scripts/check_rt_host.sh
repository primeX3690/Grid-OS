#!/usr/bin/env bash
# Sanity checks for the bare-metal real-time host. Fails (exit 1) on hard problems, prints warnings for tunables. Read-only: changes nothing.
set -u
rc=0
warn() { echo "WARN: $*"; }
fail() { echo "FAIL: $*"; rc=1; }
[ "$(uname -s)" = "Linux" ] || fail "Linux required"
if uname -v | grep -qi "PREEMPT_RT\|PREEMPT RT"; then echo "ok: PREEMPT_RT kernel"; else warn "not a PREEMPT_RT kernel: expect latency spikes above ~100 us"; fi
iso=$(cat /sys/devices/system/cpu/isolated 2>/dev/null || true)
if [ -n "$iso" ]; then echo "ok: isolated cores: $iso"; else warn "no isolated cores (kernel arg isolcpus=<n> nohz_full=<n> rcu_nocbs=<n>)"; fi
gov=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo unknown)
[ "$gov" = "performance" ] && echo "ok: governor performance" || warn "CPU governor is '$gov' (use performance)"
ulimit -r 2>/dev/null | grep -qv '^0$' && echo "ok: RT priority limit $(ulimit -r)" || warn "RT priority limit is 0 (limits.conf: @gridos - rtprio 95, or run with CAP_SYS_NICE)"
python3 - <<'PY' || rc=1
import os, sys
need = int(os.environ.get("GRIDOS_CPU", "-1"))
if need >= 0 and hasattr(os, "sched_setaffinity"):
    try:
        os.sched_setaffinity(0, {need}); print(f"ok: can pin to cpu {need}")
    except OSError as e:
        print(f"FAIL: cannot pin to cpu {need}: {e}"); sys.exit(1)
PY
exit $rc
