# Bare-metal deployment (written for a high-performance host; not executed on one)

1. **Host**: Linux, PREEMPT_RT kernel, `isolcpus=3 nohz_full=3 rcu_nocbs=3`, governor `performance`, `limits.conf`: `gridos - rtprio 95`, `memlock unlimited`. Check with `bash ci/scripts/check_rt_host.sh` (GRIDOS_CPU=3).
2. **Install**: `sudo bash ci/scripts/deploy.sh .` (venv in /opt/gridos, config in /etc/gridos, state in /var/lib/gridos, systemd units). Edit `/etc/gridos/gridos.env` (GRIDOS_SECRET, GRIDOS_ADMIN_PASSWORD) and `/etc/gridos/gridos.toml`.
3. **Config**: `gridos config-check /etc/gridos/gridos.toml`; everything can be overridden with `GRIDOS__SECTION__KEY`. [hil]: OP5330/OP5340/GTAO, +-10 V, 16-bit, backend `udp`, host/port of the target, `cpu`, `fifo_priority`,
   `fail_policy` (hold | zero), `watchdog_s`. Do not set `step_s` to 50 us: CPython cannot hold it (30+ % overruns measured on a shared core); synthesise waveforms in the real-time model from the frames sent here.
4. **Real-time target**: a model that receives the `GOAO` UDP frame (`hil_driver.frame_format()`: version, sequence, bits, 16 x int16 codes, CRC32) and writes the 16 DAC channels in the order of `hil_channelmap.default_channels()`.
   For a vendor API instead of UDP, wrap its write call in `CallbackBackend(write_volts)`. Neither path has been run against a card.
5. **Services**: `systemctl enable --now gridos-api gridos-hil`. API: `/api/v2/login`, ledger under `/api/v3/ledger` (roles: viewer reads, operator posts receipts/issues/transfers, admin authorises and sets emission factors); the ledger snapshot and
   its hash-chained audit log are in /var/lib/gridos. Put TLS in front (reverse proxy).
6. **Multi-core**: `[parallel] workers = 0` uses all cores (or GRIDOS_WORKERS). Long studies shard across machines: `python tools/run_study.py n2-ac --shard i/N --workers 16 --out f.json`, then `merge`.
7. **CI/CD**: `ci.yml` (tests, audit, config/template checks), `fuzz.yml`, `release.yml`, `cloud.yml` (manual sharded studies), `hil.yml` (self-hosted runner labelled `self-hosted,linux,bare-metal,opal-rt`, see ci/runner/README.md; one run at a time owns the target; outputs forced to the safe state at the end).
8. **Before the first hardware run**: confirm the module's real output range and resolution against its datasheet (`PROFILES[...].verified` is False), run `pytest -m hil` with GRIDOS_HIL=1, and tune cpu/fifo_priority until the loop test passes.
