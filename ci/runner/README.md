# Self-hosted runner for the hardware loop
1. On the bare-metal host next to the real-time target: create a user `gh-runner`, install the GitHub Actions runner, register it with the labels `self-hosted,linux,bare-metal,opal-rt`.
2. Give it the same real-time setup as production: PREEMPT_RT kernel, `isolcpus=3 nohz_full=3 rcu_nocbs=3`, governor `performance`, `limits.conf`: `gh-runner - rtprio 95`.
3. Secrets: `GRIDOS_SECRET` (repository secret). The runner needs a route to the target's address in `configs/gridos.toml`.
4. `ci/scripts/check_rt_host.sh` is the first step of the workflow and fails on missing basics; run it by hand first.
5. The workflow uses a concurrency group, so scheduled and manual runs never fight over the target; the last step forces the outputs to the safe state.
