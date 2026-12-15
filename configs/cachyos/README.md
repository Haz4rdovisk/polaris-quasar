# CachyOS Host Performance Setup (RX 590 / Polaris10)

Verified reference host baseline:
- **OS / Kernel:** CachyOS (`7.2.2-1-cachyos`, `nowatchdog`, default `zram0` swap)
- **Vulkan Driver:** `mesa 26.2.1` + `vulkan-radeon 26.2.1` (RADV ACO)
- **Custom sysctl:** `/etc/sysctl.d/99-polaris-quasar.conf` sets `vm.swappiness = 10` (overriding CachyOS's default `100–150` zram preference so `llama-server`'s heap/prompt-cache stays in physical RAM instead of spilling into `zram0` during long vision sessions).
- **Custom GTT ceiling (`9.5 GiB` for `Ora-3.5bpw-OPT` 40/40 Zero-Sync):** adds `ttm.pages_limit=2490368 amdgpu.gttsize=9728` to `KERNEL_CMDLINE[default]` in `/etc/default/limine` (followed by `sudo limine-update`) plus `/etc/modprobe.d/99-polaris-gtt.conf`, lifting the default 50% RAM (`7.78 GiB`) GTT limit to `9.50 GiB`.

## Installing `tiel-agentic-perf`
All Polaris Quasar launchers (`launchers/run-qwen4-turbo-*.sh`) automatically call `sudo -n /usr/local/sbin/tiel-agentic-perf on` to:
1. Pin CPU `scaling_governor` = `performance`
2. Pin CPU `energy_performance_preference` (EPP) = `performance`
3. Pin RX 590 GDDR5 `MCLK` to official VBIOS State 2 (`2000 MHz`), eliminating inter-turn memory downclocking without overclocking or exceeding stock VBIOS limits.
4. Set `vm.swappiness = 10` so `llama-server` stays out of `zram0` while retaining emergency swap protection.

```bash
sudo install -m 0755 -o root -g root configs/cachyos/tiel-agentic-perf /usr/local/sbin/tiel-agentic-perf
printf 'vm.swappiness = 10\n' | sudo tee /etc/sysctl.d/99-polaris-quasar.conf
sudo sysctl -p /etc/sysctl.d/99-polaris-quasar.conf

# Allow your user to toggle tiel-agentic-perf passwordlessly:
echo "$USER ALL=(root) NOPASSWD: /usr/local/sbin/tiel-agentic-perf *" | sudo tee /etc/sudoers.d/tiel-agentic-perf
sudo chmod 0440 /etc/sudoers.d/tiel-agentic-perf

# Verify:
sudo /usr/local/sbin/tiel-agentic-perf on
```
