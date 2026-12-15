# CachyOS Host Performance Setup (RX 590 / Polaris10)

Verified reference host baseline:
- **OS / Kernel:** CachyOS (`7.2.2-1-cachyos`, `nowatchdog`, default `zram0` swap)
- **Vulkan Driver:** `mesa 26.2.1` + `vulkan-radeon 26.2.1` (RADV ACO)
- **Custom sysctl / modprobe / udev:** None required (stock CachyOS defaults).

## Installing `tiel-agentic-perf`
All Polaris Quasar launchers (`launchers/run-qwen4-turbo-*.sh`) automatically call `sudo -n /usr/local/sbin/tiel-agentic-perf on` to:
1. Pin CPU `scaling_governor` = `performance`
2. Pin CPU `energy_performance_preference` (EPP) = `performance`
3. Pin RX 590 GDDR5 `MCLK` to official VBIOS State 2 (`2000 MHz`), eliminating inter-turn memory downclocking without overclocking or exceeding stock VBIOS limits.

```bash
sudo install -m 0755 -o root -g root configs/cachyos/tiel-agentic-perf /usr/local/sbin/tiel-agentic-perf

# Allow your user to toggle tiel-agentic-perf passwordlessly:
echo "$USER ALL=(root) NOPASSWD: /usr/local/sbin/tiel-agentic-perf *" | sudo tee /etc/sudoers.d/tiel-agentic-perf
sudo chmod 0440 /etc/sudoers.d/tiel-agentic-perf

# Verify:
sudo /usr/local/sbin/tiel-agentic-perf on
```
