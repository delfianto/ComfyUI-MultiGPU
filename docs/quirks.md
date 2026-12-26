# Hardware and Platform Quirks

[Main README](../README.md) · [Usage and node catalog](README.md) · [Architecture deep dive](architecture.md) · [Maintenance and validation](maintenance.md)

This guide documents real-world Linux, PCIe, IOMMU, and eGPU interconnect quirks encountered when running multi-GPU ComfyUI pipelines across heterogeneous desktop and external GPUs.

---

## 1. OCuLink eGPU Docks (`Minisforum DEG1`, M.2-to-OCuLink PCIe x4)

### Symptom: Healthy VRAM memtests, corrupted `0xffffffff` Host-to-Device transfers

An NVIDIA GPU mounted in an external OCuLink dock (such as a **Minisforum DEG1** connected to an **AMD AM5 M.2-to-OCuLink PCIe x4 adapter**) can pass multi-hour `vulkan_memtest` and `cuda_memtest` runs with **zero errors**, yet fail PyTorch / ComfyUI model loading with corrupted weights or `NVRM: Xid 13 (MISSING_INLINE_DATA)` exceptions.

Byte-level inspection isolates the exact failure signature:

- **On-GPU VRAM copies** (`gpu_tensor.clone()`): `0` errors — the GPU core, GDDR6 VRAM, and dock ATX PSU delivery are healthy.
- **Device-to-Host copies** (`gpu_tensor.cpu()`, posted fire-and-forget PCIe Memory Write `MWr` TLPs): `0` errors.
- **Host-to-Device copies** (`cpu_tensor.to("cuda:1")`, non-posted PCIe Memory Read `MRd` requests awaiting `CplD` read completions): intermittent corruption where **every corrupted region is an exact integer multiple of 128 bytes (`32 x int32`) aligned to `0x...00` / `0x...80` TLP boundaries and filled with `0xffffffff` (`all-1s`)**.

`0xffffffff` on 128-byte boundaries is the PCIe Root Complex / Completer Abort / Completion Timeout fill synthesized when a non-posted `MRd` completion drops across the OCuLink link.

### Four interacting root causes on Linux + AMD AM5 + OCuLink

1. **PCIe Gen 4 (`16.0 GT/s`) signal-margin exhaustion & Gen 1 fallback**:
   - Even when both the M.2-to-OCuLink adapter and the DEG1 dock advertise PCIe 4.0 x4, the DEG1 uses an analog **signal redriver** rather than a clocked PCIe 4.0 retimer.
   - Across `AM5 motherboard M.2 trace -> M.2-to-OCuLink PCB -> SFF-8611 twinax cable -> DEG1 PCB -> x16 slot` (three physical connectors), `16.0 GT/s` (`8 GHz` Nyquist) frequently exceeds the channel eye budget.
   - Setting the BIOS M.2/PCIe slot to `Gen 4` or `Auto` triggers repeated LCRC link replays (`Replays Since Reset: 190`, `Replay Number Rollovers: 17`) and causes AMD AGESA to abort all the way down to **PCIe Gen 1 (`2.5 GT/s`, `~0.82 GB/s`)**, while periodic driver attempts to retrain back up to `Host Max = 4` drop in-flight completions.
   - Locking the BIOS slot explicitly to **`PCIe Gen 3` (`8.0 GT/s`, `4 GHz`)** eliminates 16 GT/s retraining completely, yielding **`0` link replays** and **`3.03 GB/s` sustained round-trip bandwidth** (~3.7x faster than the broken Gen 4 -> Gen 1 fallback).
2. **PCIe ASPM L1 & mid-DMA link power transitions**:
   - Active-State Power Management (`link/l1_aspm = 1`) and Linux Runtime PM (`power/control = auto` + NVIDIA `DynamicPowerManagement = 3`) put the OCuLink link into low-power L1 / RTD3 states between tensor operations. Waking across an analog redriver introduces completion timeouts unless ASPM and Runtime PM are disabled for the eGPU and its upstream root port.
3. **AMD-Vi IOMMU `Translated` + `lazy mode` (`DMA-FQ`) races**:
   - Without `iommu=pt`, Linux boots AMD-Vi in `Translated` mode with lazy IOTLB invalidation (`DMA-FQ`). Rapidly mapping and unmapping temporary staging pages for unpinned `H2D` transfers triggers `IO_PAGE_FAULT` / completion aborts on external bridges (and can log boot-time `AMD-Vi: IO_PAGE_FAULT` events on NVMe controllers as well).
   - **Important AM5 (`Ryzen 9 9950X`) caveat**: Do **not** set `IOMMU = Disabled` in BIOS. On 32-thread AM5 boards, AMD-Vi also provides **x2APIC and MSI-X Interrupt Remapping**. Leave `IOMMU = Enabled` in BIOS and pass **`iommu=pt`** on the Linux kernel command line instead — that preserves x2APIC interrupt remapping while switching `/sys/kernel/iommu_groups/*/type` from `DMA-FQ` to `identity` (1:1 physical RAM DMA with zero translation overhead).
4. **Physical OCuLink SFF-8611 connector wipe & warm-reboot link latching**:
   - OCuLink plugs have shallow contact wipe and are sensitive to cable bend strain near the latch. In addition, because an external ATX PSU on the DEG1 stays powered across warm OS reboots, a previously down-trained link stays latched at `2.5 GT/s` until **both** the host PC and the DEG1 PSU undergo a full cold power-off.

---

## 2. Verified Fix Recipe (`12.8 W` Stock Idle, `3.03 GB/s`, `0` Errors)

Applying all three items below eliminates all `0xffffffff` DMA errors while allowing the secondary GPU to idle naturally at stock **`P8` (`210 MHz` core / `405 MHz` VRAM, `~12.8 W`)** with **no GPU clock lock required**:

| Progression stage (`RTX 3060` on `Minisforum DEG1` OCuLink x4) | Pass rate (`290` H2D+D2H transfers, `24.64 GiB`) | Bandwidth | Link replays | Idle power |
| --- | --- | ---: | ---: | ---: |
| Baseline (`Auto` / `Gen 4`, `DMA-FQ`, ASPM L1 on) | Failed (`0/30` on `64 MiB`, `0/15` on `256 MiB`) | `~0.8–1.6 GB/s` | `0–190` | `12.4 W` |
| Cold reseat + `M2_1 = Gen 4` + `iommu=pt pcie_aspm=off` + udev | `289 / 290` (Gen 4 failed POST -> Gen 1 fallback) | `0.82 GB/s` | `190` (`17` rollovers) | `18.9 W` |
| **Cold reseat + `M2_1 = Gen 3` + `iommu=pt pcie_aspm=off` + udev** | **`290 / 290` (`100%` clean across `4 / 64 / 256 MiB`)** | **`3.03 GB/s`** | **`0` (`0` rollovers)** | **`12.8 W`** |

### Step 1 — BIOS configuration

- Leave **`IOMMU = Enabled`** (for AM5 x2APIC interrupt remapping).
- Set the M.2 / PCIe slot hosting the OCuLink adapter (for example `M2_1` / `0000:00:01.2`) explicitly from `Auto` / `Gen 4` to **`PCIe Gen 3` (`8.0 GT/s`)**.
- Disable **PCIe ASPM** in BIOS if exposed.

### Step 2 — Kernel command line (`iommu=pt pcie_aspm=off`)

Append `iommu=pt pcie_aspm=off` to your bootloader configuration:

- **Limine (CachyOS `/etc/default/limine`)**:
  ```sh
  KERNEL_CMDLINE[default]+=" iommu=pt pcie_aspm=off"
  sudo limine-update
  ```
- **GRUB (`/etc/default/grub`)**: add `iommu=pt pcie_aspm=off` to `GRUB_CMDLINE_LINUX_DEFAULT` and regenerate `grub.cfg`.
- **systemd-boot**: append `iommu=pt pcie_aspm=off` to `/etc/kernel/cmdline` or your loader entry.

After rebooting, verify `cat /sys/kernel/iommu_groups/*/type | sort -u` prints `identity` and `dmesg | grep -i aspm` prints `PCIe ASPM is disabled`.

### Step 3 — Udev rule (`/etc/udev/rules.d/99-egpu-oculink-pm.rules`)

Distributions such as CachyOS and Arch ship `/usr/lib/udev/rules.d/71-nvidia.rules`, which sets `ATTR{power/control}="auto"` on **`ACTION=="add|bind"`** whenever `nvidia` binds to a GPU. A generic `ACTION=="add"` rule gets silently overwritten on driver `bind`.

Use a **`99-` prefix**, match **`ACTION=="add|bind|change"`**, cover **both** PCI functions on the eGPU (VGA controller + HDA audio function) as well as the upstream PCIe Root Port (`/sys%p/..`), and guard each optional sysfs attribute on its own line inside a `GOTO`/`LABEL` block (chaining multiple `TEST==` checks on one udev line aborts the entire line if any single sysfs file is absent):

```udev
# /etc/udev/rules.d/99-egpu-oculink-pm.rules
#
# Disable PCIe ASPM, Clock PM, D3cold, and Runtime PM for an NVIDIA eGPU on an
# OCuLink dock (e.g. Minisforum DEG1 PCIe x4) to prevent 128-byte 0xffffffff
# Host-to-Device DMA read completion timeouts.

SUBSYSTEM!="pci", GOTO="egpu_oculink_pm_end"
ACTION!="add|bind|change", GOTO="egpu_oculink_pm_end"

# Match Function 0 (e.g. RTX 3060 VGA: 10de:2503) and Function 1 (GA106 HDA Audio: 10de:228e).
# Replace device IDs with your eGPU's `lspci -nn` IDs, or match by upstream root port below.
ATTR{vendor}=="0x10de", ATTR{device}=="0x2503", GOTO="egpu_oculink_pm_apply"
ATTR{vendor}=="0x10de", ATTR{device}=="0x228e", GOTO="egpu_oculink_pm_apply"

# Optional alternative: match any eGPU behind a specific upstream OCuLink root port:
# KERNELS=="0000:00:01.2", GOTO="egpu_oculink_pm_apply"

GOTO="egpu_oculink_pm_end"

LABEL="egpu_oculink_pm_apply"

TEST=="power/control", ATTR{power/control}="on"
TEST=="d3cold_allowed", ATTR{d3cold_allowed}="0"
TEST=="link/clkpm", ATTR{link/clkpm}="0"
TEST=="link/l0s_aspm", ATTR{link/l0s_aspm}="0"
TEST=="link/l1_aspm", ATTR{link/l1_aspm}="0"
TEST=="link/l1_1_aspm", ATTR{link/l1_1_aspm}="0"
TEST=="link/l1_2_aspm", ATTR{link/l1_2_aspm}="0"
TEST=="link/l1_1_pcipm", ATTR{link/l1_1_pcipm}="0"
TEST=="link/l1_2_pcipm", ATTR{link/l1_2_pcipm}="0"

# Pin the upstream PCIe Root Port bridge (/sys%p/..) without hardcoding bus numbers.
ATTR{class}=="0x03[0-9]*", RUN+="/bin/sh -c '[ -w /sys%p/../power/control ] && printf on > /sys%p/../power/control; [ -w /sys%p/../d3cold_allowed ] && printf 0 > /sys%p/../d3cold_allowed; exit 0'"

LABEL="egpu_oculink_pm_end"
```

Validate and enable:

```sh
udevadm verify /etc/udev/rules.d/99-egpu-oculink-pm.rules
sudo udevadm control --reload
sudo udevadm trigger --subsystem-match=pci --action=change
sudo systemctl enable --now nvidia-persistenced.service
```

---

## 3. Standalone PCIe DMA Verification & Fallbacks

Before adding a secondary GPU or eGPU to ComfyUI, verify sustained Host-to-Device and Device-to-Host transfers across `4 MiB`, `64 MiB`, and `256 MiB` (unpinned and pinned) alongside `nvidia-smi -q` PCIe replay counters:

```sh
python ci/check_core_api.py /path/to/ComfyUI --dual-gpu
```

`ci/check_core_api.py` runs `check_transfers()` across all visible CUDA GPUs before importing ComfyUI so physical link corruption is caught immediately rather than misdiagnosed as a model or custom-node bug.

### Optional driver-level fallbacks (only if BIOS lacks per-slot PCIe Gen selection)

If a host motherboard BIOS provides no per-slot PCIe generation selector for the OCuLink port:

1. **Per-device NVIDIA RM registry override (`/etc/modprobe.d/nvidia-egpu.conf`)**:
   `NVIDIA/open-gpu-kernel-modules` (`nvrm_registry.h`) supports `NVreg_RegistryDwordsPerDevice` scoped to a single PCI BDF so internal GPUs remain unaffected:
   ```conf
   # Disable PMU dynamic PCIe generation switching and GPU ASPM on 0000:02:00.0,
   # and cap 0000:02:00.0 at Gen 3 at module load (disable Gen 4 [bits 5:4=0x2] & Gen 5 [bits 7:6=0x2] + LOCK_AT_LOAD [bit 31]):
   options nvidia NVreg_RegistryDwordsPerDevice="pci=0000:02:00.0;RMPcieGenSwitchOnPmu=0;RMDisableGpuASPMFlags=0x3;RMPcieLinkSpeed=0x800000a0"
   ```
2. **Temporary `P0` clock lock (last resort on marginal cables)**:
   Locking minimum core and memory clocks by GPU UUID (`nvidia-smi -i <GPU-UUID> -lgc 1320,2145 -lmc 7501,7501`) forces `P0` and suppresses `P8 <-> P2` link-speed transitions in firmware at the cost of ~18 W higher idle draw (`~31 W` vs `~12.8 W`). Fixing the BIOS Gen 3 cap is always preferred.

---

## 4. Consumer Dual-GPU P2P & Cross-Device Tensor Staging

Desktop GeForce GPUs (RTX 30/40/50 series) without NVLink report `can_access_peer = False` (`[MultiGPU DisTorch V2] CUDA P2P cuda:0 <-> cuda:1: no peer access (transfers staged via host memory)`).

- **How MultiGPU handles non-P2P cards**: `src/runtime/p2p.py` probes `torch.cuda.can_device_access_peer` (with safe versioned `libcudart` fallback) once per device pair and caches the topology. PyTorch and `comfy.ops.manual_cast` automatically stage cross-GPU tensor casts through host pinned memory over PCIe.
- **Quantized metadata allocation guard**: When `comfy_kitchen` unpacks INT4/INT8 ConvRot layers stored on a donor GPU (`cuda:1`) for execution on `cuda:0`, `src/distorch/donor_memory.py` (`allocation_scope` / `guard_quantized_empty_like`) pauses ComfyUI's CUDA malloc-graph recorder around cross-GPU `empty_like` metadata clones so cross-device allocator streams never abort.
