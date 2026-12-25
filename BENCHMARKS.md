# Distributed Benchmark Results — Gemma 4 E2B IT

All 32 runs below (16 configurations: **4 networks × 4 topologies**, each with greedy inference + 6-epoch LoRA fine-tuning) were measured on **2026-12-25** using the exact same shard split and dtypes:

- **Stage 0 (`mac-mini`, Apple M2 16 GiB, MPS BF16):** layers `[0, 15)` + embeddings + `lm_head` (LoRA `3,723,264` params FP32)
- **Stage 1 (Windows, Ryzen 5 7535U 16 GiB, CPU FP32):** layers `[15, 29)` (LoRA `5,513,216` params FP32)
- **Stage 2 (`amd-a8`, AMD A8-7410 10 GiB, CPU FP32):** layers `[29, 35)` (LoRA `2,400,256` params FP32)
- **Inference:** greedy, 34-token prompt, 36 generated tokens (`stopped_on_eos=True`), `13.57 MiB` total I/O (`386.0 KiB/tok`)
- **LoRA:** `r=8, alpha=16.0`, `lr=5e-4`, 6 epochs × 3 Project Nebula examples = 18 steps + 6 unified checkpoints (`350` tensors each), all converging cleanly to `"Bhavik's home AI cluster is codenamed Project Nebula."`
- **Static Ethernet (`cluster-lan`):** `mac-mini` `192.168.50.1` · Windows `192.168.50.2` · `amd-a8` `192.168.50.3`

## 4-Network × 4-Topology Matrix

| Network & IPs | Metric | **Pure Wi-Fi / Hotspot**<br>*(no cable)* | **T1**<br>*(`mac ↔ a8` LAN, `win` Wi-Fi)* | **T2**<br>*(`mac ↔ win` LAN, `a8` Wi-Fi)* | **T3**<br>*(`win ↔ a8` LAN, `mac` Wi-Fi)* |
| --- | --- | ---: | ---: | ---: | ---: |
| **`Bhavik`** *(far router)*<br>Mac: `192.168.0.152`<br>Win: `192.168.0.132`<br>A8: `192.168.0.143` | **Inference** | `0.98 tok/s` (`36.75s`) | `1.16 tok/s` (`30.91s`) | `1.14 tok/s` (`31.62s`) | `0.98 tok/s` (`36.64s`) |
| | **Win RTT** (`15..28`) | `153.0 ms` | `124.2 ms` | `22.7 ms` | `129.6 ms` |
| | **`amd-a8` RTT** (`29..34`) | `192.1 ms` | `24.7 ms` | `184.6 ms` | `214.7 ms` |
| | **Total Net RTT/tok** | `345.1 ms` | `148.9 ms` | `207.3 ms` | `344.3 ms` |
| | **LoRA Total** *(6 ep + 6 ckpts)* | `209.7s` | `205.5s` | `185.2s` | `222.0s` |
| | **LoRA Step Range** | `8.31–10.05s` | `8.13–9.07s` | `8.08–9.37s` | `8.53–10.12s` |
| **`MORE_BSNL`** *(nearby router)*<br>Mac: `192.168.1.15`<br>Win: `192.168.1.3`<br>A8: `192.168.1.16` | **Inference** | `1.07 tok/s` (`33.58s`) | `1.24 tok/s` (`29.01s`) | `1.01 tok/s` (`35.72s`) | `1.11 tok/s` (`32.53s`) |
| | **Win RTT** (`15..28`) | `125.0 ms` | `109.2 ms` | **`22.6 ms`** ★ | `93.6 ms` |
| | **`amd-a8` RTT** (`29..34`) | **`112.5 ms`** | **`24.4 ms`** ★ | `270.3 ms` | `114.4 ms` |
| | **Total Net RTT/tok** | `237.5 ms` | `133.6 ms` | `292.9 ms` | `208.0 ms` |
| | **LoRA Total** *(6 ep + 6 ckpts)* | **`193.1s`** | `178.7s` | **`175.3s`** ★ | `193.8s` |
| | **LoRA Step Range** | `8.29–9.58s` | `7.84–9.18s` | `7.87–8.75s` | `8.18–9.88s` |
| **`vivo V29 (Vodafone)`**<br>*(nearby hotspot)*<br>Mac: `10.202.173.24`<br>Win: `10.202.173.135`<br>A8: `10.202.173.102` | **Inference** | `1.10 tok/s` (`32.73s`) | `1.22 tok/s` (`29.42s`) | `1.13 tok/s` (`31.72s`) | `1.05 tok/s` (`34.35s`) |
| | **Win RTT** (`15..28`) | `98.8 ms` | `103.5 ms` | `22.8 ms` | `128.5 ms` |
| | **`amd-a8` RTT** (`29..34`) | `130.0 ms` | `24.9 ms` | `165.8 ms` | `135.6 ms` |
| | **Total Net RTT/tok** | `228.8 ms` | `128.4 ms` | `188.6 ms` | `264.1 ms` |
| | **LoRA Total** *(6 ep + 6 ckpts)* | `220.3s` | `179.3s` | `191.1s` | `231.9s` |
| | **LoRA Step Range** | `8.30–10.15s` | **`7.64–8.71s`** | `7.95–9.47s` | `8.30–12.13s` |
| **`vivo V29 (Jio)`**<br>*(nearby hotspot)*<br>Mac: `10.202.173.24`<br>Win: `10.202.173.135`<br>A8: `10.202.173.102` | **Inference** | `1.11 tok/s` (`32.42s`) | **`1.30 tok/s`** (`27.69s`) ★ | `1.20 tok/s` (`30.05s`) | `1.11 tok/s` (`32.55s`) |
| | **Win RTT** (`15..28`) | `84.5 ms` | **`76.6 ms`** | **`22.6 ms`** ★ | `91.7 ms` |
| | **`amd-a8` RTT** (`29..34`) | `137.0 ms` | `24.7 ms` | `145.6 ms` | `131.2 ms` |
| | **Total Net RTT/tok** | `221.5 ms` | **`101.3 ms`** ★ | `168.2 ms` | `222.9 ms` |
| | **LoRA Total** *(6 ep + 6 ckpts)* | `201.3s` | `182.2s` | `182.7s` | `218.1s` |
| | **LoRA Step Range** | `8.07–9.21s` | `7.84–8.81s` | `7.77–8.65s` | `8.18–9.45s` |

*(★ = best overall across all 32 runs.)*

## Key Takeaways

- **All-time fastest inference:** `vivo V29 (Jio)` **T1** (`mac ↔ a8` LAN) — **`1.30 tok/s`** (`27.69s`, `101.3 ms/tok` total RTT).
- **All-time fastest LoRA training:** `MORE_BSNL` **T2** (`mac ↔ win` LAN) — **`175.3s`** (`~9.74s/step` incl. 6 checkpoints).
- **Best pure wireless (no cable):** **`MORE_BSNL`** for LoRA (`193.1s`) and **`vivo V29 (Jio)`** for inference (`1.11 tok/s`, `221.5 ms/tok` RTT).
- **Ethernet is invariant across all networks:** `22.6–22.8 ms/tok` (Windows) and `24.4–24.9 ms/tok` (`amd-a8`).
- **T3 matches Pure Wi-Fi/Hotspot on every network** because `mac-mini` (the star coordinator) never routes traffic across a `win ↔ a8` Ethernet cable.
- **Vodafone vs. Jio on `vivo V29`:** Local hotspot subnet (`10.202.173.0/24`) and client IPs (`.24`, `.135`, `.102`) are assigned by the phone's internal DHCP server and never touch the mobile carrier.
- **Configured fallback priority (`cluster_config.json` & `~/.ssh/config`):**
  1. Static Ethernet LAN (`192.168.50.1/.2/.3`)
  2. `Bhavik` (`192.168.0.152/.132/.143`)
  3. `MORE_BSNL` (`192.168.1.15/.3/.16`)
  4. `vivo V29` hotspot (`10.202.173.24/.135/.102`)
  5. mDNS fallback (`apples-Mac-mini.local`, `ubuntu2604.local`)
