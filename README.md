<div align="center">

# LuckySpec

**Window-Aware Expert Pruning (`CoPrune` / `CoPrune+`) and Bounded-Deficit Verification (`DriftGuard` / `DriftGuard+`) for Speculative Decoding in Sparse Mixture-of-Experts Models**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25074813.svg)](https://doi.org/10.5281/zenodo.25074813)
[![Paper](https://img.shields.io/badge/Paper-PDF_(18_pages)-b91c1c.svg)](paper/main.pdf)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/Tests-15%2F15_PyTest_PASS-16a34a.svg)](#3-reproduce-unit-tests--figures)
[![Engines](https://img.shields.io/badge/CUDA_Patches-Basalt_SM120_%7C_Strata_SM89_%7C_llama.cpp-0284c7.svg)](#repository-structure)

**Author:** Liangrui Li (`Independent Researcher`, `kuankuanllr@gmail.com`) · **Original Release:** December 11, 2026

</div>

---

> **Training-Free Verification Acceleration for Sparse Mixture-of-Experts Speculative Decoding**  
> Single NVIDIA RTX PRO 6000 Blackwell (SM120, 96 GiB GDDR7) · **Qwen3.8-125B (`Qwen/Qwen3.8-Flash-Next`, 512E Top-10, 2,083 graded evaluations: 1,983 full-suite + 100-item 4K-cap MATH-500 subset)**:  
> `196` (Plain AR) → `467` (Unpruned Spec) → **`558–660 tok/s`** (`LuckySpec-Prune`, `+18.7%..+20.1%` decode / `+13.8%..+19.5%` wall speedup with matched aggregate accuracy across Full GSM8K-1319, HumanEval-164 & MATH-500) → **`587–712 tok/s`** (`LuckySpec-Full`, up to `3.63x` AR decode; Chinese `+23.7%..+31.5%` over unpruned spec)  
> **Qwen3.8-35B-A3B (`empero-ai/Qwen3.8-35B-A3B-Distill`, 256E, Basalt SM120)**: `LuckySpec-Prune` reaches **`92.1%` HumanEval (`+1.8 pp`) @ `584 tok/s` (`+20.0%`)**, with `-1.0 pp` GSM8K-500 (`96.2%`) and `-0.5 pp` MATH-200 (`79.0%`) · **Qwen4-35B-A3B (`Qwen/Qwen4-35B-A3B`, 256E, Strata SM89 on NVIDIA L4 24 GiB GDDR6)**: stacked on distilled `LLR-MTP-32K` (`N=4`), `LuckySpec-Prune` speeds up HE-164 / MATH-100 / GSM8K-100 by **`+5.9%..+12.3%`** (`89.0% / 68.0% / 96.0%` vs. `90.2% / 68.0% / 97.0%`, beating `MoE-Spec trunc. B=14` by `+3.7 pp` HE and `+4.0 pp` GSM8K), and `LuckySpec-Full` reaches **`128.9–138.8 tok/s`** on Bilingual-14 (`2.16–2.33x` AR) · **PyTorch BF16 FFN Microbenchmark**: **`2.63x`** (256E) / **`1.39x`** (128E) dispatch speedup at `T=8` · **Unmodified vLLM 0.34.0**: N-gram speculation slows `Qwen3-30B-A3B` by **`-19.4%` to `-25.2%`** on bilingual/math tasks.

![Per-Task Accuracy vs. Decode Throughput](figures/out/fig1_pareto_125b.png)

## Why Speculative Verification Degrades on Ultra-Sparse MoEs
In dense LLMs, verifying $T$ drafted tokens reads layer weights once from device DRAM and amortizes that transfer across $T$.
In sparse MoEs ($E{=}512, k{=}10$ in `Qwen/Qwen3.8-Flash-Next`; $E{=}256, k{=}8$ in `Qwen3.5/3.6/4-35B-A3B`; $E{=}128, k{=}8$ in `Qwen/Qwen3-30B-A3B`), each token routes to different experts, inflating the distinct experts loaded per layer $|U_\ell(T)|$ (a memory-traffic proxy) under an i.i.d. coupon-collector tendency:
- On **Qwen3.8-125B (512E, Blackwell SM120)**: distinct experts loaded per layer rise from `10` ($T{=}1$, `5.09 ms/win`) to `34.8–37.5` ($T_{\max}{\in}\{8,16\}$, `8.61–9.79 ms/win`, **`+69%`–`+92%`** verify latency), causing unpruned speculative throughput on Bilingual-14 to peak at $T_{\max}{=}8$ (`460.9 tok/s`) and **turn over** at $T_{\max}{\in}\{12,16\}$ (`437.4–438.2 tok/s`).
- On **Unmodified vLLM 0.34.0 (`Qwen3-30B-A3B`, 128E BF16)**: unpruned N-gram speculation ($T{=}6$) slows throughput by **`-19.4%` to `-25.2%`** vs. Plain AR on Bilingual-14 (`141.0 -> 108.6`), GSM8K-200 (`142.8 -> 106.8`), and MATH-100 (`144.0 -> 116.0 tok/s`), gaining only on repetitive HumanEval code (`141.4 -> 159.0`, `+12.4%`).

## Two Training-Free Mechanisms
1. **`CoPrune` (Core-Anchored Window-Utility MoE Pruning)**:
   - Guarantees every token retains at least its top-$k_{\min}$ core experts (preventing the outlier-token starvation observed under our hard-truncation `MoE-Spec (trunc.)` baseline).
   - Exploits **Core-Anchored Free Reuse**: any expert already in the window's core union incurs zero marginal expert-weight fetch cost for other tokens in the window (compute/activation cost still scales with assignments).
   - Selects up to $M$ extra tail experts by aggregate normalized routing mass $U(e) = \sum_{t:\, e \in \mathcal{R}_t \setminus \mathcal{C}} w_{\mathrm{norm}}(t,e) \ge w_{\min}$ (globally optimal for the routing-weight retention objective under a distinct-expert budget).
   - Applies per-token $L_1$ mass-preserving renormalization + boundary-layer protection + SM120 PDL zero-skipping combine (`< 3 µs` planner).
   - *Verifier semantics:* `LuckySpec-Prune` runs exact token matching against the *pruned* window verifier (`CoPrune`), not the unpruned target distribution; because the window-wide expert set depends on all tokens in the window, earlier picks can depend on later drafts. Unpruned AR serves as the empirical benchmark reference.
2. **`DriftGuard` (Bidirectional Red-Zone Shield + $O(1)$ Leaky Deficit Ledger)**:
   - **Bidirectional Vocabulary Red-Zone Shield** (digits, math/code operators, Python indentation, control keywords, negations, CJK numerals, special/tool tokens; 6.6% of vocabulary) blocks `46.9K–50.0K` mismatch events across 1,983 full-suite items.
   - **$O(1)$-Memory Leaky-Integrator Deficit Ledger** tracks the clipped log-probability deficit $s_t = \max(0, \log p_\theta(y_t^\star) - \log p_\theta(\tilde{y}_t))$ via $L_t = \gamma L_{t-1} + s_t \le D_{\max}$ with exact anchor spacing ($\Delta_a \ge 1$), bounding discounted, burst, and asymptotic prefix-local deficits independently of sequence length. Downstream task accuracy is assessed empirically.
   - **Match-Skipping GPU Probe** (`drift_probe_logits_kernel`) skips ~80% of exact-match rows without scanning 248K-vocab logits.

## Two Operating Modes
- **`LuckySpec-Prune`** (`CoPrune` alone, exact match against pruned verifier): matches unpruned aggregate accuracy on 125B across all 1,983 full-suite items (`+1` GSM8K [`54` wrong→right / `53` right→wrong], `+2` HumanEval [`3/1`], `+1` MATH-500 [`15/14`]) at `+18.7%–+20.1%` decode speedup (`+13.8%–+19.5%` wall).
- **`LuckySpec-Full`** (`CoPrune + DriftGuard`, parameterized by ledger cap $D_{\max}$): default $D_{\max}{=}3.0$ across models, plus higher-throughput $D_{\max}{=}5.5$ on 125B.

## Verified Blackwell SM120 Results

### 1. Single-GPU Qwen3.8-125B (512E Top-10, NVFP4, 2,083 Graded Evaluations)
*Note on baselines:* `MoE-Spec (trunc.)` evaluates a fixed per-layer top-$B$ frequency-truncation baseline (without MoE-Spec §3.3's non-selected-expert shortlist substitution). The two unshielded relaxed-acceptance rows (`Target log-ratio` and `Target prob.-floor/ratio`) are **in-engine target-distribution proxies** sharing `CoPrune` ($\dagger$: `k_min=3, w_min=0.19, protect=1/1`; $\ddagger$: `k_min=2, w_min=0.22, protect=1/1`) rather than reproductions of the original JuDi or FSD systems.

| Method | All-14 | ZH-3 | vs. AR | Verify (ms/w) | Full HE-164 | Full GSM8K-1319 | Full MATH-500 | Hard-4K (100) | $\max L_t$ (all / 4K) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Plain AR (`T=1`) | 196.3 | 196.3 | 1.00x | 5.09 | 92.7% (152) @ 196 | 86.2% (1137) @ 196 | 73.6% (368) @ 196 | — | — |
| Unpruned Spec (`s=8`) | 467.4 | 416.4 | 2.38x | 8.61 | 92.7% (152) @ 549 | 86.2% (1137) @ 489 | 73.6% (368) @ 493 | 88/100 @ 420 | — |
| `MoE-Spec (trunc., B=19)` | 515.7 | 452.5 | 2.63x | 6.96 | 93.3% (153) @ 698 | 84.8% (1119) @ 600 | **74.4% (372)** @ 600 | — | — |
| `MoE-Spec (trunc., B=16)` | 540.5 | 450.8 | 2.75x | 6.82 | 93.9% (154) @ 719 | 81.8% (1079) @ 614 | 74.2% (371) @ 613 | — | — |
| `Target log-ratio (unsh.)`$\dagger$ | 626.0 | 543.2 | 3.19x | 6.84 | 92.1% (151) @ 704 | 84.5% (1115) @ 652 | 71.8% (359) @ 661 | 86/100 @ 552 | 4.27 / 3.87 |
| `Target prob.-floor/ratio (unsh.)`$\ddagger$ | 643.6 | 559.7 | 3.28x | 6.47 | 90.9% (149) @ 730 | 84.2% (1111) @ 684 | 72.0% (360) @ 696 | **80/100** @ 567 | 6.82 / 7.66 |
| **Ours: `LuckySpec-Prune`** | **557.9** | **489.0** | **2.84x** | **7.11** | **93.9% (154) @ 660** | **86.3% (1138) @ 583** | 73.8% (369) @ 586 | **87/100 @ 485** | — |
| **Ours: `LuckySpec-Full` ($D_{\max}{=}3.0$)** | **587.4** | **515.0** | **2.99x** | **6.91** | **94.5% (155) @ 692** | 84.0% (1108) @ 634 | 72.6% (363) @ 635 | **87/100 @ 541** | **3.00 / 2.99** |
| **Ours: `LuckySpec-Full` ($D_{\max}{=}5.5$)** | **619.2** | **547.7** | **3.15x** | **6.87** | 92.7% (152) @ 712 | 84.2% (1110) @ 654 | 73.8% (369) @ 655 | **86/100 @ 547** | **5.47 / 5.33** |

*Trade-off note:* No single method dominates every benchmark: `MoE-Spec (trunc., B=19)` edges out `LuckySpec-Prune` on MATH-500 (`74.4% @ 600` vs. `73.8% @ 586`) while scoring lower on GSM8K-1319 (`84.84%` at `B=19` and `81.80%` at `B=16` vs. `86.28%` for `LuckySpec-Prune` and `86.20%` for unpruned speculation); `LuckySpec-Full` trades `~2 pp` on GSM8K-1319 (`84.0%–84.2%`) for `+51–+71 tok/s` while keeping Hard-4K at `86–87/100` vs. `80/100` for the unshielded probability-floor proxy.

### Preset Hyperparameters (`patches/basalt_exsplit_paper1_sm120.patch`)
*(125B top-10 main values; 35B top-8 values shown in parentheses where they differ)*

| Preset (`BASALT_ROUTE2`) | `CoPrune` (`k_min`, `w_min`, `protect`) | Red-Zone | $\tau_{\mathrm{sharp}}$ | $\alpha$ | $p_{\min}$ | $R_{\max}$ | $m_{\mathrm{consec}}$ | $D_{\max}$ / $\gamma$ | 125B Draft `cum` (`base`/`lo`) |
|---|---|---|---:|---:|---:|---:|---:|---|---|
| `luckyspec_prune` | `4` (`3`), `0.16` (`0.18`), `2/2` | Off | — | — | — | — | — | — | default |
| `luckyspec_full` | `3` (`2`), `0.19` (`0.20`), `1/1` | On | `0.95` | `0.14` | `0.040` | `6` | `2` | `3.00 / 0.82` | `0.34 / 0.20` |
| `luckyspec_full_d55` | `2`, `0.22` (`0.23`), `1/1` | On | `0.98` | `0.06` | `0.015` | `12` | `3` | `5.50 / 0.85` | `0.28 / 0.14` |

### 2. Cross-Model, Cross-Engine & Drafter Composability (256E & 128E, Basalt / PyTorch / vLLM 0.34.0)
![Cross-Model and Cross-Engine](figures/out/fig5_cross_model_engine.png)

- **Qwen3.8-35B-A3B (`empero-ai/Qwen3.8-35B-A3B-Distill`, 256E top-8+1, Basalt SM120, 864 graded items):**
  - `Plain AR` (`272 tok/s`) and `Unpruned Spec` (`416–487 tok/s`) produce identical scores (`HE-164: 90.2%`, `GSM8K-500: 97.2%`, `MATH-200: 79.5%`).
  - **`LuckySpec-Prune`**: `HE-164` **`92.1%` (`+1.8 pp`) @ `584.0 tok/s` (`+20.0%`)**, `GSM8K-500` `96.2%` (`-1.0 pp`) @ `501.4 tok/s`, `MATH-200` `79.0%` (`-0.5 pp`) @ `521.5 tok/s` (higher accuracy than `MoE-Spec (trunc., B=16)` on all three tasks, at slightly lower decode speed: `584` vs. `607 tok/s` on HE).
  - **`LuckySpec-Full` ($D_{\max}{=}3.0$)**: `HE` `88.4% @ 620 tok/s`, `GSM8K` `93.6% @ 542 tok/s`, `MATH` `77.0% @ 565 tok/s` ($\max L_t{=}2.98 \le 3.0$), whereas the unshielded probability-floor proxy drops `-9.8 pp` HE (`80.5%`), `-9.4 pp` GSM8K (`87.8%`), and `-12.0 pp` MATH (`67.5%`).
- **Native PyTorch BF16 Telemetry & CUDA-Event MoE FFN Microbenchmark:**
  - `Qwen3.5-35B-A3B` (256E): $|U(T)|$ grows `8.0 -> 48.6` ($T{=}1{\to}16$); `CoPrune` cuts experts `-35.5%` at $T{=}8$ (`87.5%` router mass, `0%` starved vs. `MoE-Spec (trunc.)` `2.99%` at $T{=}4$) for **`2.63x` FFN microbenchmark speedup** (`0.154 -> 0.059 ms`).
  - `Qwen3-30B-A3B` (128E): $|U(T)|$ grows `8.0 -> 39.6` ($T{=}1{\to}16$); `CoPrune` cuts experts `-32.3%` at $T{=}8$ (`89.9%` mass, `0%` starved) for **`1.39x` FFN microbenchmark speedup** (`0.197 -> 0.142 ms`).
- **Unmodified vLLM 0.34.0 (`Qwen3-30B-A3B`, BF16, SM120):**
  - Unpruned N-gram spec ($T{=}6$) slows throughput by **`-23.0%`** on Bilingual-14 (`141.0 -> 108.6 tok/s`), **`-25.2%`** on GSM8K-200 (`142.8 -> 106.8 tok/s`), and **`-19.4%`** on MATH-100 (`144.0 -> 116.0 tok/s`), improving only on HumanEval-164 (`141.4 -> 159.0`, `+12.4%`).
- **Composability with Stronger Learned Drafters & Tree Verifiers:**
  - **125B Distilled Q4 MTP (`LLR-MTP`, `s=8`):** `LuckySpec-Prune` adds **`+18.8%–+21.2%`** (`555.1 / 607.7 / 689.5 tok/s`, `88.5%` GSM8K-200 vs. `87.0%`, `93.3%` HE-164 vs. `92.7%`); `LuckySpec-Full` reaches **`607.8 / 660.0 / 705.2 tok/s`** ($D_{\max}{=}3.0$, `94.5%` HE, `86.0%` GSM8K) and **`635.5 / 681.5 / 715.5 tok/s`** ($D_{\max}{=}5.5$, ZH `566.6`, `92.7%` HE, `84.5%` GSM8K), outperforming `LLR-MTP + MoE-Spec (trunc., B=14) + DriftGuard` (`78.0%` GSM8K) by `+6.5` to `+8.0 pp`.
  - **35B DFlash (`s=16`) + Tree Verification:** `DFlash + LuckySpec-Full` reaches **`1,073.5 tok/s`** on HumanEval (`657.0` B14, `845.0` GSM8K) at a measurable accuracy trade-off (`90.9% -> 88.4%` HE, `84.5% -> 80.0%` GSM8K vs. `DFlash` unpruned); three-way `Tree + DFlash + LuckySpec-Full` reaches **`85.0% @ 804.4 tok/s`** on GSM8K (`1,023.6 tok/s` HE), outperforming `Tree + DFlash + MoE-Spec (trunc., B=24)` (`79.5% @ 760.6 tok/s`).

### 3. Second Engine & Low-Bandwidth GPU: Qwen4-35B-A3B in Strata on NVIDIA L4 (24 GiB GDDR6, SM89)
![L4 Qwen4-35B-A3B Strata SM89](figures/out/fig6_l4_qwen4_strata.png)

*Shared Campaign Provenance:* The Wave 1 NVIDIA L4 / Strata baseline, distilled `LLR-MTP-32K`, and causal `EchoRoute` rows (`results/l4_qwen4_35b_strata_handoff/STRATA_QWEN4_L4_PLANB_RESULTS.json`, `strata_q4_planb.patch`, and shared OOD/checkpoint logs) originate from the same experimental campaign shared with our companion preprint (*Breaking Both Walls of Fine-Grained MoE Decoding: Lossless Multi-Token Drafting (`LLR-MTP`) and Strictly Causal Working-Set Routing (`EchoRoute`)*, Liangrui Li, 2026), which focuses on draft-side `LLR-MTP` and strictly causal pre-routing `EchoRoute`, whereas `LuckySpec` focuses on verification-side non-causal pruning (`CoPrune`/`CoPrune+`) and `DriftGuard`/`DriftGuard+`.

Using the identical 35B top-8 presets (`k_min=3, w_min=0.18` for Prune; `k_min=2, w_min=0.20/0.23` for Full) ported directly into CUDA-Graph `Niko1221/Strata` (`q4_lite` SM89, `unsloth/Qwen4-35B-A3B-GGUF` `UD-Q4_K_M`, 40L, 256E, 11.52 GiB Engram PLE pre-warmed in host RAM):
- **Amdahl's Law across draft regimes:** With the heavy 2.01 GB native `Q8_0` 248K-vocab MTP drafter, unpruned speculation peaks at `N=2` (`93.9 tok/s` vs. `59.6` AR) and drops below AR at `N>=6` (`58.2 / 52.4 tok/s`); standalone `LuckySpec-Prune` adds `+2.5%` (`96.2`) and `LuckySpec-Full` ($D_{\max}{=}3.0$) adds `+8.4%` (`101.8`, $\max L_t{=}2.68$).
- **Stacked on distilled `LLR-MTP-32K` (`N=4`, `T=5`, 364 graded items):**
  - `LuckySpec-Prune` cuts distinct experts `-43.2%` (`23.6 -> 13.4`, `0.0%` starved) and increases decode throughput on all three graded tasks over unpruned `LLR-MTP-32K`: **HumanEval-164 `89.0% @ 146.9 tok/s` (`+7.1%`)**, **MATH-100 `68.0% @ 142.12 tok/s` (`+5.9%`; same `68/100` aggregate with `8/8` bidirectional flips, while total decode time rose `350.20 s -> 354.96 s` due to longer outputs)**, and **GSM8K-100 `96.0% @ 131.0 tok/s` (`+12.3%`)** (vs. unpruned `90.2% @ 137.1`, `68.0% @ 134.22`, `97.0% @ 116.7`). Relative to iso-expert `MoE-Spec (trunc., B=14)`, `LuckySpec-Prune` has higher accuracy on HumanEval (`89.0%` vs. `85.4%`) and GSM8K (`96.0%` vs. `92.0%`), while trailing by one item on MATH-100 (`68/100` vs. `69/100`).
  - `LuckySpec-Full` cuts experts to `10.8` ($D_{\max}{=}3.0$) and `9.7` ($D_{\max}{=}5.5$) while strictly enforcing $\max L_t \le D_{\max}$ across all suites (`2.77–2.90 <= 3.0` and `5.39–5.49 <= 5.5`), reaching **`128.9–138.8 tok/s`** on Bilingual-14 (`2.16–2.33x` AR, up to `153.7` HE / `151.2` MATH / `141.8` GSM8K) at steeper GSM8K/HE/MATH accuracy trade-offs (`83%/80%` GSM8K; `71%/60%` MATH; `86.0%/81.1%` HE). Composing causal `EchoRoute (balanced)` with `LuckySpec-Full` ($D_{\max}{=}3.0$) reaches `129.8 tok/s` on Bilingual-14 (`2.18x` AR) and recovers `+3 pp` on GSM8K (`86%`) while trading MATH (`63%`).

### 4. Zero-Training `CoPrune+` and `DriftGuard+` Extensions on 24 GiB NVIDIA L4 (SM89, `Strata 209be8e`, Native MTP Q4 + Static 32K)
![CoPrune+ and DriftGuard+ Extensions on L4 SM89](figures/out/fig7_l4_extensions.png)

Generalized Corollary 1 (`CoPrune+`) and `DriftGuard+` (100% zero-training, uniform `--no-base` expert profile, `results/l4_luckyspec_v2/`):
- **Core `CoPrune+` & 16-Byte Single-CTA GPU Probe (`B=1, N=4`):**
  - `CoPrune+` (`k_anchor=8` exact anchor, decaying tail `[8,2,2,1,1]`, $\lambda{=}0.75$, Qwen Sparse Attention (QSA) `+1`) lifts standalone B14 decode speed from `72.7 -> 87.9 tok/s` (**`+20.8%` dec / `+25.5%` wall**, vs. `+13.9%` for base `CoPrune`) at `12.65` distinct experts (`52.2%` raw, `-10.2%` window calls).
  - Replacing 1 MiB CPU logits readback (`89.4 tok/s`, `89` relaxed tokens) with the **16-byte single-CTA GPU probe (`k_driftguard_probe`)** yields **`+5.6%` higher measured throughput** (`94.4 tok/s`, `0` CPU probes, `99` relaxed tokens — not token-identical); combining `CoPrune+ + DriftGuard+` reaches **`96.7 tok/s` (`+33.0%` dec / `+38.7%` wall)** while halving relaxation rate (`4.58% -> 2.32%`). Window-scaled `w_min(T)` reaches `101.5 tok/s` at `N=2` (`T=3`, `0%` starved).
  - **364-item graded suite (profiler off):** `CoPrune+ Safe` achieves **`89.63%` HumanEval (`147/164 @ 110.3 tok/s`)**, `91%` GSM8K-100, and `77%` MATH-100 (SymPy grader); the full extended configuration (**`LuckySpec-Ext Full`**: `k_anc=8, k_min=3, k_tail=1, w_min=0.22` + `DriftGuard+` + `PivotTrunc` $\tau_{\mathrm{piv}}{=}1.2$) achieves **`93/100` (`93.0%`)** on GSM8K-100 (a `+10.0 pp` score difference vs. the base distilled-drafter `LuckySpec-Full` configuration's `83/100`, where drafter, pruning schedule, and verifier all differ; `91/100` for same-drafter `CoPrune+ Safe`), with `89.02%` HE (`146/164`), `76%` MATH-100 (SymPy), `76.8%` CPU-only short-circuiting, `2,568` pivot truncations, `0` CPU probes, and $\max L_t = 2.983 \le 3.0$.
- **`CoPrune-Cost` Under Restricted 5,120-Slot Expert Cache on 24 GiB L4 (Emulated Partial-VRAM Offload):**
  - Independent unpruned offload reference (`--expert-cache 5120`, `STRATA_ROUTE_TAIL_SKIP=0`): `84.2 tok/s` B14, `96%` GSM8K-100, `1.20` PCIe misses/layer (vs. `58.3` offload AR; upstream `STRATA_ROUTE_TAIL_SKIP=6`: `86.6 tok/s`, `98%` GSM8K, `1.22` PCIe misses/layer).
  - Flipping only VRAM residency cost from `c_res=1.0` (`95.0 tok/s`, `86%` GSM8K, `0.33` misses) to **`c_res=0.0` (`CoPrune-Cost`)** recovers **`+10.0 pp` GSM8K (`96%`)** while cutting PCIe misses to `0.30` (**`-80.8%` within-run from `1.56` / `-75.0%` vs. unpruned `1.20`**); **`CoPrune-Cost-Hi`** matches `MoE-Spec B=14` speed (`89.7` vs. `89.9 tok/s`) with `0.24` misses (**`-86.2%` within-run from `1.74` / `-80.0%` vs. unpruned `1.20`**), `+6.0 pp` higher GSM8K (`96%` vs. `90%`), and `0.0%` starvation.
- **`Batch-CoPrune+` Concurrent Serving (`--batch-mtp`, `B=4` & `B=8`; single run on first 4 / first 8 Bilingual-14 prompts + GSM8K-16/24):**
  - Unpruned batch speculation slows down **`-7.5%` at `B=4`** (`143.6 -> 132.9 tok/s`) and **`-10.9%` at `B=8`** (`183.5 -> 163.5 tok/s`); `Batch-MoE-Spec (B=33)` stays at `-12.2%` (`161.0 tok/s`).
  - **`Batch-CoPrune+`** cuts `B=8` distinct experts **`-45.1%` (`35.5 -> 19.5`, `0.0%` starved)**, flipping `B=8` into **`196.4 tok/s` (`+7.1%` over batch AR / `+20.1%` over unpruned spec; wall `113.3 -> 134.0`)** at **`95.8%` GSM8K-24 (`23/24 @ 186.6 tok/s`, `+12.8%` over AR)**; at `B=4`, exact-anchor `Batch-CoPrune+` (`k_anchor=8, k_min=1`) reaches **`167.4 tok/s` (`+16.6%` vs. AR / `+26.0%` vs. unpruned)** with `87.5%` GSM8K-16 (`14/16`, vs. `13/16` for `Batch-MoE-Spec`).

## Quickstart
### 1. Drop-In SM120 C++/CUDA Binary (`basalt-exsplit`)
```bash
# Default (zero env vars) = unpruned speculative verification (identical per-item graded outcomes vs. Plain AR across all 1,983 problems)
./basalt serve Qwen3.8-FN-NVFP4-DQ6_K.basalt --spec 8 --kv int8

# LuckySpec-Prune (+19%..+20% decode, matched aggregate accuracy on 125B full suites)
BASALT_ROUTE2=luckyspec_prune ./basalt serve Qwen3.8-FN-NVFP4-DQ6_K.basalt --spec 8 --kv int8

# LuckySpec-Full (D_max=3.0 default, or luckyspec_full_d55 for D_max=5.5; 587-712 tok/s with bounded deficit)
BASALT_ROUTE2=luckyspec_full ./basalt serve Qwen3.8-FN-NVFP4-DQ6_K.basalt --spec 8 --kv int8
```

### 2. Cross-Engine Python Module (PyTorch / HuggingFace / vLLM)
```python
from cospec_moe import PRESETS, prune_window_experts, DriftGuardVerifier, build_red_zone_mask

prune_cfg, dg_cfg = PRESETS["luckyspec_full"]
kept_mask, renorm_weights, stats = prune_window_experts(topk_ids, topk_weights, prune_cfg, layer_idx=12, n_layers=48)
```

### 3. Reproduce Unit Tests & Figures
```bash
pytest tests/ -v                                      # 15/15 mathematical & invariant tests (0 GPU)
python3 figures/generate_paper_figures.py             # Regenerate all 7 publication figures (300 DPI PDF + PNG)
```

## Repository Structure
- `cospec_moe/`: Cross-engine Python implementation (`window_pruner.py`, `drift_guard.py`) + `CoPrune+`/`DriftGuard+` presets (`luckyspec_prune_v2`, `luckyspec_full_v2`, `luckyspec_cost_v2`, `luckyspec_batch_v2`).
- `patches/`:
  - `basalt_exsplit_paper1_sm120.patch`: Full C++/CUDA SM120 patch for `jesdga95/basalt` (`qwen4exp` + `qwen35moe` + parallel dedup + Tree-DriftGuard + 48-layer profiler + comparison baselines).
  - `luckyspec_v2_strata_sm89.patch` + `luckyspec_v2_strata.cuh` + `patch_strata_luckyspec_v2.py`: Full SM89 CUDA-Graph patch for `Niko1221/Strata` (`209be8e`) adding `CoPrune+`, `CoPrune-Cost`, `Batch-CoPrune+`, 16-byte single-CTA GPU probe, Context Shield, and `PivotTrunc`.
  - `luckyspec_llama_cpp_sm89.patch`: Standalone CUDA-Graph SM89 patch for `ggml-org/llama.cpp` (`e339c7d`).
- `eval/`: Exact graders (`graders.py`) and crash-safe benchmark harnesses (`run_g4_full_125b.py`, `run_g4_multimodel_and_vllm.py`, `run_g4_final_all.py`, `bench_h100_cross_engine.py`, `run_l4_qwen4_35b.py`, `run_l4_luckyspec_v2.py`).
- `results_g4/`: Verified Blackwell SM120 JSON summaries & per-problem checkpoints (`qwen125b/`, `multimodel/`, `cross_engine/`, `stacking/`).
- `results/l4_qwen4_35b_strata_handoff/`: SHA256-verified NVIDIA L4 SM89 (`Strata q4_lite`) JSON results, Strata SM89 patch (`strata_q4_planb.patch`, `echoroute_strata.cuh`), raw run log, and 14 per-problem JSONL checkpoints (`luckyspec_ckpts/`).
- `results/l4_luckyspec_v2/`: SHA256-verified L4 SM89 `LuckySpec v2` summary JSON, CUDA patch + header, and 13 per-item graded checkpoints (`ckpt/`).
- `paper/`: Complete LaTeX manuscript (`main.tex`, `references.bib`, `main.pdf`, `Makefile`).
- `figures/`: Publication-grade plotting script + generated PDF/PNG Figures 1–7.
- `release/`: Standalone arXiv/Overleaf source archive (`LuckySpec_paper_arxiv.zip`), companion reproducibility archive (`LuckySpec_supplementary.zip`), and launch drafts (`r_LocalLLaMA_post.md`, `x_thread.md`).

---

## Companion Trilogy (Sparse & Hybrid Speculative Decoding, 2026)

`LuckySpec` is part of an orthogonal three-paper inference stack authored by **Liangrui Li**:

| Work | Layer & Role | Repository | Preprint DOI |
| :--- | :--- | :--- | :--- |
| **[LLR](https://github.com/larryllr/LLR)** | Draft & tree verification: filtration-exact multi-source logit regrafting + SM120 Gated-DeltaNet tree kernels | `larryllr/LLR` | [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24958174.svg)](https://doi.org/10.5281/zenodo.24958174) |
| **LuckySpec** *(this repo)* | Verification-side non-causal expert pruning (`CoPrune` / `CoPrune+`) & bounded-deficit `DriftGuard` / `DriftGuard+` | `larryllr/LuckySpec` | [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25074813.svg)](https://doi.org/10.5281/zenodo.25074813) |
| **[EchoRoute & LLR-MTP](https://github.com/larryllr/EchoRoute)** | Draft-side lossless multi-token drafting (`LLR-MTP`) + strictly causal working-set & residency routing (`EchoRoute`) | `larryllr/EchoRoute` | [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25074823.svg)](https://doi.org/10.5281/zenodo.25074823) |

## Originality, License & Citation

- **Authorship & Priority**: Original independent work by **Liangrui Li** (`@larryllr`, `kuankuanllr@gmail.com`). See [`NOTICE`](NOTICE) for the full originality declaration and cryptographic SHA-256 artifact fingerprints.
- **License**: Code, patches, and benchmark scripts are released under the **Apache License 2.0** ([`LICENSE`](LICENSE)); the preprint manuscript ([`paper/main.pdf`](paper/main.pdf)) is licensed under **CC-BY-4.0**.

```bibtex
@misc{li2026luckyspec,
  title         = {LuckySpec: Window-Aware Expert Pruning for Speculative Decoding in Sparse Mixture-of-Experts Models},
  author        = {Liangrui Li},
  year          = {2026},
  month         = dec,
  publisher     = {Zenodo},
  doi           = {10.5281/zenodo.25074813},
  url           = {https://doi.org/10.5281/zenodo.25074813},
  note          = {Code: https://github.com/larryllr/LuckySpec}
}
```
