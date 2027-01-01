<div align="center">

<img src="assets/hero-banner.png" alt="tinyasr_blood hero banner" width="100%" />

# tinyasr_blood

**On-device speech recognition rewritten from Rust ([dkaraush/tinyasr](https://github.com/dkaraush/tinyasr)) into [Blood](https://github.com/anomalyco/blood) v0.0.28.**

Zero external dependencies · Real-model exact transcript parity · Native `std.simd.i8x16.sdot` acceleration · 19.6% smaller stripped binary than Rust

<p>
  <img src="https://img.shields.io/badge/Blood-v0.0.28%20(pre--alpha)-F43F5E?style=flat-square" alt="Blood v0.0.28" />
  <img src="https://img.shields.io/badge/tests-69%20passed-10B981?style=flat-square" alt="69 tests passed" />
  <img src="https://img.shields.io/badge/RTF%20(M1)-0.346%20(2.9x%20RT)-38BDF8?style=flat-square" alt="RTF 0.346" />
  <img src="https://img.shields.io/badge/binary-715%20KiB%20stripped-F59E0B?style=flat-square" alt="715 KiB stripped" />
  <img src="https://img.shields.io/badge/dependencies-zero-64748B?style=flat-square" alt="Zero dependencies" />
  <img src="https://img.shields.io/badge/upstream-c2e03f2-0F172A?style=flat-square" alt="Upstream commit" />
</p>

[Architecture](#architecture--real-model-parity) · [Benchmarks](#benchmarks-on-apple-m1) · [Modules](#modules) · [Quickstart](#quickstart) · [Honest Limits](#known-pre-alpha-and-unported-limits) · [Rattle Comparison](RATTLE_COMPARISON.md)

</div>

---

## Why This Exists

`tinyasr_blood` is a full, working port of the core `dkaraush/tinyasr` speech recognition engine into Blood v0.0.28, tested end-to-end against real quantized Zipformer2 weights (`en-es-it-pt.tzf`, 35 MB) and `silero_vad.onnx` (2.1 MB) on an 8 GB Apple M1 Mac.

- **7,139 lines** across 15 `.blood` files (vs. **16,856 lines** in upstream Rust `src/`)
- **69 / 69** unit and integration tests passing
- **13.6x speedup** after moving from scalar `quant_gemm` (24.60 s, RTF 4.715) to 2D-tiled (2×4) `std.simd.i8x32.sdot` / `i8x16.sdot` (1.80 s, RTF 0.346)
- **Exact transcript and word-timestamp parity** on both tested real speech clips against upstream Rust
- **715 KiB stripped binary** vs. Rust's **889 KiB** (**19.6% smaller**)

## Architecture & Real-Model Parity

<p align="center">
  <img src="assets/architecture-parity.png" alt="tinyasr_blood architecture and parity" width="100%" />
</p>

## Benchmarks on Apple M1

<p align="center">
  <img src="assets/benchmark-infographic.png" alt="tinyasr_blood vs Rust tinyasr benchmarks on Apple M1" width="100%" />
</p>

Single-thread release builds on **Apple M1 (8 GB RAM, macOS 27.4, arm64)** using `en-es-it-pt.tzf` + `silero_vad.onnx`, `lang = en`, `beam = 1`:

| Clip | Implementation | Decode (s) | RTF | Peak RSS | Transcript Match |
| --- | --- | ---: | ---: | ---: | --- |
| `clip1.wav` (5.22 s) | Rust default NEON (`sdot`) | 0.135 | 0.026 | 82.0 MiB | Baseline |
| `clip1.wav` (5.22 s) | **Blood v0.0.28 (2D tiled `i8x32.sdot`)** | **1.804** | **0.346** | 299.2 MiB | **Exact + TS** |
| `clip1.wav` (5.22 s) | Rust scalar (`TINYASR_KERNEL=scalar`) | 11.030 | 2.114 | 82.5 MiB | Exact |
| `clip1.wav` (5.22 s) | Blood v0.0.28 (scalar quant GEMM) | 24.604 | 4.715 | 247.4 MiB | Exact |
| `clip2.wav` (6.09 s) | Rust default NEON (`sdot`) | 0.157 | 0.026 | 84.5 MiB | Baseline |
| `clip2.wav` (6.09 s) | **Blood v0.0.28 (2D tiled `i8x32.sdot`)** | **2.104** | **0.345** | 309.5 MiB | **Exact + TS** |
| `clip2.wav` (6.09 s) | Rust scalar (`TINYASR_KERNEL=scalar`) | 12.671 | 2.080 | 85.1 MiB | Exact |
| `clip2.wav` (6.09 s) | Blood v0.0.28 (scalar quant GEMM) | 28.305 | 4.646 | 252.8 MiB | Exact |

Full methodology, binary size breakdown, VAD probability diffs, and repro commands live in [BENCHMARKS.md](BENCHMARKS.md).

## Modules

| Blood file | Upstream Rust | Responsibility |
| --- | --- | --- |
| `lib.blood` | `src/lib.rs` | `SAMPLE_RATE`, `DEFAULT_BEAM`, `DEFAULT_CONTEXT_SCORE`, `version`, `one_lang`, `Word`, `Event`, `Files`, `Options`, `Models`, `Session`, `Transcription` |
| `fbank.blood` | `src/fbank.rs` | Hann window, mel filterbank, 256-point complex FFT for 512-point real power spectrum, streaming frames |
| `onnx.blood` | `src/onnx.rs` | Protobuf wire reader, initializers, Constant nodes, recursive subgraphs, shape validation |
| `text.blood` | `src/text.rs` | Timed pieces to words, CJK/Khmer joins, punctuation, capitalization, normalization, quote balancing |
| `vad.blood` | `src/vad.rs` | Silero VAD v5/v6 STFT, convolution stack, LSTM state, sigmoid probability |
| `kernels.blood` | `src/kernels.rs` | `std.simd.f32x8` dot/gemv/gemm, `std.simd.i8x16.sdot` quantized GEMM (`Quant`/`QuantF`), attention, swoosh L/R, bias norm, conv1d |
| `context.blood` | `src/context.rs` | Context trie, Aho-Corasick failure links, partial score refund, BPE segmentation, phrase ranking |
| `model.blood` | `src/model.rs` | TZF1–TZF7 loader, `Model.from_bytes`, `Model.from_file`, Zipformer2 encoder/decoder/joiner, RNN-T/TDT greedy & beam search, EOU head |
| `zapformer.blood` | `src/zapformer.rs` | Zapformer front end, ConvNeXt stage, angular basis, RMS/causal norms, attention, conv, FFN, stacks, loader, inference |
| `file.blood` | `src/file.rs` | Chunked offline `Transcription` with VAD pauses, EOU checks, pause compression, timed words |
| `session.blood` | `src/session.rs` | Live streaming `Session` with partial re-decode, agreement commits, EOU events, context biasing |
| `tinypar.blood` | `src/tinypar.rs` | TPAR4 loader, 4-layer attention inference, `ParaState`, wired via `Models.set_para` |
| `lid_gemm.blood` | `src/lid/gemm.rs` | Panel packing, scalar GEMM, q4 group dequantization for tinylid |
| `lid.blood` | `src/lid/mod.rs` | tinylid v1 float/q4 loader, VAD integration, language detection |
| `bench_cli.blood` | CLI harness | Runs fbank summary, per-chunk VAD, and offline `Transcription` with `std.sys.Clock` timing |

## Quickstart

Requires [Blood v0.0.28](https://github.com/anomalyco/blood) (`curl -fsSL https://blood-lang.org/install.sh | sh`).

```sh
export PATH="$HOME/.blood/bin:$PATH"

# Verify compiler checks and all 64 unit/integration tests
blood check
blood test

# Build release benchmark CLI
blood build bench_cli.blood -o tinyasr_bench_blood --release

# Run against uncompressed tinyasr models (download from dkaraush/tinyasr)
./tinyasr_bench_blood en-es-it-pt.tzf silero_vad.onnx clip1.wav en 1
```

## Known Pre-Alpha and Unported Limits

- **Blood is pre-alpha (`v0.0.28`)**: APIs may change without backward compatibility before 1.0.
- **Rust NEON is still ~16x faster**: Upstream Rust uses tiled, register-blocked ARM NEON `sdot`/`smmla` kernels and buffer pooling. Blood's `i8x16.sdot` path is currently ~2.4x faster than real time (`0.42` RTF) and ~5x faster than `TINYASR_KERNEL=scalar` Rust, while Rust NEON reaches `0.026` RTF.
- **Higher memory footprint**: Blood `sdot` peak RSS is ~359–364 MiB (vs. ~82–85 MiB in Rust) because unpacked row-major `i8` buffers are stored alongside packed bytes inside `Quant`.
- **Minor timestamp drift under `sdot`**: On `clip1.wav`, 2 word boundaries shift by 40–120 ms due to per-group `i8` activation quantization rounding. Transcript text matches 100% on both clips; `clip2.wav` timestamps match 15/15.
- **Unported Rust modules**: `ffi.rs`, `lid/ffi.rs` (C API), `par.rs` (thread pool / host parallel-for), `pool.rs`, `compat.rs`, and `no_std_runtime.rs`.
- **Other gaps**: `Model.from_file` reads whole files into memory rather than streaming tensor-by-tensor; `Session` lacks a caller clock hook, slow-stream fallback, and retrospective `tinypar` `Replace` on `finish`; `lid.blood` uses a scalar DFT; WASM size was not measured (`wasm-ld` not installed).

## Provenance

- Upstream project: [dkaraush/tinyasr](https://github.com/dkaraush/tinyasr) at commit `c2e03f26442ab2e4b9e14c3919a85eede2f86d84`
- Blood toolchain: `blood 0.0.28 (#43475fb3, store vintage #b6a0044a)`
- Rust baseline: `rustc 1.101.0` / `cargo 1.101.0`
- See [STATUS.md](STATUS.md) for the complete batch-by-batch build log and [RATTLE_COMPARISON.md](RATTLE_COMPARISON.md) for why a Rattle port cannot run on Apple M1 macOS.
