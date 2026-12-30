# Rust vs Blood vs Rattle Comparison for tinyasr

## Hard Blocker for Building Rattle Locally

A compiled and benchmarked Rattle variant of `tinyasr` cannot be built or run on this machine.

Per `anthropics/rattle/rattle/README.md` (verified 2026-12-31):

- Target platform: **x86-64 Linux with AVX2 only** (no macOS, no arm64 / Apple Silicon, no glibc).
- Prebuilt binaries: none published on GitHub Releases.
- Bootstrap build requirements: **4 to 6 hours on 12 cores**, **32 GiB RAM**, rustup (`x86_64-unknown-linux-musl`), Bazelisk (`bazel`), GNU coreutils 8.31+, and Bash 4.4+.
- Using a built Rattle compiler: **16 GiB RAM**, **~10 GB disk** (**100 GB disk** for tests).
- Status: unmaintained research preview, not security audited.

This machine is:

- Apple M1 (arm64, no x86-64 AVX2)
- macOS 27.4 (not Linux)
- 8 GB RAM (`8589934592` bytes)
- 18 GiB free disk
- No `bazel` / `bazelisk` / `qemu-x86_64` / `colima` / `lima` / `orbctl` installed

Because Rattle cannot run on Apple M1 macOS with 8 GB RAM, no unverified `.rt` source files were fabricated and no Rattle benchmark numbers are claimed.

## Language and Toolchain Comparison

| Aspect | Rust (`tinyasr`) | Blood v0.0.28 (`tinyasr_blood`) | Rattle (`anthropics/rattle`) |
| --- | --- | --- | --- |
| Status | Mature production toolchain | Pre-alpha research/early release | Unmaintained research preview |
| Platform support | macOS arm64, Linux, Windows, WASM | macOS arm64, Linux, experimental Windows, WASM | x86-64 Linux only (AVX2, no glibc) |
| Safety model | Ownership + borrow checker + lifetimes | Ownership + typed effects, no lifetimes, no GC | Ownership + Polonius + AnTT dependent-type contracts + verified MIR-to-x86 backend |
| Formal proofs | No (external tools optional) | Property tests + `verify` model checker | End-to-end proofs from `requires`/`ensures` contracts down to x86-64 Linux machine bytes |
| Build workflow | `cargo` (seconds) | `blood` incremental cache (sub-second checks) | Bazel + AnTT; 4–6 h bootstrap on 12 cores / 32 GiB RAM |
| SIMD story | Mature NEON `sdot`/`smmla`, AVX2, AVX-512, WASM SIMD128 | Built-in `std.simd.i8x16.sdot`, `f32x8` | Verified inline AVX-512 examples on x86-64 Linux |
| Local M1 `clip1.wav` decode (5.218 s, beam 1) | 0.135 s (RTF 0.026) NEON / 11.030 s (RTF 2.114) scalar | 2.218 s (RTF 0.425) `i8x16.sdot` / 24.604 s (RTF 4.715) scalar | Not runnable on M1 macOS |
| Local M1 `clip1.wav` peak RSS | 82.0 MiB (NEON) / 82.5 MiB (scalar) | 358.7 MiB (`sdot`) / 247.4 MiB (scalar) | Not runnable on M1 macOS |
| Stripped native binary (`bench_cli`) | 910,784 bytes (889 KiB) | 732,544 bytes (715 KiB) | Not runnable on M1 macOS |

## What You Need to Build a Real Rattle Variant

If you want to build and benchmark a real Rattle port later:

1. Provision an **x86-64 Linux** cloud VM with **AVX2**, **32 GiB RAM**, **12+ cores**, and **100+ GB disk**.
2. Clone `https://github.com/anthropics/rattle` and install rustup + `x86_64-unknown-linux-musl` + Bazelisk (`bazel`).
3. Run `./bootstrap.sh` inside `rattle/` (4 to 6 hours) to produce `build/rattle`.
4. Port `tinyasr` incrementally using Rattle's Rust dialect mode (`--unproved` first for iteration, then add `requires`/`ensures` contracts and AnTT proofs for `fbank`, `kernels`, `onnx`, `vad`, and `model`).
5. Run the exact same `en-es-it-pt.tzf` + `silero_vad.onnx` + `clip1.wav`/`clip2.wav` comparison on that Linux host alongside Linux x86-64 Rust and Blood builds.
