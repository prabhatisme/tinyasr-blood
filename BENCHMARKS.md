# Parity and Benchmarks: tinyasr_blood vs. upstream Rust tinyasr

## Environment

- Machine: Apple M1, 8 GB RAM (`8589934592` bytes), macOS 27.4, arm64
- Blood: `blood 0.0.28 (#43475fb3, store vintage #b6a0044a)`
- Rust: `rustc 1.101.0`, `cargo 1.101.0`
- Upstream `tinyasr` commit: `c2e03f26442ab2e4b9e14c3919a85eede2f86d84`
- Models tested: `en-es-it-pt.tzf` (35 MB uncompressed) and `silero_vad.onnx` (2.1 MB uncompressed)
- Test clips (16 kHz mono PCM WAV generated with macOS `say` + `ffmpeg`):
  - `clip1.wav`: 5.218 s (83,488 samples)
  - `clip2.wav`: 6.09275 s (97,484 samples)
- Decoding mode: offline `Transcription`, single-threaded, `lang = en`, `beam = 1` (greedy)

## Real-Model Parity Results

| Clip | Transcript exact match | Word count (Rust / Blood) | Word timestamps exact match | VAD chunks | VAD max abs diff | VAD mean abs diff |
| --- | --- | --- | --- | --- | --- | --- |
| `clip1.wav` | Yes | 13 / 13 | Yes (exact on all 13 words with round-to-nearest `i8x32.sdot`) | 163 / 163 | `0.00002030` | `0.00000074` |
| `clip2.wav` | Yes | 15 / 15 | Yes (exact on all 15 words) | 190 / 190 | `0.00006296` | `0.00000095` |

Exact transcripts produced identically by both Rust and Blood:
- `clip1.wav`: `Hello world! This is a quick speech recognition benchmark running on Apple Silicon.`
- `clip2.wav`: `The quick brown fox jumps over the lazy dog, testing streaming transcription and pause detection.`

Note: Encoder intermediate tensor diff and `fbank` elementwise max abs diff were not dumped directly by the Rust CLI; Blood reported `FBANK_FRAMES=522 FBANK_SUM=-231401.1048073566` (`clip1`) and `FBANK_FRAMES=609 FBANK_SUM=-281085.9553313854` (`clip2`). End-to-end transcript and word timestamps matched identically across both clips.

## Performance Comparison (Single-Thread, Release Builds)

### clip1.wav (5.218 s audio, beam = 1)

| Implementation | Load (ms) | Decode (s) | RTF (decode / audio) | Wall (s) | Peak RSS (bytes) |
| --- | --- | --- | --- | --- | --- |
| Rust default SIMD (`sdot`) | 187.565 | 0.135053 | 0.025882 | 0.64 | 85,983,232 (82.0 MiB) |
| Blood v0.0.28 (2D tiled `i8x32.sdot`, 2x4) | 172.392 | 1.804269 | 0.345778 | 2.41 | 313,769,984 (299.2 MiB) |
| Blood v0.0.28 (tiled `i8x32.sdot`, single buffer) | 172.392 | 1.953750 | 0.374425 | 2.21 | 315,375,616 (300.8 MiB) |
| Blood v0.0.28 (`std.simd.i8x16.sdot`, dual buffer) | 172.392 | 2.218371 | 0.425138 | 2.47 | 376,111,104 (358.7 MiB) |
| Rust scalar (`TINYASR_KERNEL=scalar`) | 166.970 | 11.029710 | 2.113781 | 11.21 | 86,507,520 (82.5 MiB) |
| Blood v0.0.28 (scalar quant GEMM + `f32x8`) | 190.821 | 24.603936 | 4.715204 | 25.17 | 259,391,488 (247.4 MiB) |

### clip2.wav (6.09275 s audio, beam = 1)

| Implementation | Load (ms) | Decode (s) | RTF (decode / audio) | Wall (s) | Peak RSS (bytes) |
| --- | --- | --- | --- | --- | --- |
| Rust default SIMD (`sdot`) | 108.254 | 0.157184 | 0.025798 | 0.27 | 88,588,288 (84.5 MiB) |
| Blood v0.0.28 (2D tiled `i8x32.sdot`, 2x4) | 162.648 | 2.103770 | 0.345291 | 2.32 | 324,501,504 (309.5 MiB) |
| Blood v0.0.28 (tiled `i8x32.sdot`, single buffer) | 162.648 | 2.236191 | 0.367025 | 2.45 | 322,125,824 (307.2 MiB) |
| Blood v0.0.28 (`std.simd.i8x16.sdot`, dual buffer) | 162.648 | 2.554243 | 0.419227 | 2.81 | 381,370,368 (363.7 MiB) |
| Rust scalar (`TINYASR_KERNEL=scalar`) | 116.572 | 12.670664 | 2.079630 | 12.79 | 89,210,880 (85.1 MiB) |
| Blood v0.0.28 (scalar quant GEMM + `f32x8`) | 220.700 | 28.304967 | 4.645680 | 28.62 | 265,125,888 (252.8 MiB) |

### Key Takeaways

- **Accuracy:** Exact transcript **and** exact word-timestamp parity on both real speech clips against `en-es-it-pt.tzf` (13/13 on `clip1`, 15/15 on `clip2`). Switching activation quantization to exact round-to-nearest fixed the previous 2 word-boundary shifts on `clip1`.
- **SIMD speedup inside Blood:** Moving from scalar `quant_gemm` to 2D-tiled (2 output × 4 input) `std.simd.i8x32.sdot` / `i8x16.sdot` cut decode time by **13.6x** (`24.60 s -> 1.80 s` on `clip1`, `28.30 s -> 2.10 s` on `clip2`), reaching **~2.9x faster than real time** (`0.35` RTF).
- **Speed vs. scalar Rust:** Blood 2D-tiled `i8x32.sdot` is **~6.1x faster** than `TINYASR_KERNEL=scalar` Rust (`0.35` vs `2.08–2.11` RTF).
- **Memory drop:** Removing duplicate packed `q4`/`q8` buffers inside `Quant` lowered peak RSS by **~54–59 MiB** (`358.7 -> 299.2 MiB` on `clip1`, `363.7 -> 309.5 MiB` on `clip2`).
- **Speed gap vs. default SIMD Rust:** Upstream Rust's tiled NEON `sdot` kernels (`0.026` RTF, ~38.7x real time) remain **~13.4x faster** than Blood's current 2D `sdot` loop.

## Binary Size

| Binary | Unstripped (bytes) | Stripped (bytes) |
| --- | --- | --- |
| Rust `tinyasr_bench_rs` (`opt-level=3`, `lto="thin"`) | 1,066,528 (1.02 MiB) | 910,784 (889 KiB) |
| Blood `tinyasr_bench_blood` (`--release`) | 732,592 (715 KiB) | 732,616 (715 KiB) |

Blood's stripped native binary is **19.6% smaller** than Rust's stripped native binary.

WASM gzipped size was **not measured** because `wasm-ld` is not installed in this environment.

## Repro Commands

```sh
# Build Rust harness
cd /Users/pb/Workspace/3-experimentals/tinyasr-blood/bench_rs
cargo build --release

# Build Blood harness
cd /Users/pb/Workspace/3-experimentals/tinyasr-blood/tinyasr_blood
export PATH="$HOME/.blood/bin:$PATH"
blood build bench_cli.blood -o ../test_data/tinyasr_bench_blood --release

# Run benchmarks
cd /Users/pb/Workspace/3-experimentals/tinyasr-blood/test_data
/usr/bin/time -l ../bench_rs/target/release/tinyasr_bench_rs en-es-it-pt.tzf silero_vad.onnx clip1.wav en 1
TINYASR_KERNEL=scalar /usr/bin/time -l ../bench_rs/target/release/tinyasr_bench_rs en-es-it-pt.tzf silero_vad.onnx clip1.wav en 1
/usr/bin/time -l ./tinyasr_bench_blood en-es-it-pt.tzf silero_vad.onnx clip1.wav en 1
```
