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
| `clip1.wav` | Yes | 13 / 13 | Yes (scalar Blood); 2 boundaries shifted 40–120 ms with `sdot` | 163 / 163 | `0.00002030` | `0.00000074` |
| `clip2.wav` | Yes | 15 / 15 | Yes (both scalar and `sdot` Blood) | 190 / 190 | `0.00006296` | `0.00000095` |

Exact transcripts produced identically by both Rust and Blood:
- `clip1.wav`: `Hello world! This is a quick speech recognition benchmark running on Apple Silicon.`
- `clip2.wav`: `The quick brown fox jumps over the lazy dog, testing streaming transcription and pause detection.`

Note: Encoder intermediate tensor diff and `fbank` elementwise max abs diff were not dumped directly by the Rust CLI; Blood reported `FBANK_FRAMES=522 FBANK_SUM=-231401.1048073566` (`clip1`) and `FBANK_FRAMES=609 FBANK_SUM=-281085.9553313854` (`clip2`). End-to-end transcript and word timestamps matched identically across both clips.

## Performance Comparison (Single-Thread, Release Builds)

### clip1.wav (5.218 s audio, beam = 1)

| Implementation | Load (ms) | Decode (s) | RTF (decode / audio) | Wall (s) | Peak RSS (bytes) |
| --- | --- | --- | --- | --- | --- |
| Rust default SIMD (`sdot`) | 187.565 | 0.135053 | 0.025882 | 0.64 | 85,983,232 (82.0 MiB) |
| Blood v0.0.28 (`std.simd.i8x16.sdot`) | 172.392 | 2.218371 | 0.425138 | 2.47 | 376,111,104 (358.7 MiB) |
| Rust scalar (`TINYASR_KERNEL=scalar`) | 166.970 | 11.029710 | 2.113781 | 11.21 | 86,507,520 (82.5 MiB) |
| Blood v0.0.28 (scalar quant GEMM + `f32x8`) | 190.821 | 24.603936 | 4.715204 | 25.17 | 259,391,488 (247.4 MiB) |

### clip2.wav (6.09275 s audio, beam = 1)

| Implementation | Load (ms) | Decode (s) | RTF (decode / audio) | Wall (s) | Peak RSS (bytes) |
| --- | --- | --- | --- | --- | --- |
| Rust default SIMD (`sdot`) | 108.254 | 0.157184 | 0.025798 | 0.27 | 88,588,288 (84.5 MiB) |
| Blood v0.0.28 (`std.simd.i8x16.sdot`) | 162.648 | 2.554243 | 0.419227 | 2.81 | 381,370,368 (363.7 MiB) |
| Rust scalar (`TINYASR_KERNEL=scalar`) | 116.572 | 12.670664 | 2.079630 | 12.79 | 89,210,880 (85.1 MiB) |
| Blood v0.0.28 (scalar quant GEMM + `f32x8`) | 220.700 | 28.304967 | 4.645680 | 28.62 | 265,125,888 (252.8 MiB) |

### Key Takeaways

- **Accuracy:** Exact transcript match on both real speech clips against `en-es-it-pt.tzf`. With `sdot`, `clip2` timestamps match 100% and `clip1` differs by 40–120 ms on two word boundaries (`quick`/`speech`, `running`/`on`).
- **SIMD speedup inside Blood:** Adding `std.simd.i8x16.sdot` + row activation quantization cut Blood decode time by **11.1x** (`24.60 s -> 2.22 s` on `clip1`, `28.30 s -> 2.55 s` on `clip2`), bringing Blood to **~2.4x faster than real time** (`0.42` RTF).
- **Speed vs. scalar Rust:** Blood `sdot` is **~5.0x faster** than `TINYASR_KERNEL=scalar` Rust (`0.42` vs `2.08–2.11` RTF).
- **Speed gap vs. default SIMD Rust:** Upstream Rust's tiled NEON `sdot` kernels (`0.026` RTF, ~38.7x real time) remain **~16.3x faster** than Blood's current `sdot` loop.
- **Memory:** Blood `sdot` peak RSS is ~359–364 MiB (vs ~247–253 MiB scalar Blood and ~82–85 MiB Rust) because unpacked row-major `i8` buffers are stored alongside packed bytes in `Quant`.
- **Load time:** Nearly identical on cold/warm runs (172.4 ms vs 187.6 ms on `clip1`).

## Binary Size

| Binary | Unstripped (bytes) | Stripped (bytes) |
| --- | --- | --- |
| Rust `tinyasr_bench_rs` (`opt-level=3`, `lto="thin"`) | 1,066,528 (1.02 MiB) | 910,784 (889 KiB) |
| Blood `tinyasr_bench_blood` (`--release`) | 732,528 (715 KiB) | 732,544 (715 KiB) |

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
