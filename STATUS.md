# tinyasr Blood v0.0.28 status

All changes are inside `tinyasr_blood/`. `tinyasr-src/` was read only.

## Batch 1

Fbank, ONNX tensor parsing, text processing, and VAD ports remain in place. Their original tests still pass.

## Batch 2

Context graph, scalar and quantized kernels, TZF reader, and language metadata remain in place. Batches 1 and 2 together have 33 original passing tests.

## Batch 3

Scalar attention, activation and convolution kernels, the Zipformer2 loader, encoder, decoder, greedy and beam RNN-T and TDT search, context bias, end-of-turn head, and streaming cache remain in place. Its eight synthetic tests still pass.

## Batch 4

`file.blood` supplies chunked offline `Transcription` with incremental VAD, silence boundaries, end-of-turn checks, pause compression, decoding, frame remapping, timed words, punctuation, context, progress, and audio drainage. `session.blood` supplies live `Session` with streaming tokens, periodic full decode, sentence agreement, forced cuts, end-of-turn events, finish, and context bias. `lib.blood` supplies `Files`, `Models`, `Options`, and root-level wrappers. Its four added tests still pass.

## Batch 5

- `tinypar.blood` parses TPAR4 headers, f16 and q4g64 tensors, validates required shapes, computes language-specific sentence features and four-layer attention inference, and supplies streaming `ParaState` and batch paragraph formatting. Synthetic in-memory TPAR4 tests cover load, rejection, normalized prediction, sentence continuity, and scored line breaks.
- `lid_gemm.blood` ports row and column panel packing and scalar GEMM, and adds q4 group dequantization. Tests cover panel boundaries, bias, empty outputs, and nibble order.
- `lid.blood` parses tinylid v1 float and q4 tensors, language and sister metadata, Whisper-style mel features, encoder layers, attention pooling, language probabilities, restriction, candidate selection, resampling, and Silero VAD speech selection. Synthetic in-memory model tests cover loading, inference, a transformer layer, VAD, selection, resampling, q4 groups, and malformed input.
- `Models.set_para` loads optional TPAR4 bytes. `Transcription.next` and live `Session` commits use that model when present. Existing `Files`, `Models.load`, `Session`, and `Transcription` entry points remain valid.
- Thirteen tests were added in Batch 5. All 45 Batch 1–4 tests still pass.

## Batch 6

- `zapformer.blood` now ports the 3x3 convolution front end, ConvNeXt depthwise and pointwise stage, angular relative basis, RMS and causal sequence norms, feed-forward, causal convolution, relative attention with chunk masking, layer residuals, stacks, tensor loader, and encoder inference. `Model.from_tensors` recognizes `arch=zapformer`, and offline and live entry points route through the encoder. Synthetic in-memory weights test the blocks and full front end; a synthetic tensor map tests the loader and integrated encode path. Inputs shorter than nine frames return no encoder output because the three valid temporal convolutions cannot produce a frame.
- `kernels.blood` uses `std.simd.f32x8` load and multiply in `dot`, `gemv`, and `gemm`. It accumulates product lanes in original scalar order and handles all tails. The new equivalence test checks lengths 0–39 plus biased GEMV and GEMM against scalar loops. Interleaved quantized layouts remain scalar because gathering and per-group scaling do not map cleanly to contiguous f32 SIMD loads.
- `Model.from_file(path)` and `Models.load_file(asr_path, vad_path)` read through `std.sys.Fs` and reuse the existing byte loaders. An in-memory `MemFs` test checks both success and missing files. These entry points read whole files into memory; they do not have Rust's streaming tensor reader.
- Five tests were added. All 58 Batch 1–5 tests still pass.

## Remaining work and limits

- Production checkpoint parity, real speech accuracy, event timing, memory use, and throughput have not been measured. Synthetic tests use small models. The tinylid mel front end uses a scalar direct Fourier transform, so long clips and `Mode.Exact` need performance work.
- Zapformer quantized weights are dequantized to f32 in its projection and front-end loader; its attention, convolution, and SIMD paths have synthetic tests but no production checkpoint parity or throughput measurement. Quantized GEMM remains scalar.
- Paragraph formatting in file and live output currently uses committed text without future decoded lookahead. The `ParaState.format_piece` API accepts lookahead text, but the file and session schedulers do not yet supply it. Live finish does not issue a retrospective paragraph `Replace`.
- Batch 4 still has no caller clock hook or automatic slow-stream fallback, does not reuse file end-of-turn encoder output for decode, and has simplified stream-tail deduplication. The Blood API owns `Files` bytes and clones `Models` into sessions; Rust borrows them.
- Batch 3 still lacks `serial_dec` scheduling, production numerical parity, architecture-specific matrix layouts, and fused integer activation quantization. Batch 2 Unicode and orthographic context edge cases remain unverified against Rust.
- Other unported Rust modules include the FFI, parallel scheduler, pool, compatibility, and no-std runtime modules.

## Verification

Toolchain: Blood v0.0.28. From `tinyasr_blood/`, the required command completed with exit code 0:

`PATH="$HOME/.blood/bin:$PATH" blood check && PATH="$HOME/.blood/bin:$PATH" blood test && PATH="$HOME/.blood/bin:$PATH" blood lint`

~~~text
ok: check
ok listed=0 picked=63 executed=1 passed=63 failed=0 skipped=0 refused=0 cached=62
ok: 0 lint findings
~~~
