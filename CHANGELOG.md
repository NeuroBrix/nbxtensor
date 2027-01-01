# Changelog

All notable changes to nbxtensor are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.2] - 2027-01-01

Grouped maintenance and public-API release delivering direct host-tensor placement, native host bfloat16 conversion, Metal numerical parity fixes, and clean public API documentation.

### Added
- **Direct host-tensor placement (`nbxtensor.io.place_host_tensors`) and unified `parse_dtype` normalization**: preloaded host `Tensor` maps can be placed directly into `WeightArenas` without an intermediate host copy (including optional channels-innermost layout conversion and pooled host conversion via `io=(workers, executor)`). `place_held`, `held_form`, `place_in_arena`, and `place_host_tensors` normalize every dtype spelling emitted by the library through `parse_dtype` and refuse unsupported or unknown types by name.
- **Host conversion workspace pricing (`nbxtensor.io.convert_workspace_bytes`)**: public door returning the exact temporary host workspace in bytes required by `convert_into` for a given dtype pair, byte size, and worker count.
- **Public `_safe_softmax` doors**: exposed `aten::_safe_softmax` through the public functional and operation dispatch surface.
- **Complete Apple M4 Pro tuning profile ladders (`apple_m4_pro.yml`)**: expanded measured dimension ladders (`W`, `M`, `attention_rows`/`attention_keys`, `one_deep_columns`, `conv_patches`) for audio and long-sequence shapes.
- **Public operation-cache release and sweep-isolation doors**: exposed `nbxtensor.memory.release_operation_caches`, `nbxtensor.backend.frozen_plan.recording_suspended`, `nbxtensor.backend.launcher.drop_bench_flush`, `nbxtensor.memory.slab.unmeasured`, and `AllocatorInterceptor.unmeasured`.

### Fixed
- **Exact `aten::_safe_softmax` on all-`-inf` masked rows**: rows masked entirely to `-inf` now return `0` instead of `NaN`, matching PyTorch semantics.
- **`linalg.vector_norm` over empty `dim=()` and canonical `device_label`**: `linalg.vector_norm` reduces over all axes when `dim=()`, and `device_label` formats `"kind:index"` consistently under the detected backend.
- **Metal numerical parity and session timing**: added device-profile `precision.attention_weights` (`single` vs `operand`), preserved unrounded scaled `Q` in flash attention, fused convolution bias addition before single rounding in `conv2d` and depthwise `conv2d`, improved negative-input `softplus` precision via `log1p(exp(x))`, paused kernel-time sessions during cold tuning sweeps, and recorded kernel names for replayed launches.
- **Idle-reclaimed block reuse in `SegmentPool`**: blocks freed by idle reclaim are served before requesting new allocations from the device driver.
- **Complete device-context teardown and replay-plan generation checks**: resetting a device context clears fault buffers and operation-held caches, and replaying a plan recorded before a context reset refuses cleanly naming both generations; `where` and `masked_fill` also dispatch strided layouts accurately (`_BY_STRIDES_BESIDE_ANYTHING`).
- **Tuning cache read-back and cold-sweep isolation**: `seed_late` reads back tuning entries recorded at profile-capped or certified `num_stages` depths without re-sweeping in subsequent processes, and runtime cold sweeps suspend active plan recording, restore declared mutated inputs, and release benchmark scratch buffers without inflating caller memory watermarks.
- **Bit-level IEEE `float32` subnormal rounding and remainders, and strict `float64` launch validation**: `floor`, `ceil`, `trunc`, `round`, `fmod`, `remainder`, and `floor_divide` decide `float32` subnormals on their bits on GPUs that flush subnormals in arithmetic or comparisons; kernel launches over `float64` operands are refused by name on backends without `float64` compute while pure byte-copy operations and complex indexed writes preserve all bits; matrix-vector `gemv` kernels resolve via module binding.

### Performance
- **Native Rust host `bfloat16` to `float16` conversion (`convert_bf16_to_fp16_into`)**: single native loop releasing the GIL once per call (`py.allow_threads`) with no intermediate temporary buffer.
- **Byte-balanced parallel host narrow conversion (`convert_read_bound`)**: distributes host weight conversions across workers by byte volume, eliminating small-tensor thread oversubscription on high-core hosts, and reuses step buffers in `f32_to_bf16_bits`.
- **Native `MT19937` Box-Muller FMA seeded normal draws and recurrence hoisting**: seeded `randn` / `randn_like` draws execute in native code with bit-exact parity, and `_lstm_run_direction` hoists repeated projection preparation outside the per-step Python loop.

### Documentation
- Cleaned internal historical notes from `docs/API.md` and aligned `README.md` for public API documentation publishing.

## [0.2.1] - 2026-12-30

### Added
- **Native view tracking (`Tensor.is_view()` and `Tensor.from_raw(..., is_view=...)`)**: tensors record natively whether they alias another storage, so arena release and `break_aliases` copy views only and keep tied weights shared without copying.
- **`FrozenPlan` input isolation and explicit retirement (`retire()`)**: frozen plans stage private copies of their inputs across record and replay, retain the cached tensors their launches read, and expose `retire()` for deterministic teardown.
- **Quantized host spill and sliding-window management in `PagedKVCache`**: spilled pages preserve the cache quantization format (`fp8`, `int8`, `int4`) through a bounded staging buffer; `PagedKVCache` also supports dropping a token interval with left rotation and releasing card memory through a public door.
- **Zero-sized tensor support in reductions and `linalg.vector_norm`**: reduction kernels and `linalg.vector_norm` handle tensors with a zero-length axis cleanly across backends.
- **`fused_moe` activations**: added `gelu` and `gelu_tanh` activation support across all `fused_moe` execution routes.
- **Host conversion throughput**: LUT-based `bf16` to `f16` conversion, bit-order `bf16_abs_max`, and a CPU-core host conversion pool (`nbxtensor.dtype`, `nbxtensor.io`).
- **API reference coverage**: every exported public symbol has a verified public door and a tested entry in the API reference.
- **`nbxtensor.tuning.conv3d_chunked_cost`: what a 3-D convolution run in chunks of output frames holds.** `nbxtensor.nn.functional.conv3d_chunked` now declares its workspace and its output as every other operation does, so a caller can plan it instead of the whole convolution where memory is short. `nbxtensor.ops.launch_keys.conv_launches(..., chunked=True)` derives the certified entries that run reads, one set per distinct chunk length.
- **`nbxtensor.io.read_pickled_tensors`: the tensors of a file `torch.save` wrote, without PyTorch and without running anything the file says.** One tensor or a dictionary of them, shared, stepped and repeated storages, unsigned types and the stream PyTorch wrote before 1.6 included; a file that names anything but a tensor is refused by that name, and what its tensors repeat takes at most 1 GiB past its size.
- **`nbxtensor.audio`: what a model takes from torchaudio, without PyTorch.** `resample` is the windowed sinc of torchaudio (hann or kaiser), 2e-7 from the exact definition; `mel_spectrogram` is its mel power spectrogram, within 1e-5 of its largest value; `kaldi_fbank` is Kaldi's log mel filterbank, the features speaker encoders are trained on. All three run on the host, so they give the same numbers on every device, and take every parameter of the filter from the caller.
- **`nbxtensor.host_ops`: ATen operations on numpy arrays, on the host.** `evaluate("aten::sin", (x,))` computes at the width of its arrays, and operands of several dtypes meet at the one ATen gives them; a position table is exact there on a device without float64. What it does not compute is refused by name.
- **`nbxtensor.vision.resize_bicubic`: torchvision's antialiased bicubic resize, without PyTorch.** An 8-bit picture resized in whole numbers has torchvision's own bytes; `in_float32=True` is its older function, computed in fp32 and rounded once. It runs on the host, on a numpy array.
- **`nbxtensor.log10` and `nbxtensor.log2`**, and the graph operations `aten::log10` and `aten::log2`: element-wise, whole numbers read at the default float, as `log`.
- **`nbxtensor.nn.functional.prelu`**, and the graph operations `aten::prelu` and `aten::_prelu_kernel`: a leaky ReLU whose slope is learnt, one for all or one a channel, in one kernel that reads the slopes where they lie.
- **`nbxtensor.nonzero` and `nbxtensor.histc`**, and the graph operations `aten::nonzero` and `aten::histc`: the coordinates of every non-zero element, and a histogram over equal bins, as ATen defines them.
- `PagedKVCache.gather_card_pages(layer, which, positions, heads, dtype)`: the keys or values of the positions the card still holds of a sequence spilled to the host, contiguous; `host_spill.blocks` reads the ones before them. `gather_pages` keeps refusing such a sequence, and names both.
- **Key window over a paged KV cache.** A decode step, a multi-row decode step and a prefill chunk of `PagedKVCache` take `window`: the row at position p reads the keys p - window < k <= p only (sliding-window attention), for plain, int8, fp8 and int4 pages and for positions spilled to the host. The kernels start at the first readable key, so a windowed step costs its window and not the whole sequence. A prefill chunk also takes `spans`, position ranges whose rows read each other both ways whatever the window. `readable_keys` states the rule once on the host; `key_window` refuses a window that is not a positive whole number.
- **`avg_pool1d` operator & public functional API:** Added `avg_pool1d_wrapper`, registered `avg_pool1d` in op dispatch, and exposed `nbxtensor.nn.functional.avg_pool1d` supporting 2D `[C, L]` and 3D `[N, C, L]` inputs with scalar or 1-element sequence parameters.
- `Compute.graph_dtype` and `_conv_out_dtype`: under float16 compute unless the caller passes `contract_half=True`, convolution wrappers (`conv2d_wrapper`, `conv1d_wrapper`, `conv_transpose_wrapper`, `_conv3d_via_conv2d`) store their fp32 accumulator into float32 for wider-dtype graphs (`float32`/`bfloat16`) to prevent fp16 store overflow (> 65504) on fp16-only hardware, while keeping vendor-native float16 graphs and calibrated runs in float16.
- `ShardMaps.give_back(view, *, forget=False)`: `forget=True` removes the noted span record after giving its pages back (even if eviction raises), so one-shot mapped readers leave no accumulated span records behind.
- `Tensor.host_view()`: a numpy array over a tensor's own memory with no copy, where the device memory is host-addressable and for a tensor already on the host; writes through it are the tensor's and the array keeps the tensor alive. Where the memory is not host-addressable, or for a strided tensor, it refuses by name (`HostViewRefused`) and `numpy()` copies. Each backend states whether the host reads its device addresses, with its source (`device_facts.launch_facts()['host_reads_device_address']`).
- `nbxtensor.tuning.bench_flush_to_allocate()` says how many bytes the next timed bench allocates for its cache flush on the current device (0 once that device holds its scratch), so a caller prices a bench from the library's own figure.
- Op plans are keyed on which inputs share a buffer: `matmul(a, a)`, `scaled_dot_product_attention(q, q, q)` and `cat([a, a])` replay from their own plan, and a call on distinct buffers records another, each with its own bytes.
- The non-Metal op plans (CUDA, HIP, Level Zero) carry a kernel's scratch buffers and cached biases the way the Metal ones do, so attention replays from a plan there too.
- `scaled_dot_product_attention` replays from the native op plan after its first call at a given shape, scratch buffers and cached bias included, with the same bytes as before.
- Paged KV cache mode `fp8`: keys and values stored as float8 e4m3fn bytes (one per element, one fp32 scale per row, like `int8`), half the bytes of the fp16 cache. Encoded and decoded in integer and fp32 arithmetic, so the bytes are the same on every card (Volta, Metal, newer) with no capability gate; the append, decode-attention and gather kernels share the `int8` ones' launch signatures. `dequantize_pages_numpy` reads it. The scale and the codes use correctly rounded division, so they are numpy's on every card. Like `int8`, it is a lossy cache: the text can depart from the fp16 cache's.
- `PagedKVCache.decode_rows(layer, q, k, v, scale)`: a decode step of n new positions for one sequence (a speculative verify pass). The rows are appended in one launch that advances the device length once, and row i attends the keys up to its own position, reduced exactly as a one-token decode at that length would reduce them, so the attention bytes equal n one-token steps (checked across the 256-position split boundary). On an M4 Pro, 22 layers at 1000 positions, n = 2..5 rows take 2.9 to 5.6 ms against 11 to 21 ms for n one-token calls. One row is `decode` unchanged; several rows are refused by name for a batch above one, a spilled cache, a quantized KV cache, or more rows than the cache declares (`max_decode_rows`, default 8). `PagedKVCache.replay_key(bucket, rows=1)` and `replay_advance(rows=1)` carry the rows so a recorded step can be replayed.
- The autotune certifier can certify the fused residual RMS norm (`rmsnorm.residual_fused`): the harness draws the key's operands and judges every candidate against the float64 norm of the sum of x and the residual. Before, the certifier stopped on "no synthesizer" and a model fusing its residual swept the kernel at run time.
- `launch_keys.residual_rms_norm_launches` and `launch_keys.elementwise_launches`: the keys the fused residual RMS norm and the element-wise fusions (SwiGLU, GeGLU, adaLN modulation) form at their launch, computed from shapes and dtypes, so a census derived from a fused graph names the certified entries a run of it reads.
- `nbxtensor.fused_adaln_modulate(x_normed, scale, shift)`: the adaLN modulation `x * (1 + scale) + shift` of a diffusion transformer block in one kernel, bit for bit the chain of the three ops it replaces (each step rounded to the stored dtype); `scale` and `shift` are `[B, C]`, `[B, 1.., C]` or `[C]`, anything else is refused by name.
- `mm` at 2 to 4 rows (and up to the device file's `gemv_rows.max_rows` where the matrix unit does not take the product) is ONE launch that reads each weight tile once for all rows (`gemv_rows_kernel`), bit for bit what one GEMV launch per row gave (at 2 to 4 rows the bytes are those `mm` gave before; at 5 rows and above on a device that states the reach, where the product took the FMA GEMM, they are now the GEMV's, so a 5-row verify pass gives the one-token bytes): a decode step of several rows (a speculative verify pass, a small batch) reads the projection weights once, not once per row. It takes the tile the GEMV's own certificate names for the key (nothing is swept for it). A device file states `gemv_rows.max_rows` (4 to 8) where the matrix route is the slower one: Volta states 5 (measured on a V100: 1.2x to 3.0x faster at 2 to 5 rows, about the same at 8); an M4 Pro's matrix route at 5 to 8 rows is faster than the rows kernel, so Apple states none and keeps it. On an M4 Pro the 2 to 4 row products of the wide projections of a 1.1B model (5 632 or 32 000 outputs, or a 5 632 deep contraction) run 1.4x to 2.3x faster.
- `nbxtensor.io.read_stored_constants(path, keys=None)`: the constants a model container keeps in one safetensors file, read in ONE positioned read of the byte range covering the keys asked for (each a view into that one buffer, with its stored dtype and shape, ready for `constant_array`); a missing key, an unknown dtype code or a truncated file is refused by name.
- `nbxtensor.io.read_safetensors(path, keys=None, device="cpu", *, reader, chunk_bytes, slots, hold_as=None)` (module `nbxtensor.io.direct`): the tensors of a safetensors file read by positioned reads, never through a mapping of the file. The header is read once (`ShardLayout`) and every range checked against the file and against every other range; the tensors asked for are grouped into runs of adjacent byte ranges at most 64 KiB apart and within the read size (`coalesce`, `read_bound`), each run read by the process's weight reader across its workers. On the host a tensor held as stored is a view of its run's buffer and a converted one owns its bytes, the two read in runs apart. To a card with its own memory each chunk is read straight into one of `slots` page-locked staging slots and uploaded by non-blocking copies; a slot is reused only once the event recorded after its copies has completed, so the next read overlaps the previous upload; bfloat16 held as float16 is uploaded as stored and narrowed on the card in its own bytes, another conversion is made on the host straight into the slot. To a card that draws on host memory the bytes are read or converted straight into the card's memory, with no ring. A range outside the payload or not its shape's size, an overlap, a dtype code the table lacks, a truncated file, a read size or ring depth that is not an integer of 1 or more, or a held dtype (`hold_as`, `load_into_arenas`'s `held_dtype`) that is not a DType or that the stored dtype has no conversion to, is refused by name (`errors.ReadRefused`) before any byte is read; a staging slot's event is recorded even when an upload or the narrowing raises, so the ring is freed only after its copies. `direct_storage_status(path)` says whether GPUDirect Storage could read the file into device memory and, when not, why; the reader reads by positioned reads and logs that reason once per file system type.
- `nbxtensor.io.safetensors.convert_into(raw, stored, held, out, io=None)`: the one host conversion of every loader of the library, written straight into the destination's bytes and split across the loader's workers; a pair it cannot convert is refused by name. `Reader.read_bytes` and `safetensors.read_bytes` take `out=`, a buffer the bytes land in.
- `ops.autotune_certified.document_text(doc)` and `write_document(path, doc)`: a certified table is written with one line for each key, whole or not at all. Its content and its format are unchanged, and a table of 3.4 million lines takes 10 260; `restamp` writes through them.

### Removed
- The entries `set` and `_pack_padded_sequence` of the operation table, which computed nothing a graph asks, and the cross entropy kernel: `cross_entropy` is `nll_loss` of `log_softmax`, as ATen defines it.
- The graph dispatch no longer repairs a graph size that does not fit its input: `aten::expand` no longer puts the input's own extent in place of the graph's, and `aten::view` / `aten::reshape` no longer guess which axis changed; the report-only `NBX_RESHAPE_REPORT` and the `NBX_DEBUG_META_RESOLVE` log of those repairs are removed with them. A size that does not fit is refused by name (`ShapeRefused`, naming the axis and both shapes): it is a dimension frozen in the container, to rebuild with that dimension symbolic. The rule lives once in `nbxtensor.shape`: `broadcast_strides` refuses a size that does not broadcast, and the new `view_shape(count, shape)` resolves one -1 and refuses a shape of another element count, so `Tensor.expand` and `Tensor.view` no longer stride past or short of their storage.
- `nbxtensor.dtype.set_activations_fp16_safe`, `nbxtensor.dtype.get_activations_fp16_safe` and the field `Compute.activations_fp16_safe` (and their names in `nbxtensor.dtype.policy`) are removed, with no replacement switch: a product's fp16 store is no longer a process-wide setting. The caller's dtype engine decides it per op, where it measured the op's output, and passes it on each call. `set_compute(activations_fp16_safe=...)` is refused like any unknown field.

### Changed
- **Autotune bucket ladders and tile proofs**: batched matrix products, 2-D convolutions, patch embeddings, flash attention lengths, and one-deep fp32 products key on measured per-profile ladders; tile proofs short of GPU memory preserve partial results and never abort model execution, and proof workers leave parent cache memory untouched.
- **Direct strided and broadcast execution**: permuted views, strided convolutions, and smaller element-wise operands are read in place where supported, and single-copy device slices feed host buffers and group normalization statistics.
- Certifying a softmax, a layer, RMS or group norm too large for a whole float64 reference holds one row window's reference at a time, computed again for each candidate, instead of the three together, and every comparison takes its float64 copies a chunk at a time. The same rows are compared and the deviation is the same number. A 16 777 216 x 128 RMS norm (a 4096 x 4096 image decoder) asked 361 MiB more than an 18 GB Mac plans against and could not be certified there.
- `require_causal_mask(attn_mask, rows, where, window=None, spans=(), start=0)` no longer takes a `memo`: the mask is checked on the device at every call. A mask was remembered by its address, and a released buffer serves the next layer's mask, so a layer could be passed on another layer's proof. It now also proves a window and two-way spans.
- A bucket ladder row may say `per_octave: n` instead of a `step` (`autotune_bucket.PerOctave`): from the previous row's bound, each octave is cut in n whole steps, so a class stays a fixed fraction of its size. The open rows of every device profile's ladders (`M`, `default`, `W`) are now quarter-octaves (`per_octave: 4`), as their comments already described them, instead of a fixed step forever: the first octave past the last bounded row keeps its old step, so keys up to 4 194 304 (`M`, `default`) and 1 048 576 (`W`) are unchanged, and larger values form fewer, wider classes (the rows of one MoE combine, 2.6 to 537 million, form 32 classes instead of 1 020). A certificate above those sizes whose size is still a class top stays valid; the others name classes no launch forms any more, and a new class whose top has no certificate is certified. `autotune_bucket.class_tops(dim, largest)` walks every class of a dimension up to a size, for both kinds of row; `launch_keys.elementwise_classes` uses it.
- Every matrix product, convolution and attention takes its store width as an argument, `contract_half: bool = False`: `nbxtensor.mm`, `bmm`, `addmm`, `matmul`, `mv`, `addmv`, `matmul_add`, `matmul_batched`, `mm_epilogue`, `addmm_epilogue`, `bmm_epilogue`, `conv1d`, `conv2d`, `conv3d`, `conv_transpose1d`, `conv_transpose2d`, `nbxtensor.nn.functional.linear`, `scaled_dot_product_attention`, `tiled_conv2d`, `tiled_upsample_conv2d`, `band_streamed_chain`, `conv3d_chunked`, `nbxtensor.memory.paged_kv.chunk_attention`, the op map's entries of the same ops (`nbxtensor.tuning.resolve_op`), the launch keys (`launch_keys.conv2d_launches`, `conv_launches`, `tiled_conv2d_launches`, `causal_conv1d_launches`, with the new `conv_out_dtype` and a `graph` argument for the component's graph dtype) and the costs (`math_attention_cost`, `chunked_math_attention_cost`, `conv3d_cost`). A product called without it stores the conservative width: fp32 for fp16 operands on hardware without native bfloat16 above the decode rows (a call outside an engine included, which stored fp16 there before), fp32 for a convolution under a float16 compute dtype in a graph traced wider. `bmm`'s `contract_half=None`, which read the process flag, is gone: the argument is a bool. An attention's raw scores and an LSTM's recurrence stay conservative whatever the caller passes; a transposed convolution's GEMM columns too. `autotune_harness.synthesize`'s call takes `contract_half` for the certifier to try each store a key names.
- The native op plan cache keys a matmul and an attention call by the store width too: `op_matmul_fast` and `op_sdpa_fast` take `store_half` before `stream`, and `nbxtensor.matmul` and `nn.functional.scaled_dot_product_attention` record and replay a `contract_half=True` call through the cache like a conservative one, each width under its own plan (a half-store plan is never served to a conservative call).
- `cat` of more than four tensors takes one launch per group of up to 16 inputs (it was one per group of four), each in the narrowest of the 4, 8 and 16-input forms that holds the group. Same bytes as before. Measured on an Apple M4 Pro: a 16 to 20-input cat of small tensors (64x128) is 12 to 19 % faster; on larger tensors (256x1024) a 5 to 12-input cat is up to 5 % slower and 16 to 20 inputs unchanged.
- The stream capture and replay is named neutrally in the library's source, logs and documentation (stream capture, captured stream replay, replay graph); the driver binding class is now `_StreamGraphDriverAPI`, and the real driver entry points it loads (`cuGraphLaunch`, `cuStreamBeginCapture`, ...) are unchanged. A card-free test scans `src/nbxtensor/` and `docs/` and refuses a vendor or engine name for the capture and any U+2014 character.
- **Far fewer certified settings: each kernel family classes its rows on its own ladder.** `autotune.buckets` takes `gemm_rows` (`matmul`, `addmm`, the batched product), `softmax_rows`, `layer_norm_rows`, `rms_norm_rows`, `reduce_rows` (sum, mean, amax) and `splits` (a paged decode's splits), each declared by a device profile where its loss was measured. To 65 536 rows a matrix product has 72 classes on a V100 (148 before) and 52 on an M4 Pro (204 before); a norm, a softmax or a reduction 26 to 48. Every class top was one before, so stored proofs stay valid. Without its ladder a family keys on `M`, then `default`, as it did. `autotune_bucket.class_end(length)` is the last length keyed as `length` is on every ladder.
- **A matrix product with nothing to choose asks for no certified setting.** Where the matrix unit takes a `matmul` or an `addmm` and the profile declares one tile for its operands, the launch forms no autotune key (`launch_keys.matrix_unit_rules`, `key_has_a_choice`), as a batched one already did: the key measured a kernel that never runs there.

### Fixed
- **Attention masks, layouts, and fp16 score range**: boolean attention masks convert to `0`/`-inf` additive bias across all SDPA routes, `scaled_dot_product_attention` forwards the caller-specified K layout, fp16 attention scores preserve their dynamic range, and launches and attention biases hold no tensor references past their use.
- **Device movement and multi-card synchronization**: `Tensor.to` moves tensors to the requested device or refuses invalid device names explicitly; copies between two cards wait on the source before reading and complete before returning; fills, host reads, `clone`, `copy_`, and indexed writes queue on the owning card, and dropped batches synchronize every card owning their tensors.
- **Public door parity on edge cases**: host tensors, 0-d tensors, mixed-device operands, empty dimensions, boolean tensors, ellipsis/`None` indexing, and integer scatter/index_put reductions match PyTorch semantics or raise explicit named errors.
- **Kernel correctness and launch limits**: `topk` uses hierarchical iterative selection in stage 2, non-power-of-two DFT uses an exact basis, unsupported layouts in `rope_fused_wrapper` and mismatched matrix shapes are refused upfront, and launch grids exceeding 65535 on `y` or `z` are split automatically with failing launches naming their kernel.
- **`cat`, `concat` and `stack` refuse tensors whose shapes do not fit**, on every maker's device, by the two shapes: `[1, 3, 8]` joined with `[2, 1, 8]` along dimension 1 took the first one's sizes for both and gave back memory no tensor had written. An empty list, a dimension no tensor has and a tensor of no dimension are refused too, as PyTorch does. A join of tensors that hold no element has the shape of the join, and tensors of different kinds (bool, whole, floating, complex) meet in the higher one instead of the first's.
- `le` between two tensors of whole numbers compares them as they are, like the five other comparisons: both went through float32, where 2 ** 24 + 1 is 2 ** 24.
- **An operation on whole numbers computes on whole numbers, exact past 2 ** 24, as torch's.** `sum`, `prod`, `cumsum` and `index_add` carry them in int64; `add`, `sub`, `mul`, `remainder`, the comparisons, `clamp`, `masked_fill`, `pad` and `addcmul` take the number beside them whole; `pow`, `trace`, `tril`, `triu` and the values of `topk` no longer pass through float32; `floor`, `ceil`, `round`, `trunc` and `nan_to_num` give them back unchanged; a maximum or a minimum starts from the dtype's own bound. `cumsum` of small whole numbers or booleans gives int64. The key of a `sum` over whole numbers says int64 where it said fp32: it is certified again. `any` and `all` over uint8 answer uint8; `masked_scatter` counts its places in int64, a mask of more than 2 ** 24 included. Nothing changes over floats: the generated instructions are the same.
- `argmax` along an axis other than the last gave the places of the last one, whatever the dtype.
- **A tuning sweep times the kernel, not the host that submits it.** The time between two events held the host's submission: 48 us read for a 7.7 us kernel on a V100, 0.13 ms for a 5 us one on an M4 Pro, and the setting kept for a short kernel was drawn by lot among candidates up to twice as slow. The stream is now held until everything is submitted (`DeviceAllocator.hold_stream`, on CUDA, HIP, Metal and Level Zero) and one interval holds as many launches as fill the time the device file states (`autotune.timed_interval`: 1 ms on a V100, 10 ms on Apple GPUs, whose clock takes that long to settle). Certification ranks by the median of its intervals, as a first run does. A candidate that waits for the device while it is submitted is refused by its name. `ops.autotune_harness.timer()` names the method. A setting kept from an earlier release stays valid: its results are right, it may not be the fastest.
- On Metal, `reset_runtime_for_tests` drops the random state with the runtime that allocated it: the next unseeded draw starts from a new one, where it was refused as an address of no live allocation.
- **What the library remembers of an autotuned kernel goes with it.** The stored settings already offered, the measured times, the keys served without a measurement or already screened, a GEMM's route, the matrix unit read last and the sweep under way were kept by memory address: a kernel built where a freed one stood could be refused its stored settings, or be answered with the other's. They are now kept on the kernel's own tuner, or under its name.
- **A mixture-of-experts layer computed in shares gives the bytes of the layer computed whole.** On a card with a matrix unit, float16 experts served by a store with fewer slots than the call routes to, and experts split over several devices, ran the FMA kernel where the same layer held whole on one device ran the unit: the weights were right, the last bits of the result were not. Every share now launches through one function, `moe_wrappers.launch_fused_moe`, which asks the one rule. `moe_multi_device.fused_moe_across_devices` no longer takes `block_m`: each kernel has its own.
- **Every operation of the table is held to its ATen argument list, every overload of it.** Values that were read under another meaning or lost are computed: `bincount` weights, `nll_loss` and `cross_entropy` at their own positions with class weights, `ignore_index` and `label_smoothing`, `rms_norm` in ATen's order, `norm` / `prod` / `log_softmax` with a `dtype`, `std` / `var` with `unbiased` or `correction`, `min` / `max` of two tensors, `where` with a number, the upsamplings by scale factors, the four fused attentions each with its mask, causality and scale, the normalization, length and every axis of the Fourier transforms, a sampling without replacement. `repeat_interleave` with a tensor of repeats returned its input unrepeated, and the inverse complex transform lost its imaginary part. `.to(device, dtype)` reads a dtype given by its name, a numpy dtype or a tensor, and raises `TypeError` on anything else. A value no kernel computes is refused by its name (a `generator`, a packed sequence, a rounding to decimals, an exact upsampling by no whole factor).
- **An operation asked in float64 is computed in float64.** On a card that holds it, the element-wise operations, ranges, fills, sums, means, standard deviations and running sums over float64 elements computed in fp32, or took the number beside them (`x * 0.1`) in fp32, and stored the result as float64. They now compute at the width asked, `complex128` included. A kernel whose arithmetic is fp32 refuses float64 elements by its name (`Fp64Refused`). Nothing changes in float32, float16 or bfloat16.
- `round` of an odd whole number past 2 ** 23 (float32) returns it; it returned the next even one.
- `cumsum` of int64 values keeps its partial sums in int64; they passed through fp32 and lost units past 2 ** 24.
- `glu`'s exact GELU gate and `remainder` over float64 use the full-width constant and an exact remainder.
- **A filled tensor is what the graph says.** `full` without a dtype takes its value's (bool, int64 or float32), `full` and `full_like` keep a whole number past 2 ** 24 to its last unit, `scalar_tensor` has no axis, a fill whose value is missing is refused, and `to(copy=True)` always copies.
- An upsampling keeps the `output_size` it is given: a scale beside it sets the sampling step alone, and a size left to the scale is rounded down on every axis.
- `stft` and `istft` take a window shorter than the frame, centred in it; before, they stopped on a missing name. One unnamed value after `stft`'s window is refused, since it is `normalized` in one argument list and `center` in the other.
- A tensor that outlives its device's context (`release_device_context`) or its runtime gives nothing back when it dies, whichever path made it. A tensor made by the native path returned its block to the device's one free list: when the new context had handed the same address to a live tensor, that tensor's block was freed under it and served again. The native pool now ends with the context that issued its addresses, and the late free is the allocator's named no-op, as on the Python path. **The native module changes: recompile it** (`pip install -e .`); an older one is refused at load.
- A tensor freed while another one's free is running (the garbage collector may do it at any time) no longer blocks the process for ever: the native module held its callback's lock during the call.
- **An operation called with its whole argument list computes what it computes with the short one.** Several handlers read a graph's full ATen list wrongly or refused it. `conv2d` read its seventh argument, `groups`, as another flag; `stft` read its ninth, `align_to_window`, as `center`; `softmax` read `dtype` as `half_to_float`; `.to(device, dtype)` dropped the dtype; `pad` refused a null value; `expand`, `linalg_vector_norm`, `elu`, `rsub`, `embedding` and `gather` refused arguments aten defines. Each handler now takes the operation's own list, position by position: an argument that changes the values is computed (`dtype`, `alpha`, `normalized`, `groups`), one that only shapes a gradient is accepted, and one the kernel does not compute is refused by name when it asks something (`elu`'s `scale`, `stft`'s `align_to_window`, `istft`'s `return_complex`, attention's `enable_gqa`).
- A tuned setting kept from before and refused at launch for its width (`LaunchTooWide`) is thrown away, said in the log, and its key is swept again on that very launch. A replay cache written before the refusal existed could hold the wrapped setting as the fastest: that user was refused at every launch, in every process. The entry leaves the replay file too (`autotune_cache.forget`). A certified setting is never thrown away: its refusal names the certificate.
- A recorded launch replayed through a driver asks the same width rule as a live one, whether it is bound once for the replay or launched on a capture's stream.
- The memory the pool keeps parked is told as parked. Its free blocks live in the native pool, and three readers still looked at the older Python index, which stays empty: `memory.blocks_in_use` listed blocks already given back, a refused allocation reported its cached memory as "(0 blocks)", and a replay was measured and captured without the parked memory being returned to the device first. `SegmentPool.parks(dev)` and `free_block_count(dev)` answer for both indexes, and a freed block leaves the per-pointer tables.
- A kernel written beside the caller's own script compiles in the bounded compile worker: the worker is handed the caller's import path, where before it died on `ModuleNotFoundError`. A kernel defined in the script itself (`__main__`) is compiled in-process and said so. A worker that dies of an error now reports its own exit code and text, no longer "killed by signal 9".
- On Metal, a tensor prints the device it is on (`device=metal:0`, it said `cuda`), and the census of device namings counts every backend's names, not only `cuda`.
- **A strided matrix-vector product on a kernel with one candidate no longer refuses.** Where the tuner has a single configuration, Triton launches it without filing it, and the rows product that takes its tile raised a missing-configuration error; `certified_config` now returns that only candidate.
- **A native module compiled from an older source is refused by name.** The compiled module carries the fingerprint of the native source it is built from; at load the library computes the same one over the source tree it is imported from and refuses a module that differs, with the command that recompiles it. Before, a checkout moved forward ran the binary of the day it was last built, its newer native checks absent, without a word. An installed wheel, which holds no native source, holds its module to a fingerprint and to the package's version, and the wheel build compares the two.
- A launch whose grid does not fit the counters its backend's dispatch carries is refused by name (`nbxtensor.errors.LaunchTooWide`) instead of running wrapped. On Metal a kernel indexes the threads of a grid axis in 32 bits: a row sum over 16 777 216 rows of 8 in float16 launched 2**24 threadgroups of 256 threads, ran no work-item, was timed fastest by the autotuner and returned 16.3 million wrong rows. Each driver declares the widths of its dispatch (`grid_count_bits`, `grid_item_bits`: group counts in 32 bits on CUDA, ROCm and Level Zero, work-items per axis in 32 bits on ROCm and Metal); the launch seam, Metal's own launch checks and the native Metal dispatch refuse past them, and the autotuner scores such a candidate out on every backend.
- Flash attention reads a row whose first tile of keys is wholly masked: the running maximum started at minus infinity, and the first rescale of a tile with nothing to read gave NaN, which was then stored as zero. The maximum now starts at the lowest finite fp32, in both flash kernels, so the row attends to the keys it can read. A sliding window past one tile, or a left-padded prompt, meets this case; every other output keeps its bytes.
- Certifying a row reduction (`sum`, `mean`, `amax`) above the oracle's cap no longer copies its whole output to the host for each candidate: `row_reduce_oracle` computes its float64 reference on three row windows (the first, middle and last rows, as every other row-wise reference does) and the output is read on those rows only, cut where it lives (`RowWindowedOracle(..., row_axis=-1)` for an output that keeps one value a row). Under the cap the reference is every row, as before. Measured on the V100 certification of 2026-12-21: such keys spent 230 s of 243 s comparing outputs whose kernel runs in 21 ms.
- Scaled-dot-product attention on its math route (hardware without native bf16) stores the raw `q.k^T` scores at the conservative width again under the fp16 precision contract. The contract speaks for the op outputs a calibration measured, and those scores are an intermediate no graph op names: stored fp16 before the scale, a model with a small attention scale lost its prompt and answered end-of-text. `bmm` takes `contract_half` (None reads the bound policy); the route passes False for the scores only, the attention's output stays under the contract, and the launch keys and the cost model price the scores the same way. `bmm_cost` now decides its store from the caller's dtypes (`bmm_out`), as the wrapper does, never from the copies it widens for the launch.
- Windowed conv2d/depthwise fp64 screen oracle: refuse non-contiguous strided views (such as in-place permuted `_conv3d_via_conv2d` temporal taps) instead of comparing contiguous logical rows against strided physical snapshots.
- Fix `depthwise_conv2d_kernel` to store `accum.to(out_ptr.dtype.element_ty)` instead of truncating to `tl.float16` when `fp16=True` and the output buffer is `float32` (conservative wider-graph conv store).
- Fix `transpose_2d_kernel` Triton compilation failure (`AttributeError: 'int' object has no attribute 'to'`) when `M == 1` or `N == 1` (specialized as Python `int` constexpr) by widening via already-`int64` `pid_z` and `offs_m` (`(z64 * M) * N` and `offs_m[:, None].to(tl.int64) * N`).
- `PagedKVCache.decode_rows` refuses a cache that spills to the host before reserving anything: a multi-row step that crossed the card's last page used to spill the oldest positions first, and the rows kernel then attended without them. One row at a time (`decode`) still serves such a cache.
- A Metal runtime reset drops the attention bias caches with the rest of the runtime's state: a zero or causal bias cached before the reset was bound by the next attention at the same shape, an address the new runtime never issued (refused by name).
- After a Metal runtime reset, the native fast paths (matmul, attention, element-wise ops, a cat along the first dimension) encode on the new runtime: they kept the dropped runtime, whose encoder never runs, and returned zeros or stale values.
- Converting bfloat16 to float16 or float32 on the host holds one float32-sized temporary on every Python: on 3.14 and later it held two, so a weight load priced for one ran over its budget on unified-memory devices.
- The autotune memory gates (`bench_flush_to_allocate`, `config_footprint_fits`, `bench_would_swap`) decide on a host without a device again: before any device holds its bench flush scratch, what the next bench allocates is the device file's size whichever device runs it, so the device is asked only once a scratch is held.
- A replaced device runtime leaves no free block behind in the native pool: the native free lists are one per device for the whole process and outlived the pool object a new allocation epoch replaces, so the first allocation after a Metal runtime reset was served an address of the dropped runtime, and every launch touching it was refused ("pointer lies in no allocation of this Metal runtime"). The new epoch empties them.
- **A scalar written first keeps its side**: `sub`, `remainder` and the ordered comparisons (`lt`, `le`, `gt`, `ge`) given a Python number or a 0-d tensor as their FIRST operand computed it as the second one, silently: `2.5 - t` came back as `t - 2.5`, `2.5 % t` as `t % 2.5`, `2.5 < t` as `t < 2.5` (a 0-d tensor minus a tensor through the `-` operator included). A non-commutative op now spreads such an operand to the other's shape at the result dtype, and an ordered comparison with a Python number first is answered by its mirror (`t > 2.5`); `div` uses the same one rule instead of its own copy.
- On Apple GPUs, a concatenation along the first dimension of a view that starts inside its storage (a narrowed or selected slice) copies that view, not the start of its storage; `roll` with no dimension (over the flattened tensor) now matches NumPy there.
- **A runtime autotune sweep no longer spends its time clearing memory**: `do_bench` allocated a fresh 256 MiB scratch on every call and zero-filled it before every timed repetition, whatever the card's cache (one sweep of 4 keys on a card with a 6 MB L2: 26 927 fills, 24.7 s). The flush is now sized from the device file's new `memory.last_level_cache_bytes` (the L2, the AMD Infinity Cache or the Apple SLC, each with its source; every device file states it) times `launcher.BENCH_FLUSH_CACHE_MULTIPLE` (2), allocated once per device and reused by every sweep. `bench_would_swap` and the per-config footprint door count the same allocation from the same function. A device file without the key is refused by name (`launcher.BenchFlushUndeclared`), and so is one whose driver (CUDA and HIP L2 attribute, Level Zero cache properties, `device_facts.driver_cache_bytes`) reports a larger cache than the file states. The configuration a sweep keeps is unchanged.
- Element-wise ops of mixed dtypes answer in the dtype the type-promotion rule (`nbxtensor.dtype.promotion`) gives, with their operands already at it: two integer tensors of different widths divide (`floor_divide`, `div` with `rounding_mode` "floor" or "trunc") instead of refusing the dtype the tensors themselves report, `dtype.canonical_name` reading a Triton dtype; `bitwise_left_shift` and `bitwise_right_shift` broadcast a 0-d or smaller amount and promote as the other ops do (a 0-d amount was read past its one element); an integer tensor with a Python float (`arange(5) * 0.5`, `+`, `-`, `pow`, `functional.floor_divide`) or a 0-d float tensor answers in a float instead of the integer dtype; a true division of integer tensors, and `exp`, `sin`, `cos`, `sigmoid` and `tanh` of one, answer in float32 instead of the integers. A division with a Python scalar or a 0-d tensor as its dividend (`div(2.5, t)`, `floor_divide(2.5, t)`) divides that dividend by the tensor; it used to compute `t / 2.5`.
- **`bucketize` puts NaN after every boundary and refuses a boundary tensor that is not one vector**: a NaN entry now gets the count of boundaries, as ATen's `bucketize` and NumPy's `searchsorted` give it (it got 0), and boundaries that are not 1-D are refused by name instead of read along their first axis; the public `nbxtensor.functional.bucketize` documents its inputs, dtypes, output and errors.
- A bfloat16 weight held as float16 by the library's loaders saturates: a value past float16's range, an infinity included, is held at +-65504, clamped once converted, in float16, where 65504 is exact; a NaN stays a NaN. `dtype.convert.bf16_bits_to_f16(saturate=True)` on the host and `bf16_to_fp16_gpu(saturate=True)` on the card make it, and every loader path uses it (`load_to_pinned_host`, `place_in_arena`, `load_into_arenas`, `read_safetensors`). Without `saturate` the narrowing is unchanged.
- `load_into_arenas` reads through the direct reader (runs, the staging ring, no mapping) and takes `chunk_bytes` and `slots`; its refusals are `errors.ReadRefused`. `load_to_pinned_host`, `place_in_arena` and `held_form` convert through `convert_into`: bfloat16 held as float32 is widened exactly (its bit patterns were cast as integers before). `fp16_range_scan`, `bf16_abs_maxima`, `stack_shards` and `concat_shards` read their files by positioned reads, a fixed step or one source at a time, instead of through a mapping; a source whose byte range is not its shape's size is refused by name (`ShardsRefused`) before any byte is read. `safetensors.cast` and `safetensors.to_bf16_bits` are removed: `convert_into` replaces them.
- `fused_adaln_modulate` takes `x_normed`, `scale` and `shift` of different float dtypes (an fp32 layer norm beside an fp16 modulation, as in Kokoro-82M on a V100) instead of refusing them: each step is rounded to the dtype its op promotes to (`scale + 1` in scale's, the product and the sum as `mul` and `add` promote), so the result and its dtype are bit for bit those of the unfused chain. A float64 mixed with another dtype, or a non-float input, is refused by name.
- Windows: the CUDA runtime wheel is installed on 64-bit Windows, and the compile child reads its peak memory without the Unix-only `resource` module, so `--triton` runs there.
- An fp32 matrix product (`mm`, `bmm`, `addmm`) runs in strict fp32 on Ampere and newer cards and on AMD CDNA3, instead of the reduced-precision TF32 or xf32 the default dot takes there; fp16 and bf16 keep the Tensor Core path.
- The autotune certifier judges a normalised row that a kernel rounds to half precision before the weight multiplies it against a band, not a point: a float32 value within a few ulps of a rounding midpoint can round either way, and the two answers are a whole half-precision step apart, so a valid configuration was refused at about 2e-4 on 80 to 128 rows of 2048 with an fp16 weight. The tolerance is unchanged; an output outside the band, or any error away from a midpoint, still fails. The fused residual RMS norm's reference also adds its operands in float32, as the kernel does.
- The float64 reference of an RMS norm (`rownorm_oracle`, used by the autotune certifier) takes `round_to`: the normalised row is rounded to a half weight's dtype before the weight multiplies it, as the kernels do. The certifier's residual RMS norm family passes it for an fp16 or bf16 weight; a pure fp32 key and its tolerance are unchanged.
- A compile worker that dies on an autotune candidate is logged and the candidate is asked once more on a fresh worker; a second death still raises, never an exclusion.
- `cat` copies each input with one 64-bit division per element instead of one division and two moduli: along a middle dimension of a large tensor it is about twice as fast on a V100 (fp16 `(8, 32, 1024, 128)` along dim 2: 1.05 ms to 0.50 ms), and the output is byte-identical.
- The element-wise proof worker no longer fails on Windows with `WinError 10038`: the wait for a worker's reply (and the worker's wait for its next job) reads the pipe on a reader thread instead of calling `select` on it, which Windows allows on sockets only.
- Runtime messages, logs and error texts print ASCII punctuation: the 184 remaining U+2014 characters in message strings (autotune and oracle logs, launcher and allocator refusals, the install-metal notice) are now a hyphen, and the tests that read those messages follow.
- `DeviceAllocator.release_cached()` with no device named gives back the wholly free segments of every device the pool holds. With the native segment pool it walked the Python free index, which that pool leaves empty, so it returned 0 and every parked segment stayed parked; `release_cached(dev)` was right.
- A float64 0-d device tensor passed as the scalar of a binary op (`add`, `mul`, `sub`, `div`, ...) on a backend whose kernels have no float64 (Metal) is refused by name, as the dtype cast already refuses float64 there. Before, the device-scalar kernels read it as garbage and left the output unwritten; a host scalar, or a scalar at a dtype the backend has, runs as before.
- A stream or event call that fails now raises instead of letting the host read bytes the device has not written yet: `DeviceAllocator.record_event`, `stream_wait_event`, `memcpy_async`, `event_synchronize`, `stream_synchronize`, `destroy_event` and `destroy_stream` raise `faults.DeviceStatusError` (carrying the primitive, the driver entry, the status and the backend) on a driver status other than 0, where they dropped it; a backend table with no entry for the primitive is refused by name (`errors.NotOnThisBackend`) instead of a silent no-op, a silent synchronous copy or a whole-device sync; an event handle 0 (closed or never created) handed to record, wait or synchronize is refused by name (`errors.ClosedEventRefused`) instead of waiting on nothing. Metal declares in its table that its asynchronous copy is its synchronous one (`memcpy_async_by`), so it copies as before.
- **`arange` of whole numbers is exact at any size.** Its int32 and int64 values were computed in float32, wrong past 2 ** 24.

## [0.2.0] - 2026-12-11
### Added
- `conv_transpose2d` (`nbxtensor.conv_transpose2d`, `nbxtensor.functional.conv_transpose2d`, `nbxtensor.nn.functional.conv_transpose2d`) and `fold` (`nbxtensor.nn.functional.fold`, backed by output-stationary `col2im_kernel` / `col2im_wrapper` without atomics).
- `nbxtensor.tuning.export_ew_proofs(kept_path, shipped_path)` and CLI `python -m nbxtensor.tuning export-ew-proofs <kept> <shipped>` to merge element-wise tile proofs (raising `TileUnproven` on conflicting variants) and return a one-line summary.
- **Native PyO3 `abi3-py310` micro-core (`_nbxtensor_native`)**:
  - `NativeTensorBase` with Rust-side `Drop` directly into the shared per-device `NativeSegmentPool` (no Python `__del__` overhead).
  - `OpFastPathCache` (`op_softmax_fast`, `op_cat_fast`, `op_matmul_fast`, `op_sdpa_fast`, `op_contig_strided_fast`, `op_rms_norm_fast`) across CUDA, HIP, Level Zero, and Metal, keyed on dtype, shape, and input alignment, with view-of-owned and aliased-input support.
  - Native kernel launchers (`cuda_launch`, `hip_launch`, `ze_launch`, `metal_dispatch_fast`) and fast `cat(dim=0)` memcpy/blit paths (`op_cat_dim0_memcpy_fast`, `metal_op_cat_dim0_fast`).
  - Prebuilt `abi3-py310` wheels across Linux (`x86_64`, `aarch64`), macOS (`arm64`, `x86_64`), and Windows (`AMD64`); source/editable builds use `maturin` and a Rust toolchain.

### Changed
- `nbxtensor.random`: moved `MT19937` and `mt_randn` from `nbxtensor.random.mt_randn` to `nbxtensor.random.mt19937` (so importing the submodule cannot shadow the `nbxtensor.random.mt_randn` function; direct `MT19937` imports should use `nbxtensor.random.mt19937`).

### Fixed
- `nbxtensor.device`: `Device.parse` normalizes `"mps"` (`"metal"`) and `"rocm"` (`"hip"`), and `select`, `select_for_launch`, and `DeviceAllocator.set_device` accept `int`, `Device`, or `"kind[:index]"` strings while validating the kind against the active backend with `DeviceNotNamed`.
- `transpose_2d_kernel`: use 64-bit `program_id` arithmetic to prevent overflow on large tensors, and honour `other._device_idx` in `empty_like`.
- `backend.device_facts.kernels_carry_fp64(profile=None)`: resolve Intel `xpu` float64 capability dynamically from the active profile or Level Zero `cl_khr_fp64` extension without hardcoding.
- Preserve explicit `dtype=None` and `device=None` arguments across tensor constructors and sampling doors so half-precision (`float16`) and device ordinal `0` are never shadowed.
- Defer replay graph capture until after the verification pass and isolate unmeasured slab allocations from driver high-water accounting so large video models no longer OOM during replay verification.
- Exclude unmapped virtual-memory range chunks from cached and free device memory accounting and include pre-existing mapped cache and VMM chunk rounding in frozen-plan sizing.

## [0.1.17] - 2026-12-06
### Renamed
- **Public API nomenclature & internal separation**:
  - Consolidated public exceptions in `nbxtensor.errors` without the `Error` suffix (`OutOfDeviceMemory`, `DeviceQueryFailed`, `DeviceUnreadable`, `BackendUnavailable`, `TiedWeightsRefused`, `ExtentImpossible`, `DeviceNotNamed`, `TargetNotDeclarable`, `NoGpuRuntime`, `ShardsRefused`, `UnusableDistribution`).
  - Renamed device/memory/allocator contracts to device-neutral names: `DeviceAllocator.alloc_device` (was `malloc_cuda`), `free_device` (`free_cuda`), `fill_device_bytes` (`memset_cuda`), `ensure_launch_device` (`ensure_triton_device`), `release_cached` (`empty_cache_pool`), `return_to_driver` (`give_back_cached`), `bytes_in_use` (`memory_allocated`), `bytes_peak` (`peak_memory_allocated`), `driver_bytes_peak` (`peak_device_bytes`), `reset_bytes_peak` (`reset_peak_memory`), `_mem_get_info` (`mem_get_info`); `nbxtensor.memory.bytes_in_use`, `bytes_peak`, `driver_bytes_peak`, `reset_bytes_peak`, `release_cached`, `return_to_driver`; `PagedKVCache` (`PagedTritonKVCache`); `Stream` (`NBXStream`); `Event` (`NBXEvent`); `HostPinnedPool`, `host_pinned_pool`, `set_host_pinned_pool`, `release_host_pinned` (`CachingHostAllocator`, `get_pinned_host_allocator`, `set_pinned_host_allocator`, `empty_host_pinned_cache`); `unified_memory_limit` and `DeviceProperties.unified_memory_limit` (`apple_gpu_limit`).
  - Moved internal shadow, census, and trace-replay modules (`shadow`, `to_device_census`, `trace_replay`) to `nbxtensor._impl`, moved `device.install_shadow` and `device.DevicesVisible` to `nbxtensor.inspect.enable_shadow_devices` and `nbxtensor.inspect.DevicesVisible`, made `SAY_AT_RUN`, `RULE_FILE`, and `MiB` internal, and removed `nbxtensor.host` `vendors_dir`.

### Added
- **The common tensor functions by name, as in PyTorch**: `nbxtensor.tensor`, `zeros`, `ones`, `empty`, `full`,
  `arange`, `cat`, `stack`, `where`, `topk`, `pad`, `frombuffer`, `quantile`, `conv3d`, `finfo` and
  `nbxtensor.linalg.vector_norm`, with PyTorch's arguments and results: `finfo` gives PyTorch's values exactly and
  `quantile` computes as PyTorch does, and a `device` is a `nbxtensor.Device`, its text (`"metal:0"`) or an index. `nbxtensor.random.Generator(seed)`
  draws the same normals, uniforms and integers as PyTorch's CPU generator with the same seed, on every machine.
  Importing the package still opens no GPU runtime.
- **Streaming a model through a device smaller than it, piece by piece, is the library's**: a
  `memory.prefetch.LayerPrefetcher` copies the next layers' weights to the device while the current one computes, a
  `memory.block_ratchet.BlockRatchet` keeps a window of blocks on the device and gives the rest back, and
  `io.safetensors.load_into_arenas` reads a weight file straight into a model's device and host memory at the
  precision the caller asks. A `memory.parked.ParkedTensor` waits in host memory between two runs and comes back to its
  device once; `ops.inplace.unary_` writes an activation into the memory it reads, so a large activation needs no second
  buffer; `ops.tiles.tile_starts` places the tiles of a tiled computation. `memory.host.set_mmap_threshold` and
  `set_huge_pages` set, once per process, how large host arrays are allocated, so a model load gives its temporary
  memory back. Each gives the answers the engine computed before, bit for bit.
- **The compute precision settings are one record**: `nbxtensor.dtype.policy.compute()` gives the compute dtype, the
  calibrated half-precision verdict, the device's native bfloat16 and the hardware profile in one read-only record,
  and `set_compute(...)` replaces it whole, returning the one it replaced so a caller can restore it.
- **A device has a name, and the common device and memory questions have one door each**: `nbxtensor.Device(kind,
  index)` names a device as plain data (printed and parsed as `"metal:0"`, `"cuda:1"`; a kind the library has no backend
  for is refused by name). `nbxtensor.device.available(kind)` says whether this process can run on such a device now,
  `nbxtensor.device.properties(index)` gives what the device states about itself in one record,
  `nbxtensor.memory.empty_cache(device)` gives one device's cached blocks back to the driver, and
  `nbxtensor.memory.stats(device)` gives the allocator's figures for a device in one record. The answers are the same
  numbers the existing readers give. `ops.autotune_cache.arch_fingerprint()` names the key measured settings are filed
  under, and the reader, streams, events, asynchronous copies, host pinning and the run's random stream are documented
  in `docs/API.md`.
- **A process can give a device back whole before it exits**: `nbxtensor.device.release_device_context(index)` gives the
  library's cached blocks, expandable-range chunks, cached page-locked buffers and loaded kernel modules on that device
  back first, then resets the device's context, so the driver frees everything the process held there (the context
  itself included) for another process to use at once. The device may be used again afterwards: tensors still alive at
  the release are not refused, and dropping them later frees nothing, even when the new context has handed their
  addresses to new tensors, which they never touch; the memory the library reports for the device counts exactly the new
  tensors. The answer is named (`released`, `nothing_held`, `refused` with its reason), never an exception: on Apple
  GPUs and on a host without a GPU it is `nothing_held`. When the driver refuses the reset, the device stays usable as
  it was: the library forgets nothing that names it.
- **The Apple GPU on Python 3.14 and 3.15**: `python -m nbxtensor install-metal` (and `neurobrix setup` through it)
  installs Triton for Metal under CPython 3.14 and 3.15 on Apple-silicon Macs with macOS 14 or later, from the
  same release of the project's fork as 3.10-3.13, each wheel checked against the sha256 written beside it. On 3.15
  the Metal runtime is the native one.
- **Weights kept in host memory between runs are placed from there, with the bytes a read from the file gives**: `io.safetensors.held_form` keeps a weight once in the form its placement reads and `io.safetensors.place_held` places a set of kept weights on a device at each weight's named dtype, with no file read.
- **Weights already in host memory can be page-locked for faster uploads, and a refusal is never a crash**:
  `nbxtensor.memory.pin_host_buffer(buffer)` page-locks a host buffer the application already holds (a numpy array,
  bytes, or an address and a size) so the card reads it at full transfer speed, and `unpin_host_buffer(pin)` gives it
  back (dropping the pin does too). Every answer is a named result (`pinned`, `unified_memory`, `refused`,
  `unsupported`, ...) with its reason, never an exception: when page-locking is not available, the bytes stay in
  ordinary memory and the run goes on. Where the GPU already reads host memory in place, as on Apple silicon, the
  answer says so.
- **The library reads the card's own facts from its driver, and a card no description file covers runs on them**:
  `backend.device_facts.read(device)` answers, for the card in the machine, its memory page granule, whether it
  shares the host's memory, its shared memory per block, its compute units, its virtual-memory granularity, its
  memory budget and the largest single buffer it grants, each with the driver call it came from. A value the driver
  has no call for comes back apart, with the vendor page it is taken from; a fact the driver cannot answer is refused
  by name on its own, and the others are still read. `backend.device_files.merged` resolves every key of a device in
  one order: what its description file states (measured on a real card), then what its driver answers, then what an
  application measured once, then how the library launches, then the vendor's documented value, then the
  application's policy; a key nothing answers is refused by name. The kernel tile filter goes through it: a card
  with no description file of its own, or a version of a chip no file documents, now takes its shared memory per
  block from its own driver instead of being refused. Cards whose description files state the value read them
  exactly as before.
- `nbxtensor.memory.gather_and_pin(held)` page-locks a set of host weights held as bytes with one call: they are
  gathered into one page-aligned block laid out as an arena, each entry pointing at its slice, and the host holds the
  set once plus one weight while it is gathered. `nbxtensor.memory.host_tensor_bytes(table)` and
  `pin_host_tensors(table)` count and page-lock a weight table's host tensors in place; when to pin stays the
  application's decision.
- `nbxtensor.memory.paged_kv.device_length(cache)` and `device_positions(cache, start, end)` give a paged cache's
  length on the device and the positions of the next tokens read from it, so a replayed decode step reads its
  position at launch instead of a value fixed when it was recorded.
- `nbxtensor.memory.PeakSampler(read, period_s)` measures the most a device's driver held over a run on a runtime
  that keeps no peak counter of its own: it samples the reading you give it at the period you give it and returns the
  largest value when stopped.
- **The whole library speaks torch's names.** 134 more functions sit at the top level with torch's arguments:
  `nbxtensor.add`, `exp`, `matmul`, `sum`, `max`, `softmax`, `reshape`, `gather`, `scatter_add`, `zeros_like`, `stft`
  and the rest of the operations the library runs. The new `nbxtensor.nn.functional` holds torch.nn.functional's
  names: `gelu`, `silu`, `layer_norm`, `rms_norm`, `group_norm`, `embedding`, `linear`, `interpolate`,
  `scaled_dot_product_attention`, the pooling functions and the losses. Each gives torch's answer on the same input,
  and an argument torch has that the library does not take (`out=`, `inplace=True`, `generator=`) is refused by
  name, never ignored.
- **Each part of the library lists what it offers.** `nbxtensor.memory`, `nbxtensor.dtype`, `nbxtensor.random`,
  `nbxtensor.io` and `nbxtensor.quant` each state their public names, which `dir()` and editors show, and each is
  read the first time it is used, so `import nbxtensor` stays as light as before.
- **The API reference opens with the public face.** `docs/API.md` now starts with every top-level function,
  every `nbxtensor.nn.functional` function and every name of each part of the library, each with its signature, the
  first sentence of its documentation and an example. Every example of a torch-named function is checked against
  torch's answer by the library's tests.
### Changed
- **An idle synchronize on Apple Silicon answers at once**: `nbxtensor.device.synchronize()` no longer makes a GPU round trip when nothing is pending (about 19 us per call on an M4 Pro before); after an event signal or wait it still returns only once that work has retired. Every per-step synchronisation gets cheaper; small allocations, copies and short kernels timed with a synchronize read their own cost.
- **Long prompts to mixture-of-experts models no longer pay a routing cost that grew with the square of the
  prompt**: sorting the prompt's tokens by expert now costs time in proportion to the prompt (per layer, 2.5 ms instead of
  407 ms for a 32 768-token prompt at 8 experts per token on an Apple M4 Pro, 17 ms instead of 25 s at 262 144
  tokens), with the same order of tokens and the same results. A layer spread over several cards no longer sorts
  the whole prompt once before each card sorts its own share.
- **On V100 cards, a tuning proven on one memory size now serves the other**: a 16 GB or 32 GB card no longer
  misses tunings the other size holds. A card's own tuning still comes first, a tuning is still served only under
  the compiler it was proven with, and a shape too large for the card's size is still not served.
- **Models using the gated delta rule are served a certified setting instead of tuning at first run**: the
  certification harness now draws the rule's serial scan at the heads of its census cell and proves every candidate
  against the recurrence in float64, so its settings can be certified per card like the other kernels. Its
  certificates are filed and judged under the scan's output precision (its bf16 or fp16 output), not its float32
  state. The final state the scan hands to the next call is proven too, at the float32 tolerance of the card's
  description: a setting whose output is right but whose state is wrong is refused, naming the state. Every setting
  is also proven on the call without a state, a prompt's first: a setting wrong on either call is refused, naming it.

### Fixed
- **Long-sequence linear attention in float32 is now faster than the serial scan** on a card without a float32
  matrix unit, where it was about five times slower. The step that carries the state from chunk to chunk now sums its
  two products in slices, so no thread holds a whole axis of their operands; summed whole, every setting of that step
  spilled its registers to memory. On a V100 that step takes 2.1 ms at 4 096 tokens and 8.3 ms at 16 384 (it took
  29.3 and 119.4) and spills nothing; the whole operation takes 6.5 and 24.9 ms against the serial scan's 7.2 and
  28.4 (it took 34.6 and 139.4). The slice width is a setting the tuner chooses; the result stays within the same
  exact-reference bound.
- **The three kernels of the long-sequence linear-attention path can now be certified on a card**, as the serial
  scan can: each is drawn at the calls the op is known to take and every candidate is judged against its own exact
  stage, read from the very buffers the kernels before it wrote, on every buffer it writes and on the call without a
  state too. Before, certification stopped on these three kernels with no way to draw them. A long call of these
  kernels is now checked against the same exact stages on a few row windows when it is too large to check whole;
  before, it was decided by agreement between candidates, and the step that writes over its own input gave each
  candidate the previous one's result as input. The measurement that chooses between the chunked form and the serial
  scan can now run its outside reference under its own Python, gives the card back to it first, and its result names
  both interpreters and the memory the reference found free.
- **`repeat_interleave` with no repeats returns an empty tensor**, as torch does, and so does the running sum
  (`cumsum`) of an empty tensor. Before, the running sum divided by the empty axis's length, and `repeat_interleave`
  read its output length past the end of an empty buffer.
- **Indexing a tensor past either end of an axis now raises `IndexError`**, as torch does. Before, `t[i]` and
  `select` returned a view that pointed outside the tensor's memory, and iterating a tensor (`tuple(t)`, a `for`
  loop) never ended: passing a tensor where a shape was expected grew the process until the host ran out of memory.
- **A cold first run can no longer hang while choosing a kernel setting.** Every candidate setting is now compiled
  under the device's compile time limit, including the kernels whose block size follows from the input (softmax,
  layer and RMS normalization), and a setting whose compile went over the limit is never timed. Before, those
  kernels and some timing paths compiled their candidates with no limit at all, and an over-long compile could stall
  the run.
- **The three kernels of the long-sequence linear-attention path are now checked against an exact reference when
  their setting is chosen**, as the matrix and convolution kernels are: the gated delta rule's float64 reference is
  its three stages, each the reference of its kernel, and a kernel that writes several buffers is judged on every one
  of them. Before, their setting was chosen by agreement between candidates alone, and it could not be certified.
- **The first long linear-attention call on a card with a per-thread register limit no longer spends minutes
  choosing its kernel**: the chunked gated delta rule's state step now tries only the tile and warp combinations
  that fit the registers of one thread, read from the device's description. On a V100 the two combinations that
  spilled cost 154 s of compilation; the step it picks is the same.
- **A kernel compile or proof stopped from outside no longer answers the next one**: when a run stops waiting for
  its background compile worker (a timeout, a signal, Ctrl-C), the worker is ended with the abandoned job. Before, the
  job's late end was read as the answer to the next compile, which failed with an unexplained exit. A worker's exit
  is now said by its meaning.
- **The first call of a mixture-of-experts router with 256 experts no longer spends six minutes choosing its kernel**
  on a card with a per-thread register limit: the routing kernel now tries only the tile and warp combinations that
  fit the registers of one thread, read from the device's description. On a V100 three combinations never finished
  compiling and each waited for the 120 s bound; every certified choice stays.
- **Seven operations now give torch's answer where they gave another or stopped.** `tensor_split` returned its input
  unsplit and now cuts it into the near-equal parts or at the indices asked. `atleast_1d` and `atleast_2d` returned
  their input unchanged and now add the missing axes. `angle` of a real tensor answered 0 for negative entries and
  now answers pi there. `repeat_interleave` with a whole-number count and `interpolate` in nearest mode with a scale
  factor raised an error and now return the repeated or resized tensor; `bernoulli` of a tensor of
  probabilities raised an error and now draws.
- **Streaming a model's layers no longer hides a failed copy stream**: when the device's copy stream could not be
  opened, the copies used to fall back to synchronous ones without a word, and the run went slower for a reason nobody
  saw. `LayerPrefetcher` now stops with the driver's reason.
- **Whether a device shares the host's memory is read from the device**: it used to be guessed from the device's name,
  so a device with an unexpected name could be wrongly treated as needing copies, or as needing none. It is now the
  device's own answer.
- **Adding or reducing 64-bit integers into a tensor by index works on the Apple GPU**: `scatter_add` and
  `scatter_reduce` (sum, maximum, minimum) of 64-bit integers stopped with a compiler error on a GPU without 64-bit
  atomic operations. They now give every output element its own worker, which needs no atomic operation, and the answer
  is exact on every device, the same as before wherever it already ran. An index outside the output is still refused
  by name.
- **Top-k of float32 values keeps the values exactly**: the top-k operation used to round float32 inputs through half
  precision, so the values it returned were slightly off, values above 65 504 came back infinite, and values half
  precision cannot tell apart could be ranked in the wrong order. It now works in float32 throughout. Mixture-of-experts
  models choose their experts from their exact gate scores, and top-k sampling keeps exactly the k most likely tokens.
- **`arange` with whole-number bounds gives 64-bit integers**, as PyTorch does, when no dtype is asked.
- **A seeded draw refuses a distribution it cannot sample**: when every candidate token is masked out or a score is not a number or infinite, the draw now stops with a named error instead of quietly choosing the first token, and the seeded stream stays in step. This holds for a greedy draw (temperature 0 or below) too, and a score that is not a number is refused before top-k or top-p could hide it.
- **The Triton engine no longer stops on a graphics card whose description states no screening size**: it takes the
  library's conservative default (32 MiB), which screens fewer bytes at a time and never changes a result. A size
  stated for the card is still the one used.
- **A confirmation run (`--certified-only`) no longer stops on an element-wise kernel the shipped tables do not
  list**: it checks that kernel once on generated inputs at its first launch, with no model data and no timing, and
  keeps the result, so the next launch and the next run read it instead of checking again. A confirmation run still
  never runs a tuning sweep.
- **A tuning directory that ships its element-wise tile proofs checks clean**: the certificate check no longer
  reads the tile proof table as a kernel certificate and refuses it; the table keeps its own reader.
- **Element-wise tile proofs are shared by compiler builds proven to produce the same binaries**: a build that the
  tuning directory already serves through a checked alias, because it compiles byte-identical kernels, now also reads
  and keeps the element-wise tile proofs of the build it is aliased to, instead of needing its own proofs.
- **A tuning proven again under a newer compiler is kept as one tuning with two proofs**: when the same setting and
  the same matrix-unit tile are proven again, the new proof now joins the stored one instead of being filed as a
  second, competing setting because the run's measured timings differed. A different tile is still a different setting.
- A value a model keeps in float32 inside a bfloat16 model (such as the decay of a recurrent layer) stays float32 on bfloat16 hardware, as it already did on float16 hardware, instead of being rounded to bfloat16 and losing the precision its recurrence needs.
- **A tuning candidate that never completes no longer holds the run**: a candidate's first launch in a runtime
  tuning sweep is waited on within the device file's `autotune.completion_bound_s` (60 s on every shipped class).
  A candidate whose launch does not complete in time is excluded and named (`[AUTOTUNE_DID_NOT_COMPLETE]`, with
  the kernel and its settings), and the sweep goes on with the next one once the device has finished its work.
  If the device never finishes it, the run ends with a named error (`DeviceDidNotDrain`) instead of waiting for
  ever. Before, the wait had no bound: a single launch that never completed held the run with no message.
- **RMS normalisation with a half-precision weight rounds as the reference does**: the normalised row is rounded
  to the weight's precision before the weight multiply, then once more at the store, so the Triton branch's
  kernel gives the reference's bits for bf16 and fp16 weights. `rms_norm(..., weight_dtype=)` names the precision
  the weight is declared in, so a weight kept in float32 for speed still rounds as its half-precision original
  (by default, the weight's own precision). A float32 weight gives the same bits as before, and the tuned
  settings already certified for RMS normalisation keep serving.
- **A tuning sweep on a nearly full card no longer stops every later tuning**: the sweep's compile worker only
  fills the on-disk compile cache, so it now compiles without loading the kernel and opens no device context of its
  own. A card too full to give it memory is a named, recoverable answer (`CompileWorkerNoContext`): the memory the
  previous key left in the pool is returned first and the worker is asked once more, then the candidate is recorded
  as unable to compile for lack of device memory and the sweep goes on with the next candidate and the next key.
  Before, one out-of-memory context refusal made every later key fail, the smallest included, and the autotune
  headroom guard misread the worker's refusal as a refused benchmark buffer and retried it.
- **A runtime autotune sweep is no longer counted as the step's memory**: a launch whose key the tuner does not hold sweeps first, and what the sweep allocates (candidates, screening copies, `do_bench`'s 256 MiB flush scratch) is freed when it ends. Allocated inside a step whose memory was being measured, it was counted in the watermark a replay slab is sized from, and the slab then held it for the plan's life (a 1 MB plan measured 269 MB). The sweep now runs inside `memory.slab.unmeasured()`, so the watermark counts the step alone.
- **`install-metal` installs only Apple GPU wheels that are actually published**: a Python counts as covered once
  every wheel it needs is uploaded to the release, read live by asking each wheel's own download address
  (`published_tags()`; no API, so no API rate limit). A Python whose wheels are still on their way is refused by
  name, with the missing file and the Pythons that are covered, instead of failing on a download error. Coverage
  grows by itself as wheels are uploaded, and an answer that says neither (network, timeout, another status) is
  refused by name too.
- **Triton on Turing, Ada, Blackwell, Pascal and Maxwell cards**: running with Triton on these NVIDIA cards was refused because their device files lacked the autotune screen's settings. They now carry the same values as every other card, and a test checks that every shipped device file declares each setting a launch needs. On these cards the attention kernel picks its tiles from the candidates that fit the card's shared memory, as the compiler reports it, rather than from a table measured on other cards.
- **Quantized decode fills every card**: the single-token int4 matrix-vector product sizes its grid from the number of multiprocessors the card itself reports, so a card whose device file never named its count gets the same occupancy as the ones that did; a backend that reports no count keeps the fixed tile, and a malformed setting in a device file is refused by name.
- **A restarted element-wise proof process closes its predecessor first**: the process that ended on its idle bound is
  closed and reaped before the next one starts, so its pipe is no longer left to the garbage collector (a
  `BrokenPipeError` printed while finalizing on Python 3.15) and its error file no longer stays open.
- **`scatter_reduce` with `include_self=False` keeps what no index reaches**: a position no index reaches keeps the
  input's value, a reached one is the reduction of the values scattered there alone (the whole output was filled with
  the mode's identity, and `amax` / `amin` crashed). The output starts as a copy of the input, one scatter writes the
  identity at the reached positions only, then the reduction runs; a mode it does not run (prod, mean) is refused by
  name before any launch.
- **An index out of range is refused by name** in `scatter`, `scatter_add`, `scatter_reduce`, `gather` and
  `index_add` (aten's contract 0 <= index < size; a negative index is not counted from the end): `"<op>: index out of
  range"`, through the library's fault word, now armed on every backend: the failing lane stores its code (a
  predicated store) and the word is read at the next sync or device-to-host read (on CUDA and HIP by one 4-byte
  copy, only once a bounded kernel has run). The lane is masked off, so nothing is written past the output or read
  past the input before the refusal arrives, and `index_add` no longer drops the source row silently.
- **No bounded index kernel compiles in Triton's debug mode** (`embedding`, `index_select`, `index_put`, `gather`,
  the scatter family, `index_add`): debug mode kept `tl.device_assert` but also armed Triton's integer-overflow
  sanitizer over the index arithmetic; the refusal by name now goes through the fault word above.
- **Public text**: the README says `macOS (Metal)`, and platform caveats are reworded.
- The library's own tests hold its index-fault channel, its device-runtime seam and its expandable large-class pool,
  written against this release (they lived in the engine's tests): a bounded kernel stores into the fault word behind
  its compile-time gate, the channel is armed on every backend, backend selection names every condition it tests,
  and the chunk rule's granularity question is answered by the stand-in driver.
- **Device files carry only the tile settings the library reads**: the generic `default`, `bmm`, `conv2d` and
  `reduction` tile entries, which no kernel read, are gone from every device file, so a value in a device file
  is one that changes what runs; a test keeps it so.
- **On AMD GPUs a helper process runs on the card it was given**: when both `HIP_VISIBLE_DEVICES` and
  `CUDA_VISIBLE_DEVICES` are set, the HIP runtime reads only the first (ROCm 7.2), and the library now narrows that
  one for a child process (the replay probe and the element-wise proof worker), instead of the one HIP ignores,
  which showed the child every card in the wrong order. `ROCR_VISIBLE_DEVICES` keeps filtering before either.
- **A truncated weight file is refused by the float16 range check**: a tensor whose stored bytes lie past the end
  of its file (a cut download) is now named in a refusal, instead of being counted as checked and answering that
  the weights fit float16 when the missing values were never read.
- **The storage read-rate measure releases what it opens**: a failed file mapping during cache eviction is reported
  as such and never synced, a mapping is always unmapped, a trial closes every file it opened even when one fails
  to open, and a file shorter than its read pieces ends its read instead of looping.

## [0.1.16] - 2026-12-02
### Fixed
- **Windows WDDM runtime context measurement (`backend/process_memory.py`)**: added `device_memory_info()` and `measure_runtime_context()` so per-process NVML remains primary on Linux/TCC while Windows WDDM (where NVML reports per-process `usedGpuMemory` as `NVML_VALUE_NOT_AVAILABLE`) falls back to the measured device-level NVML used-memory delta around CUDA context creation (clamping non-positive deltas caused by concurrent desktop frees to `0`, and still returning `None` when device-level NVML is absent).
- **PyTorch (`--compiled`) path without Triton installed (`ops/_configs.py`, `memory/allocator.py`, `memory/kv_host_pages.py`)**: removed eager top-level `triton` imports from `ops/_configs.py` (making `next_power_of_2` pure Python and lazily importing `triton` in config builders), guarded `kv_host_pages.py` so `HostPages` imports without `triton` while preserving module-level Triton kernel and launcher-seam behavior when `triton` is installed, and avoided importing `ops.wrappers` in `DeviceAllocator` when no hardware profile has been stashed.

## [0.1.15] - 2026-12-02
### Fixed
- **Windows `triton-windows` floor & `PTXASError` import guidance (`backend/triton_floor.py`, `ops/_configs.py`)**: explicitly name `triton-windows>=3.5.0` (read from the single-source floor declaration) on `win32` both when the installed Triton is below the floor and when importing `triton` / `PTXASError` fails.

## [0.1.14] - 2026-12-01
### Fixed
- **Windows RTX 4070 / Ada (`sm_89`) & NVIDIA `autotune.buckets`**: added `autotune.buckets` ladders (`elements`, `default`, `W`) cleanly inside the single `autotune` block across `ada`, `turing`, `blackwell`, `blackwell_consumer`, `pascal`, and `maxwell` device profiles (zero duplicate YAML keys).
- **NVML + AMD iGPU backend selection**: `backend.runtime.gpu_backend()` now checks `_nvml_gpu_count()` via single-source `libnames.NVML` before probing HIP, refusing a missing CUDA runtime with `NoGpuRuntime` instead of falling through to HIP on Ryzen + NVIDIA hosts.
- **Single-source Triton version floor**: `ops._configs.every_candidate_refused` delegates to `backend.triton_floor.ensure()`, raising `TritonBelowFloor` by name when Triton / `triton-windows` is below `3.5.0`.
- **Wheel hygiene**: source comments and docstrings reworded so the built wheel and sdist pass `tools/check_wheel_hygiene.py` with 0 hits.

## [0.1.13] - 2026-12-01

### Fixed
- **Element-wise tile proof free-VRAM pre-check (`ops/ew_proof_child.py`)**: query NVML free memory on single-card runs in `proof_device()` and refuse by name with `ProofCouldNotRun` before spawning a child CUDA context when free VRAM is below 512 MiB, preventing on-the-spot proofs from OOMing a card holding a loaded model.

## [0.1.12] - 2026-11-28

### Added
- Public names for what a planner reads: `nbxtensor.ops.matrix_units.matrix_unit` (moved from `ops._configs`, the one
  decision point every library reader now goes through) and `nbxtensor.ops.operand.Spec` (moved from `ops._cost`,
  which imports it); and `nbxtensor.backend.metal_device.device_limits()` (each limit asked through the device door, `nbxtensor.device.apple_gpu_limit(key)`, judged on its own), the Apple GPU's working-set budget and
  largest single buffer asked of `MTLCreateSystemDefaultDevice()` without opening the Metal runtime, refused by name
  (`MetalUnavailableError`, its reason) when the device cannot be asked.
- The host's speeds beside the device's (`nbxtensor.backend.host_measure`): `host_matmul_gflops` (a float32 GEMM on
  numpy's BLAS) and `host_memory_gbps` (one host-memory copy), moved unchanged from NeuroBrix's planner, which keeps
  calling its own copy until its side moves.
- The expandable range's chunk BY RULE per memory class (`nbxtensor.memory.chunk_rule`, data in `chunk_rule.yml`): on
  a class with an entry the allocator takes the largest chunk of the class's measured grid that replayed faster than
  the driver segments, is whole units of the device's VMM granularity, and lies within the allocator's bound (what a
  refusal's reclaim can strand, (2 (B + 1) + 1) chunks for B large blocks live at the carried run's peak, within the
  card's room over that peak; 75.7 MiB on the carried 16 GB recording). Both measured classes (16 and 32 GB) get 64 MiB, so
  their first launch owes no chunk sweep (40-48 s on the rack, and its choice varied between 16 and 32 MiB). A class
  with no entry is measured once and kept, as before.
- The library's bits epoch (`autotune_certified.BITS_EPOCH`, now 1): one number raised by every change that moves a
  kernel's bits. Every proof the placement rule (`file_certification`) files carries it, and the entries a file holds
  from another epoch are dropped as it files, so a certifying tool writes the new epoch with no change of its own. At
  load a certificate of another epoch, or with none (every certificate written before the matrix-family rule of
  2026-11-22), is REFUSED BY NAME - the file, its epoch and the library's - and its keys take the normal autotune
  path: a user who certified with the old library is not served stale settings after the upgrade.
- The machine's replay artifact (`autotune_cache`, the configurations its own sweeps chose) is named by the bits epoch
  too (`autotune_configs_<arch>-<generator>-e<epoch>.json`, its screen exclusions likewise): after an upgrade that
  raises the epoch the older artifact is never read, so it cannot seed back a setting the certificate's epoch refusal
  sent to autotune. An artifact of another epoch, or under the old name of before the epoch (what every machine
  holds today), is named once in the log - the file, its epoch and the library's - and its keys sweep.
- A weight reader that measures itself on the load it serves (`nbxtensor.io.reader.Reader`): the model's weight files
  are read with parallel reads that start at one and double while the rate measured on those same reads rises, then
  settle on the best width. Nothing is measured ahead of the load and nothing is kept; the caller sets the most reads
  it allows (no default), and `measured()` returns the width reached, the rate at each width, the bytes and seconds.
  A width an earlier load settled on can be handed back (`Reader(ceiling, start=)`): the reader starts there instead
  of at one and keeps measuring it, and `measured()` gives every reading per width and the spread at the width
  reached, so the application can keep the figure with its spread. The library itself keeps nothing.
- The weight reader judges a width on a window of its reads: the window opens once the reads started before the
  width moved have ended, and each read gives it the bytes it moved inside it, pro rata to its life; a width is no
  longer overrated by the reads carried into it nor underrated by the reads still in flight at its end. A window the
  end of the load reaches before it is judged is not judged: a short load no longer settles a doubling or two low. A load
  too short to conclude ends unsettled, and `measured()` then gives the best width it measured with its spread, never
  the next width to try. `Reader.close()` ends its threads (the reader's maker owns its life). The read-rate trial
  functions it replaces (`workers_for`, `measure`, `choose`, `mount_of`, `can_bypass_the_cache`) give a
  `DeprecationWarning` when called.
- `backend.install_help.one_device_env(device)`: the environment of a child process that sees one device only, through the
  variable the backend's runtime reads to hide devices.

### Changed
- A matmul-family call runs one fixed unit by rule, never by a timing: where the device profile declares a matrix unit,
  the operands' dtype has a representation on it and the call's rows fill its smallest tile, `mm`, `addmm`, `bmm`,
  `baddbmm` and `conv2d` run on the unit, and every other call runs the FMA kernel; the fused mixture-of-experts GEMM
  has its own rule, read from its activations' dtype only: float16 activations run on the unit's `mm` tiles whatever
  their rows, any other dtype runs the FMA kernel; a device that declares no matrix unit has one path, the FMA kernel. Before, the certificate of a `mm`, an `addmm` or a
  fused MoE launch chose between the two by which was faster on the card that certified it, so two certifications of one
  key could answer a near tie two ways, and a launch with no certificate took the unit where a fused MoE took the FMA
  kernel. The certificate now names only which of the unit's own tiles (all of one set of bits); an entry that names the
  FMA kernel, or a tile the profile does not declare, is refused by name (`autotune_certified.refused_unit_entries`, said
  once) and the rule's tile runs; `NBX_AUTOTUNE_CERTIFIED=off`, a confirmation run and a tuning sweep of the FMA kernel
  no longer move the unit; a certificate's unit tile is no longer required to beat the FMA kernel's time.
- The cost of the fixed unit, from the shipped NVIDIA certificates: of the 9,752 entries timed on both routes, 447 (4.6
  percent; 0.3 percent of the fp16 matmul keys to 16 percent of the fp32 addmm keys) were faster on the FMA kernel, by a
  median of 13 to 208 microseconds per group of kernel, dtype and card class; 10,228 further entries were never timed on
  the unit (no cost is known for them), and all 10,675 name the FMA kernel for a launch the rule gives to the unit: they
  are re-certified by the certification queue.
- The library's tests no longer carry a test that imports the engine: the check that Prism's budget reader never builds a
  card of 0 MB from a broken driver lives in the engine's tests, and the library's own check (the runtime's refusal is
  raised by name) stays.
- The expandable pool's chunk probe runs each replay on its own card alone, and stops a candidate once more than half
  of its replays lie on one side of the bound the driver segments set (with an odd count, a replay also stops at that
  bound). It picks the same chunk as the full sweep on every draw; on the recorded seconds of a 4-card V100 rack it runs
  17 replays of 24 and about a tenth of their replay time. The replay still runs under the card size the recording was
  recorded on: under the recording's own live peak the same events are refused and map more, not fewer.
  `pool.simulate` now returns the chunks it maps and unmaps.
- The library names no application in the autotune record's module walk: the kernel modules it walks for autotuners are
  its own (`nbxtensor.ops.`) and the prefixes the application registers (`autotune_cache.register_kernel_module_prefix`);
  the engine's `neurobrix.kernels.ops.` prefix is gone from the source (the engine holds no autotuned kernel under it
  today). The application gives the replay cache directory through `autotune_cache.set_replay_cache_dir` (a path or a
  callable read when used), which wins over every default; the engine's own variable and `~/.neurobrix` home stay as the
  default until the engine passes its directory, so the engine keeps its cache where it is, and leave with that call.

### Deprecated
- The read-rate trial API of `nbxtensor.io.read_rate` (`workers_for`, `measure`, `choose`, `mount_of`,
  `can_bypass_the_cache`, `WITNESS_BYTES`, `START_BYTES` and the private `_median_of_three`) has no caller once the
  engine reads through `io.reader`; it is removed in the next library release. `read_seconds`, `trial`, `pieces`,
  `PIECE`, `evict` and `cold_read_gbps` stay.

### Fixed
- The test that gates Python `and` / `or` in the library's kernels spares a boolean operator in an `if`, `while` or
  conditional-expression test only when its operands are compile-time values (it spared any test by position), and finds a
  kernel through the module's imports (`import triton as t` with `@t.jit` was missed). No kernel of the library changes.
- The test that gates Python `and` / `or` in the library's kernels states what the engine's own gate reads (the library's
  `ops` kernels too, where it was red on the matrix-vector kernel) and what a mixed expression loses (the dropped
  operand's effects and block shape, not a mask); only its text changes.
- The copy of U a tuning call holds is read from the chunked gated delta rule's workspace entry for U, not typed beside
  it, so the cost's copy and the buffer the kernel launches cannot drift apart; a test changes the workspace's U and
  the copy follows.
- A tuning keyword the installed Triton's autotuner lacks is refused with the kernel's qualified name in the message
  (`module.kernel`), so a failure at import says which kernel asked for it.
- Where the library hands a launch to Triton's own driver (a kernel that is not the library's, and the differential arm
  `NBX_LAUNCHER=triton`), it first finds the C compiler that driver builds its C helper with, resolved as Triton resolves
  it (`CC`, else `gcc` then `clang` on PATH), and refuses a missing one by name (`NoCCompiler`) instead of failing on
  "Failed to find C compiler" inside the first build. A `CC` naming a compiler that does not exist is refused by that name.
  The library's own launch path needs no C compiler and is not checked: a kernel compiles to its binary with the vendor's
  assembler and the library's driver loads it. Triton builds only on a cache miss, so a machine whose Triton cache already
  holds the built helper keeps working with no compiler: the refusal is registered as Triton's build implementation
  (`triton.knobs.build.impl`), which Triton reaches only on a miss, and the driver is made at once, so the helper loads
  from the cache or the miss is refused by name before the hand-back.
- The launcher checks the installed Triton once against the floor the library declares and refuses a Triton below it by
  name, with no fallback: the dependency's floor binds only where pip installs Triton, so on a Mac or with a source-built
  Triton anywhere an older one still failed on an AttributeError at the first launch (qa on 1217). The floor is read from
  the declaration (the dependency line of `pyproject.toml` beside the source, or the installed package's metadata), never
  typed a second time; a local version such as `3.8.0+git4a15f415.nbx1` is read as its release, and a pre-release is
  below the release it precedes.
- The library's metadata states its Triton floor, 3.5.0 (`triton>=3.5.0`), the first release with everything the launch
  path calls without a fallback (`JITFunction._pack_args`, `is_gluon`); it allowed any Triton before, and an older one
  failed on an AttributeError at the first launch. A test reads the declared floor and the installed Triton against it.
- No kernel of the library uses Python's `and` / `or` to produce a value, which Triton deprecates on tensors and
  short-circuits without a word on compile-time constants; a test reads every kernel for it. The one case, a
  compile-time check in the matrix-vector kernel, computed the right answer and is now two checks.
- The cost of the chunked gated delta rule names the copy of its U buffer a call that tunes holds (134 MB at a
  length of 8192 with 32 value heads of 128): its peak memory is now the cold call's. Before, that copy was left out,
  so a memory plan could fit a call whose first run did not fit.
- A kernel's tuning keyword that the installed Triton does not take is refused by name when the kernel is defined.
  Before, it was dropped with a warning, so a Triton lacking `restore_value` or `reset_to_zero` would have tuned an
  overwriting or accumulating kernel on its previous configuration's output.
- Certification measures every candidate configuration from the state the caller gave: the arguments a kernel declares
  `restore_value` are copied back and those it declares `reset_to_zero` are zeroed before each run, as Triton's own
  tuning does. Before, a kernel that overwrites an input or accumulates into a buffer gave every candidate after the
  first the previous candidate's result as its input, so correct configurations could be excluded and wrong ones kept.
- A device block taken while the memory pool was on and freed while it is off goes back to the pool, and its segment
  goes to the driver once wholly free. Before, the free handed that one block to the driver alone: the driver refused
  a block inside a segment, and released the whole segment for its first block while the segment's other blocks were
  still in use, so the next write to one of them crashed the process.
- A tensor zeroes in place with `zero_()`, so a kernel that declares `reset_to_zero` tunes through Triton's own tuning.
  Before, that tuning failed with "object has no attribute 'zero_'". Zeroing a strided view with `fill_(0)` now
  zeroes that view's elements only; before, it cleared a contiguous span from the view's first element.
- Every kernel launches through nbxtensor's launcher whatever module a program imports first: each kernel module
  installs it. Before, a program whose first kernel came from a module other than `wrappers`, the twelve `*_wrappers`
  modules, `token_bitmask` and `memory.kv_host_pages` (the chunked gated delta rule imported alone) failed on Apple
  with "Arg 0: expected an MPS tensor".
- The chunked gated delta rule gives the right result on its first, untuned call: tuning now restores the buffer its
  state kernel overwrites. Before, the first call of a run with no tuning cache returned a wrong output and state.
- Conv2d and the mixture-of-experts kernels no longer refuse an NVIDIA card for want of its shared-memory figure, on
  any card the bundled compiler targets. They size their tiles by the card's shared memory per block and refuse by
  name when no device file states it; the library described
  only compute capabilities 7.0, 8.0 and 9.0, so a Pascal, Maxwell or Blackwell card got a refusal instead of a run,
  and, with the library alone, a Turing card read Volta's 96 KB and an Ada card Ampere's 164 KB, figures above the
  card's own 64 KB and 99 KB: tiles offered that the card cannot hold. The library now describes 5.x, 6.x, 7.5, 8.9,
  10.x and 12.x in its own device files (Turing, Ada and Blackwell moved from the engine's files, where the library's
  keys had stayed), each figure with its NVIDIA source. A minor without a file of its own reads a file of its major
  only where that file lists it with its own figures, every documented minor listed (10.7 holds 327 KB per block where
  10.0 holds 227); a minor no file documents is refused by name, never handed its major's figures. Sm_86 (A10, A40, RTX 30) now reads its own 99 KB where it
  read sm_80's figure, and sm_80 reads 163 KB, the documented figure per block, where 164 KB (the figure per SM) was
  written. A test checks every target of the shipped ptxas against NVIDIA's documented figures.
- Conv2d gives the same bits whichever launch candidate the run-time autotune picks. Its input features are summed in
  one fixed 16-wide chunk order whatever the candidate, and on a GPU whose threadgroup memory cannot hold a
  candidate's float32 accumulator tile that candidate is no longer offered: Metal lowers such a tile in passes and
  adds in another order (on an Apple M4 Pro every 64 KB tile gave other bits than the 32 KB ones). The limit is read
  from the device profile: Apple GPUs keep 34 of the 36 candidates, a V100 all 36. A test launches every candidate
  conv2d may choose and requires one set of bits.
- A device tensor still alive when the program exits no longer prints "Exception ignored ... TypeError: 'NoneType'
  object is not iterable" while a slab-served run's interceptor is installed: a tensor freed while the interpreter
  shuts down frees nothing, since the driver takes every device buffer back with the process.
- On Apple GPUs, a timing event now comes after the kernels launched before it: the benchmark (`launcher.do_bench`)
  and the certification timer measure the kernel. Before, every matmul read about 0.1 ms whatever its size (a 2048^3
  fp16 matmul: 0.08 ms against 3.0 ms by the wall clock), so autotuning and certification on Metal ranked their
  configurations on a number that did not depend on them. Ordering events (expert slots, weight block uploads) now
  also come after the work encoded before them. The same timer serves the run-time autotune of a key with no
  certificate on the user's own machine, and a test now proves that path ranks on times that follow the work.
- A served model gives the same answer on every fresh install. Softmax, RMS norm, layer norm, the vector GEMV and the
  paged decode attention summed in an order that followed their launch configuration (warps, rows per program, the K
  chunk, the attention tile), and a key with no certificate gets its configuration from a run-time autotune that picks
  by timing, so two installs could pick differently and round differently. The fault was already in published
  releases: nbxtensor 0.1.3 (with neurobrix 0.6.8) and 0.0.8 (with neurobrix 0.6.3) changed the fifth answer of a
  granite-3.1-1b-a400m conversation on some fresh installs and not others, on both V100 memory classes (2 and 3 of 6
  on a 32 GB card; each old release ran on a fresh install holding this release's measured hardware profile, copied
  in). Every candidate of these kernels now sums in one fixed order: row sums and dot products pairwise
  in a fixed tree, the GEMV over K in fixed 128-wide sub-chunks, the paged decode by one fixed 64-position tile; the
  norms divide correctly rounded. With this release the same conversation gave the vendor's answer on 36 of 36 fresh
  installs, 18 on each memory class, where the library before it gave it on 17 of 24. Cost on a V100: the paged decode
  kernel is 3 to 10 % slower, a served chat within run-to-run noise (8000-token context: 101 against 103 tokens/s);
  the norms and the GEMV are within noise. Tests launch every candidate of these kernels, and of matmul, addmm and
  baddbmm, and require one set of bits. A norm over a feature width of 1 computes (the single product), and a GEMV
  candidate whose K chunk is not a whole number of sub-chunks is refused when it is compiled instead of storing a
  partial sum.

## [0.1.11] - 2026-11-18

### Fixed
- nbxtensor installs on native Windows: triton is asked for only where PyPI publishes it,
  `triton; sys_platform == 'linux' and (platform_machine == 'x86_64' or platform_machine == 'aarch64')` (PyPI's
  triton files are manylinux x86_64 and aarch64 wheels alone); `triton; platform_system != 'Darwin'` had no solution
  on win_amd64. macOS keeps its Metal Triton built from source, as before.

### Added
- Per-kernel GPU time on CUDA: `kernel_times` puts every launch and every copy or set that reaches a device between two
  timing events on its stream (`nbxtensor.backend.cuda_profile`), the host never waiting, so the run keeps its cadence;
  the table adds the GPU time between kernels, the session's own host time, the most its figures overstate the kernels
  and the wall time no interval holds. Another backend than Metal and CUDA is refused by name; the output bytes do not
  change.
- `nbxtensor.ops.moe_route.moe_route` routes the token step and the prefill alike, over `[T, H]` or `[B, T, H]` in one
  launch (one program per token row: a row routed inside a prefill is the row routed alone, byte for byte), with its op
  census (`ops/moe_route_census.json`), its certification keys (`tools/moe_route_certification_keys.py`, from
  `launch_keys.moe_route_launches`) and its synthesis in the certification harness.
- The routing reads its hidden rows at any batch stride (a view of a longer buffer), proven by a padded-stride case on
  the interpreter; `ops/moe_route.py` and `tools/moe_route_certification_keys.py` are listed in the kernels' provenance
  table (written here, class A).

### Changed
- A flash launch with fewer query rows than keys whose own key the directory does not hold is served the certified
  square key of its key length (`launch_keys.square_default_key`), at the launch site and when a warm replay cache is
  seeded; a confirmation run refuses by name only when the square is not certified either.

## [0.1.10] - 2026-11-17

### Fixed
- The chunked gated delta rule's kernels take their program ids as 64-bit integers (`tl.program_id(..).to(tl.int64)`),
  so the flat offsets they compute do not wrap on a long sequence.

### Changed
- The gated delta rule's census names follow the public-name rule (a public name states nothing of the application):
  `GATED_DELTA_RULE_CENSUS`, `GATED_DELTA_RULE_CENSUS_FORMAT` and `gated_delta_rule_census` are private
  (`_GATED_DELTA_RULE_CENSUS`, `_GATED_DELTA_RULE_CENSUS_FORMAT`, `_gated_delta_rule_census`); the six
  `cache_clear` call sites of the tests name the private reader.

## [0.1.9] - 2026-11-17

### Added
- The gated delta rule over a sequence has a chunked form beside its serial scan
  (`nbxtensor.ops.gated_delta_rule_chunked.gated_delta_rule_chunked_wrapper`, ported from flash-linear-attention, MIT):
  64 tokens solved at a time with matrix products, every product and the state float32, the state handed to and from
  the serial scan unchanged. Its cost is `nbxtensor.ops._cost.gated_delta_rule_chunked` (the float32 workspace by name),
  its launch keys `launch_keys.gated_delta_rule_chunked_launches`.
- The op `gated_delta_rule` runs the form the census beside the kernel (`ops/gated_delta_rule_census.json`) certifies
  for the call's dimensions: one token always runs the serial scan; a call whose dimensions are in no cell is refused
  by name. Every cell ships uncertified (the serial scan runs, the output bytes unchanged) until
  `tools/measure_the_chunked_gated_delta_rule.py` measures it on a card against the serial scan and flash-linear-
  attention's chunk form.
- `nbxtensor.io.safetensors.stack_shards` / `concat_shards` (`ShardRef`, `ShardConcat`, `ShardStack`): one parameter
  built from several stored tensors, in the stored dtype, peak memory the result plus one source; disagreements raise
  `ShardsRefused` naming the sources.
- `nbxtensor.ops.moe_route.moe_route`: the routing of a mixture-of-experts layer for one token as one kernel (the
  float32 router product, sigmoid or softmax scores, an optional choice bias, grouped or ungrouped top-k, the
  renormalised and scaled weights), refused by name outside its shapes, dtypes and attributes; its launch key
  `launch_keys.moe_route_launches`, its float64 reference `oracles.fp64.moe_route_oracle`. It stays outside the
  dispatch table and reaches `fused_moe` through its precomputed-routing entry.

## [0.1.8] - 2026-11-15

### Added
- `nbxtensor.memory.peak_memory_allocated(device)`, `reset_peak_memory(device)` and `pool_stats()`: the allocator's
  peak, its restart and the pool's counters through the public API.
- `nbxtensor.device.target_name()` (`<backend>-<arch>`, as measured and certified settings are keyed),
  `declare_target(maker, capability)` and `install_shadow(devices)` (a card-less process that forms every launch key a
  run would, refused with `DevicesVisible` while a device is in sight); `TargetNotDeclarable` names a target that
  cannot be formed from a capability number.
- `nbxtensor.profile.kernel_times()`: where a real run's GPU time goes on Metal, kernel by kernel (and the copies as
  one row). Inside it every launch runs alone and is timed on the GPU at its own boundaries: the table ranks kernels;
  it is not the production speed, and its header says so. The output bytes do not change.

### Changed
- The replay runs as CUDA graphs wherever the backend offers them, on one card too: a plan recorded on one card (the
  record naming its card, a device sync on that card) is captured as one graph; a plan that crosses cards is refused by
  name before any capture, and a refused capture keeps the direct replay for its bucket. The opt-in switch
  (`NBX_REPLAY_GRAPH`) is gone; the output bytes are identical.
- The fused SwiGLU with split gate and up tensors runs as one element-wise launch at the element-wise class's certified
  tile (its fixed 16 x 1024 tile spilled): the same bytes.
- On an Apple M4 Pro the command stream is committed every 16 dispatches (`backend/devices/apple/apple_m4_pro.yml`):
  the GPU starts a step while the host is still encoding it.

### Fixed
- `served_certification` answers what a launch is served: a key certified under its generator's alias (the one hop
  a launch's lookup takes) is found by a planner too, so a plan no longer counts a served key as missing.
- A peer question the GPU runtime fails is refused by name (`DeviceAllocator.can_access_peer`), never read as "no
  peer"; the expandable memory range asks that one door which cards may reach its memory.
- `install_shadow(devices)` installs on a host whose GPU runtime is there without its driver (it sees no device);
  a driver that loads and refuses still raises its `DeviceQueryError`.

## [0.1.7] - 2026-11-13

### Changed
- `nbxtensor.dtype.outputs.amp_fp32_output_dtype`: under float16 compute on a graph built wider than half (float32,
  float64), an op computed in float32 inside stores float32 unless the record narrows it; the range contract (`safe`)
  narrows half graphs only, as the bfloat16 rule already keeps a float32 model's float32 outputs.
- `nbxtensor.memory.kv_host_tier.host_tier_pages(budget_bytes, num_layers, k_page_bytes, v_page_bytes)` takes a
  page's parts and sizes the page itself.
- A decode step that stabilizes its allocations serves them from one recycled `StepSlab` from its first stabilized run.

### Added
- `nbxtensor.memory.weight_arenas()`: a weight set's memory, counted per device and in page-locked host memory,
  allocated once and pinned once its host weights are written.
- `nbxtensor.io.safetensors.mapped_view`: a host tensor over a weight's bytes inside a read-only mapped file, no byte
  copied.
- `nbxtensor.io.mapped_shards`: weight files mapped once each, the spans host views are built over, and the pages of a
  view's span given back once its bytes are copied to the device (`ShardMaps`, `drop_pages`).
- `nbxtensor.memory.slot_store`, `end_store_request`, `release_store`: a compiled sequence's slot memory and its
  request and unload lifecycle, with `store_held_bytes` and `store_contents` for diagnostics.
- `nbxtensor.memory.step_stabilizer.StepStabilizer`: a decoding sequence's step slab over its first runs (pass through,
  measure, then carve from one recycled slab), ticked once per run.
- `nbxtensor.memory.host_spill.spill_bytes_per_position`: the host bytes one spilled KV position costs, for a server
  that sizes its reach before any spill exists; `HostPages.nbytes()`: the host bytes its slices hold.
- `nbxtensor.inspection.label`: a tensor as a diagnostic line names it (shape, dtype, device and the object's id).
- `nbxtensor.interop.copy_to_address` and `host_bytes`: a tensor's values handed to another array library, into its
  own device buffer or as host bytes in C order.

## [0.1.6] - 2026-11-13

A device and memory API that names every answer of the GPU runtime, refusals included.

### Added
- `nbxtensor.device`: the devices a process sees, the one it works on, the one the next kernel launch runs on, when
  they drain and what each has free (`count`, `current`, `select`, `select_for_launch`, `synchronize`, `drain`,
  `mem_info`, `most_free`).
- `nbxtensor.memory` answers the allocator's figures and the pool's controls by name (`memory_allocated`,
  `pool_cached_bytes`, `peak_device_bytes`, `empty_cache_pool`, the held-memory windows and others): an application
  calls these names, not the allocator class.

### Changed
- Every device answer is exact or a named error. Counting the devices answers 0 only when the host has no GPU runtime
  or the runtime reports no device; a driver error raises `DeviceQueryError` with its code. Choosing the device with
  the most free memory and listing the devices consider every device. A device's free and total memory are its
  measured figures, or `DeviceQueryError` when the driver refuses or the process does not see the device, so a plan is
  always made from what the card really has.

## [0.1.5] - 2026-11-12

Triton models on Apple GPUs several times faster, and the NeuroBrix engine's remaining tensor work as library calls.

### Changed
- Triton models on Apple GPUs run several times faster: nbxtensor now runs each compiled kernel on its own Metal stream,
  in order, and waits for the GPU only where a result is read, instead of after every kernel. Measured on an M4 Pro,
  outputs byte-identical: TinyLlama 1.1B, 256 tokens, 46.2 s -> 8.1 s; granite-3.1-1b-a400m (mixture of experts),
  128 tokens, 22.5 s -> 4.7 s.
- A device assert raised in a kernel surfaces at the next read of a result (or the next launch).
- `NBX_SYNC_TIMING=1` on Apple now counts launches and the time spent issuing them, per kernel; there is no per-launch
  wait left to time.
- The library's documentation lives in its own `docs/` (the API reference, the backends' contract, the device keys;
  `docs/design/` the allocator, cost and design notes; `docs/history/` the inventory and the migration record) and
  the three tensor reference pages (tensor cores through linear layouts, the certified-autotune method, recording a
  replay in a one-shot request) with the Triton CPU install page. The README links them in this repository.
- The int4 MoE decode band's tiles, warps and stages are the defaults the environment variables NBX_MOEV_BN, _BK,
  _WARPS, _BND, _WARPS_D and _STAGES gave them; the band reads no environment variable.
- `memory.deferred_frees`: `DeferredFrees`, `Drain`, `sync_devices_of` - the tensors a run drops, released in batches
  at a bytes cliff, a count or (pool off) a free-memory reserve, every owning device synchronised first, and the
  allocator's out-of-memory reclaimer while the batch lives. The engine's two hot loops held this queue themselves.
- `NBXTensor.item()` on a bfloat16 element returns its value, read as the high half of a float32.

### Added
- `memory.block_upload` (`open_copy_stream`, `upload_block`, `wait_for_upload`, `drop_upload_events`,
  `close_copy_stream`, `wait_device`): a block of host weights uploaded to one device on a copy stream with an
  ordering-only readiness event the compute stream waits on (synchronous, with no event, given no stream), and the
  stream's and events' release. Moved from the NeuroBrix engine's zero3 strategy, which keeps which block moves, when,
  and how much stays resident.
- `memory.shadow.install_shadow(devices)`, `shadow_launch`, `shadow_device`, `DevicesVisible`: the whole shadow device -
  the allocator's direct operations, streams, events and device queries answered without a driver, every launch skipped,
  a value read answering a host-born value or a benign one - refused while a device is visible. Moved from the NeuroBrix
  engine's census, which keeps which keys are recorded and its own seams; `from_numpy`'s stand-in now takes every
  argument `from_numpy` takes.
- `nbxtensor.interop.from_dlpack(obj, device=None)`: take in another library's array through DLPack (a torch tensor,
  a numpy array): host memory is copied in the order it shows, strided views and bfloat16 included; this backend's own
  device memory is used in place (a strided one is first made contiguous on the device); another vendor's device
  memory is refused with its name.
- `backend.triton_ext_driver.kernel_name(kernel)`: the name a Metal kernel was loaded under. The sync counter
  (`NBX_SYNC_TIMING=1`) ranks Metal kernels by their own names.
- `ops.moe_fused.fused_moe(gate_scores, hidden_states, gate_weights, up_weights, down_weights, top_k, num_experts,
  ...)`: a whole mixture-of-experts layer in one call - the routing (top-k and renormalisation, or a blended routing
  taken as given), host experts promoted for the call, the experts' pointer tables, and the path the call's shape and
  placement take (the one-token SIMT bands, the grouped GEMMs, an expert store's slots in runs of experts, the layer
  split over devices); it refuses by name, before any device, a backend that cannot read through a loaded pointer.
  `StackedSlabPromotion` brings a host-resident stacked expert slab to the device once and whole. The NeuroBrix engine
  carried both; it now keeps only its switches and what its diagnostics print.
- `ops.moe_wrappers.moe_decode_vec_int4_pass(...)` and `MOE_INT4_GROUP`: one decode token through a routed layer of
  int4-g128 experts (the `ops.moe_decode_vec` int4 kernels), its launch settings named constants of the module.
- `memory.pointer_tables.tables_for_call(...)`: the pointer tables of one call - fresh for weights that live for the
  call alone, cached otherwise (public; it was private).
- `ExpertSlotStore.decodes_on_card(layer)`, `on_routed(layer, routed, host)`, `on_enqueued(layer, routed)`: what the
  fused op asks and tells a store, answered by default; a subclass decides more.
- `ops.autotune_harness`: the kernel-level harness of a certification - a key's operands drawn at the kernel's width
  (`draw`, `Synth`, `upload`, `NP_DTYPES`), the size a key is drawn at (`Room`, `shortest_row`, `gemm_rows`), the
  operands it draws (`key_operands`), the wrapper run on them with its lazy float64 reference (`synthesize`, every
  autotuned kernel family), the reference of the launch the autotuner sees (`launch_oracle`), every candidate launched
  on a poisoned output, measured and timed (`LaunchUnderTest`, `launch_and_measure`), the matrix unit's candidates
  (`unit_runs`, `fused_moe_unit_runs`), the regime witness (`witness_ms`, `time_launch`) and the configurations
  (`candidate_configs`, `stored_config`, `config_dict`). Moved from the NeuroBrix engine's certifier, which keeps which
  keys, the tolerance, the timing protocol, the memory budget and the certified files.
- `ops.oracles.fp64`: the kernel families' float64 references for a certification (products, MoE, attention, softmax,
  GEMV, row and group norms, row reductions, convolutions), whole under `ORACLE_MAX_MACS` and on windows of the output
  above it (`row_windows`, `conv_windows`, `RowWindowedOracle`, `WindowedOracle`, `HostWindows`), and a kernel's output
  measured against one (`deviation_against`, `oracle_deviation`, `host_values`). Moved from the engine's certifier.
- `ops.attention_wrappers.flash_route_heads`: the fewest heads with which the attention wrapper's route takes the flash.
- `ops.autotune_cache.config_to_dict`, `config_from_dict`: a Triton config as the sweep store and a certified directory
  record it, and back (formerly private).
- `NBXTensor.from_numpy_as(arr, dtype, device)` and `NBXTensor.new_tensor(data)`: a host array's values placed at a
  dtype (a float64 array narrowed to float32 on the host first, since a backend without float64 misreads it), and
  torch's `new_tensor` (a tensor's own dtype and card). Moved from the NeuroBrix engine's computed-buffer placement.
- `io.constants.archived_storage`, `io.constants.constant_array`: a graph constant's stored bytes (the archive
  `torch.save` writes) read and decoded to the dtype it is bound in, without a tensor library. Moved from the engine's
  constant loader.
- `ops.tiles` (`crossfade_ramp`, `tile_window`, `TileBlend`): a tensor computed tile by tile - a tile read as a
  contiguous edge-replicated window, results crossfaded across their overlaps and divided once. Moved from the
  NeuroBrix engine's TilingEngine, which keeps where the tiles sit.
- `ops.axis_slices` (`take_slice`, `take_slice_cyclic`, `put_slice`, `whole_shape`, `own`, `accumulate`, `store`): an
  axis read and written a slice at a time as views, and a contraction's partials summed in an accumulator dtype - the
  stitch of a computation run in slices. Moved from the NeuroBrix engine's chunked region.
- `io.safetensors.bf16_abs_maxima`: the largest magnitude of every bfloat16 tensor of a safetensors file, from its
  stored bytes. Moved from the engine's float16-safety scan.
- `DeviceAllocator.pool_cached_bytes`, `pool_enabled`, `pool_stats`, `blocks_in_use` and `Arena.bytes_on`: the
  allocator's and an arena's figures for an application's memory lines, forensic dumps and per-key states. The engine
  read the allocator's private tables (`_cuda_live_bytes`, `_POOL`, `_cuda_ptr_size`, `_pool_enabled`) in a dozen
  places.
- `memory.oom_advice.held_memory_report(named, big, bucket)` and `Arena.census(large)`: after a refused allocation,
  who holds the device's memory (blocks in use by size, the tensors alive on the large ones named or ORPHAN with their
  referrers, autotuners still holding tensors) and what an arena holds by region. The engine's NBX_LIVE_DUMP_ON_OOM
  dump walked the allocator's tables and Python's gc module itself.
- `memory.memory_pool.release_weights`, `join_weights` and `Arena.release`: a loaded weight set released after
  every device holding it synchronised (the library's bias and pointer-table caches dropped, the pool emptied), a
  second load's arenas joined to the first's, an arena cleared after its devices drain. The engine did each itself
  (its arena clears synchronised only the current device).
- `nbxtensor.memory.release_weights`, `join_weights`, `pool_enabled`, `pool_parked_cap_bytes`, `pool_fit_slack`: the
  application's door to the release and the pool's rules, beside `set_limit`.
- `memory.pool.parks_freed_blocks`, `parked_cap_bytes`, `fit_slack`: the pool's rules for a device, from its file - the
  allocator's own switch, and what a planner prices the pool by. Prism read the same keys and switch again itself.
- `nbxtensor.backend.device_measure`: `matmul_tflops`, `gemv_gbps` and `copies` - a device's GEMM, decode-step GEMV
  and copy speeds (device to device, page-locked and pageable host to device, device to host), timed through the
  library's own kernels and copies. `io.read_rate.evict(paths)` and `cold_read_gbps(path)`: files out of the page
  cache, and one cold sequential read. The engine's planner measured them with its own raw allocations and copies.
- `inspection.values_at(t, positions)`: a few values of a tensor at row-major positions, each element read alone after
  a device synchronisation (a view read in its logical order, never its storage's). The engine's sequential value
  sampler walked the strides and copied each element itself.
- `backend.device_names.ACCELERATOR_PREFIXES`, `accelerator_index(device)`, `to_named_device(tensor, device)` and
  `synchronize_named(device)`: a device name ("cuda:1", "hip:0", "mps:0", "cpu") read once for every backend, a tensor
  moved to the device it names, the named device waited for with the current device restored. The engine's Triton
  strategies and its parked values each read device names themselves.
- `random.seeded_draw.draw_from_probabilities` and `draw_from_masked_logits`: one token drawn on the host from a logits
  row in its own dtype (repetition penalty, greedy at temperature 0, top-p on the probabilities; or min-p and top-p
  written on the logits), and `ops.token_filters.penalize_repeats` / `outside_nucleus` on a device row. The engine
  held the same arithmetic six times (its Triton sampler, the encoder-decoder, dual-AR and TTS flows, and the
  compiled twins of the last two); every copy draws the same tokens through these.

## [0.1.4] - 2026-11-12

### Added
- `ops.oracles.attention_fp64`: the attention family's float64 reference on query-row windows (moved from the
  engine's certifier): K and V widened once, its products through BLAS - 10x faster on a long key range, same values.
- `nbxtensor.backend.frozen_plan`: the frozen-plan replay - a device step recorded once (the allocator's copies, sets
  and synchronisations and the launcher's launches, as actions) and replayed as direct launches or captured device
  graphs: `STATE` (the recording interceptor; `site_of`, the caller's predicate naming where a recording broke),
  `FrozenPlan`, `install_seams`, `arm_launch_recorder`, the action tags. Moved from the NeuroBrix engine, which
  keeps only when a step is recorded, verified and replayed.
- `frozen_plan.measure`, `room_for`, `slabs`, `record`, `retire`, `head_values`, `FrozenPlan.hand_out_outputs`,
  `STATE.open_measurement`, `values_sha256`, `carved_from`: a step's slab measured, made room for, allocated and
  recorded into, a rejected plan released - the mechanism of the replay's state machine, whose decisions stay the
  caller's.
- `DeviceAllocator.give_back_cached(dev)`: a card's cached free memory (the expandable range's chunks, the pool's
  blocks) back to the driver after its work ends.
- `StepSlab.for_carved`, `DeviceAllocator.register_idle_reclaimer`: a decode step's slab sized in the library; an
  application's idle-memory reclaimer registered through a public call. A recording that cannot read the current
  device now breaks its plan by name instead of recording an action without its card.
- `Arena.slots`: the slot list itself, for a reader pairing it with a snapshot.
- `NBXTensor.device_idx`: the card a tensor's memory is on.
- `NBXTensor.bits()`, `same_bits(other)`, `storage_root()`, `storage_address()` and `shares_storage(other)`: a
  tensor read as the integers of its element width, a bit-for-bit comparison on the device (+0.0 and -0.0 differ, a
  NaN equals itself), the allocation a view reads and whether two tensors view one allocation. The engine's invariant
  state asks them before reusing or keeping a result; they lived in the engine until now.
- `nbxtensor.inspection`: `host_values`, `non_finite`, `value_stats`, `last_position_row` and `digest` - a tensor's
  values read on the host for a diagnostic (a non-finite scan, the record a per-op value dump keeps, the last
  position's row, a digest of the bytes in row-major order). The engine's NaN scan, value dumps and op fingerprints
  call them instead of their own device-to-host copies.
- `memory.memory_pool.break_aliases(tensors, freed)`: before the tensors at `freed` (keys of a list or a dict) are
  freed, every other entry viewing one of their allocations is replaced by its `contiguous()`. The engine's weight
  eviction called its own two copies of it. An entry that is already contiguous is its own `contiguous()` and stays a
  view of that allocation, as in those copies.
- `NBXTensor.saturated(dtype)`: a one-element float32 or float64 tensor holding a finite value beyond a half dtype's
  range comes back as a new tensor (same dtype, shape and card) holding the clamped value (`saturate_scalar`);
  anything else is itself. The engine's `where` wrap called its own copy, which uploaded to the current card.
- `memory.paged_kv.keys_seq_major(q, k, pre_transposed=None)` and `one_head_per_group(t, kv_heads, group)`: the keys
  an attention reads put in the queries' order (the recorded layout first, the shape only without one, the square
  case refused by name), and keys or values repeated for grouped-query attention read back as their own heads. The
  engine's KV interceptor held both.
- `memory.pages.MetalStateFence`: the release fence of the Triton kernels' queue on Metal (`record`, `completed`,
  `drain(pool)`), for the day launches stop waiting for their kernel; not in use today. It was the engine's
  `triton/state_fence.py`, which nothing called.
- `memory.expert_slots.ExpertSlotStore(residency, device_idx, like, in_place=False)`: the device slots of a
  mixture-of-experts component whose experts stay on the host - one arena carved into aligned views, the misses copied
  into their slots on the store's own stream (`acquire`, `prefetch`), the experts of a unified device bound in place,
  and for one decode token the residency kept on the card (`enable_device_decode`, `decode_on_card`: its slot map,
  stamps and clock, the assign and miss-copy kernels' launches). Which expert sits in which slot stays the caller's: a
  `residency` object answering a small written protocol. The engine carried all of this in its own store.
- `memory.expert_slots.HeldExperts(device_idx, layers)`: every expert of whole layers copied once into one arena on
  another device.
- `ops.moe_wrappers.moe_align_block_size(topk_ids_flat, block_size, num_experts, device_idx, pairs=None)`: a routed
  layer's (token, expert) pairs sorted by expert and padded to the kernel's row block, on the device - the launcher of
  the three `ops.moe_align` stages, which the engine carried. `MOE_BLOCK_M` names the block to align by.
- `ops.moe_wrappers.moe_decode_vec_half_pass(...)`: one decode token through a routed layer of half-precision experts
  (the `ops.moe_decode_vec` half kernels' three launches), which the engine carried.
- `ops.moe_multi_device.fused_moe_across_devices(hidden_states, flat_indices, flat_scores, tables, top_k,
  num_experts, n_gate, block_m, act_dev)`: a routed layer whose experts sit on several devices, computed where its
  weights are - one share per device of the layer's pointer tables, summed on the activations' device. The engine
  carried this op, with its device-to-host and card-to-card copies; it now hands over the tables its placement built.

### Changed
- The multi-device routed layer keeps the routing scores on the device.
- The slot store reads the card's clock at the size of the word it reads into, no byte count written in the code.
- `autotune_cache.seed_late(tuner)`, called at a tuner's first launch: a kernel module imported after the process's
  first autotuned launch gets the machine's stored settings too (the certified directory first), once, so every new
  process reuses the settings measured for the modules it imports late.
- **A driver error while a card's expandable pool asks which cards reach it is refused by name.** `memory.vmm.Vmm`
  builds the access grant of its chunks from the driver's answers (`cuDeviceGetCount`, `cuDeviceGet`,
  `cuDeviceCanAccessPeer`); an error in one of those calls raises at once, naming the call, its device and its status. A
  driver that answers "not a peer" gives a grant naming the owning card, as before.

## [0.1.3] - 2026-11-11

### Added
- `NBXTensor.is_same_memory(other)` and `memory_layout()`: whether two tensor objects read the very same elements in
  the same order (one address, device, dtype, shape and strides) - two views of one layout. The engine's replay asks
  it before copying a re-bound weight onto its recorded buffer.
- `PagedTritonKVCache.replay_host_mark()`: the cache's host length, for a replay that mirrors what its recorded run
  moved (the engine's replayed layer-streamed pieces).

### Changed

- **A tensor of a card's expandable pool can be handed to another card.** The pool grows by mapping chunks into one
  virtual range; a mapped chunk is readable from the devices its access grant names, and each chunk is granted to its
  card and to every card that can reach it as a peer, so a tensor of any size living in the range is copied card to
  card. One card: nothing changes.
- **A routed layer whose experts sit on two cards is read at the right experts.**
  `memory.pointer_tables.build_ptr_tables` gives each card a table of the layer's length, each of its experts at its own
  number (0 where another card holds the expert), as the grouped GEMM reads a table at the expert's number in the layer;
  the launch's key, which carries that length, is the layer's. A layer held by one card is unchanged.
- **The library's messages speak of records and graphs.** Seven error texts reworded ("allocation record", "the
  container's graph"). No behaviour changes.

## [0.1.2] - 2026-11-11

### Added
- `backend.capabilities.backend_kernels_read_data_ptr()`: whether a tensor's `data_ptr()` is the address a kernel
  dereferences, stated per backend (CUDA and HIP yes; Metal no - a kernel there reads a pinned wrap's address,
  handed by the launcher; Level Zero no - its kernels load no address from memory). What a launch over a table of
  `data_ptr()` values stands on; a backend without a row is refused by name.

### Changed
- **Apple: an address read through a pinned table is answered from a wrap that covers it.** The Metal driver keeps its
  pinned whole-allocation wraps under their extent (base and size), so a view inside any block of a pool segment - a
  slot of the Triton expert store's arena - resolves to the wrap that holds it, and `pinned_gpu_address` refuses by name
  an address beyond the wrap it resolved. Proven by a test that builds the copying expert store (the one with an arena)
  directly and runs it after nine earlier mixture-of-experts runs in one process. On Apple the engine builds a unified
  device's store, which binds its experts in place, where they lie in the container's files; with the published 0.6.6
  through `neurobrix serve`, on the two plans the mixture-of-experts model that fits a 24 GB Mac takes (resident, and
  streamed layer by layer), all two million pinned addresses observed resolved inside their wrap, and every expert's
  address to an allocation of its own. CUDA and Level Zero have no such wraps.

## [0.1.1] - 2026-11-11

### Added
- **`NBXTensor.from_numpy(arr, dtype=None, device=None)`**: with `device` (an index or `"cuda:N"`) the device is
  selected, then the array placed; a device that names no index (`"cuda"`, `"cpu"`, a negative number) is refused by
  name, never read as device 0.
- **Device files for Intel Gen12 graphics (`xe_lp`) and Wildcat Lake (`wcl`)** (reports welcome): the Level Zero
  driver tries these chips; their extension facts are
  read from the chip's OpenCL ICD, never assumed. Intel's Triton compiler emits the same SPIR-V whatever architecture
  name it is handed (measured off-card with triton-xpu 3.8.0, torch never imported), so a chip it names no
  architecture for can be compiled for; the chip's own driver accepts or refuses.
- **A measure of the `.to(<device>)` calls that move nothing** (`memory/to_device_census.py`, off by default):
  `NBXTensor.to("cuda:N")` answers "already on device" whatever N. With `NBX_TO_DEVICE_CENSUS=<file>` a process
  appends one JSON line at exit - every device-naming call it saw and, by caller, those naming another device than
  the tensor's. No behaviour changes; the count decides whether that contract can refuse or move.

### Changed
- **A prefill chunk reads the positions spilled to host memory through the card**: `memory/paged_kv`'s spilled chunk
  attention hands the spilled K / V back to the card in blocks (`HostSpill.blocks`, at most the card part's own key
  count each, so a block's scores never exceed the chunk's) and runs the same attention with its log-sum-exp on each,
  merged in a fixed order. The host partial (`HostSpill.partial`) stays the decode step's one row: for a chunk's
  32 x 128 query rows over 14 336 positions it cost 85-122 ms a layer on a Xeon Gold 6230 (40 threads), about half of
  each spilled chunk of a 79 931-token turn (2026-11-10).
- **A Level Zero refusal is typed**: `backend.level_zero.IntelDeviceError` (a RuntimeError) carries the call, the
  `ze_result_t` by name and the module's build log, raised by the runtime, the launch driver and a SPIR-V module that
  does not build. An application decides on this type what a refusal means.
- **The Intel launch driver goes through its runtime's contract** (no behaviour change): `backend/level_zero.py` is the only module that knows a Level Zero
  struct, constant or entry point of a module's life - `LevelZeroRuntime.build_module` (answers `ModuleBuilt`: the
  result, the module, the build log; an error is answered, the retry is the driver's decision), `create_kernel`,
  `kernel_properties`, `destroy_kernel`, `destroy_module`, `set_argument`, `set_group_size`, `append_launch`,
  `current_device`. `backend/level_zero_driver.py` imported 14 private names and issued 12 raw `ze*` calls; it now
  imports none and issues none, and holds the one decision that is a driver's (the 256-register rebuild, its two
  constants beside it). `backend/launcher.py` names publicly what a driver in another file uses: `ModuleDriver`,
  `ctypes_slot`. Proven without a card: the exact ze calls of ten load and launch paths, recorded before the move,
  reproduced by it.
- **The library's uploads name their device in the call** (the spilled prefill chunk's blocks, masks and merged result,
  the paged decode's host partial, the MoE residency probe): `NBXTensor.from_numpy(x, device=...)` places each one on
  the device it names, whichever device is current, so a cache whose layers live on two cards gets each upload on its
  own card.
- `NBXTensor.to` reads its positional argument in a named function (`_positional_target`); the method is 40 code
  lines (49), same answers.
- **Reading a device's memory leaves no context on another device**: `DeviceAllocator.free_memory_mb`, `mem_get_info`,
  `device_total_bytes` and the other probes restore a previous device after reading only when the process had selected
  one (`DeviceAllocator.restore_device`), so a process that selected none creates no context on device 0.

## [0.1.0] - 2026-11-10
### Changed
- **Contributions are made under the NeuroBrix Contributor Assignment Agreement** (docs/legal/ of the neurobrix
  repository, an individual and an entity version): signed once by a comment on the first pull request, for every
  NeuroBrix project; the `NeuroBrix CLA` check on every pull request says who has yet to sign. CONTRIBUTING.md explains
  it.
- **The authors' contact address is contact@neurobrix.org** (the package metadata), the project's address being
  neurobrix.org.

### Added
- **A decoding sequence may outgrow the card's KV pages**: past `card_pages`, `PagedTritonKVCache` moves its oldest
  written pages to `memory.host_spill.HostSpill` (float32 in the attention's layout, bounded by a host budget) and keeps
  decoding; each step's attention over the spilled positions is computed on the host
  (`ops.host_decode_partial`) and joins the card's split partials in the same reduce launch - exact, the split-KV
  merge. Qwen3-30B's attention shape on an M4 Pro: 131 072 spilled positions cost 15 ms per layer and step.
  A prompt longer than the card's pages is prefilled chunk by chunk over the card and the host
  (`memory.paged_kv` `chunk_attention`); on a V100 host with 40 threads, 131 072 spilled positions cost 25.8 ms per
  layer and step.
- **An attention returns its rows' log-sum-exp**: `scaled_dot_product_attention_wrapper(return_lse=True)` returns the
  natural-log LSE of each query row (fp32) on every route - math, chunked math, the flash kernels and the decode path -
  so partial attentions over split keys merge exactly.
- **`nbxtensor.ops.token_bitmask`**: a token bitmask applied to a decode step's fp32 logits in place (constrained
  decoding): every token whose bit is clear (bit v % 32 of int32 word v // 32, ceil(vocab / 32) words a row) set to
  -inf before the sampler; the mask on the logits' own device, the element-wise launch's certified tile; a mask of
  another shape or allowing no token refused by name. Torch-free.
- **A KV cache host tier**: `memory.kv_host_tier` (the prefix index of whole pages, the host page pool, the pages a
  sequence holds), `memory.kv_host_pages` (host pages laid out [page][layer][K, V], pinned or pageable; per-layer
  copies, and `offload_gathered` / `restore_scattered`: every layer's page gathered on the device by one kernel per K
  and V, then one copy per page and run of layers - 43 MB in 21 / 8 ms against 184 / 210 ms per layer on a V100), and
  the paged cache's `tier_*` protocol (layout, length, offload, restore in place, resume).
- **`nbxtensor.ops.embedding_pool`**: an embedding model's pooling on the host (`pool_hidden`: mean over the kept
  positions, cls, or each sequence's last kept position whatever the padding side; `l2_normalize`), numpy and
  torch-free; refusals by name.

## [0.0.9] - 2026-11-09

### Fixed
- **`python -m nbxtensor install-metal` installs the macOS 14 Metal wheels and CPython 3.10-3.13**: 0.0.8 carried the
  macOS 15 / CPython 3.12 build only and refused every other Python by name. The table now holds the triton-ext release
  apple-v0.1.0+triton3.8.0-macos14 (Triton 3.8.0 and nbx-triton-apple 0.1.0, macOS 14.0 arm64, CPython 3.10, 3.11,
  3.12 and 3.13, each sha256 read on the downloaded file and equal to the release's SHA256SUMS) beside the macOS 15.0
  build of CPython 3.12. A Python tag may carry one build per minimum macOS: the reference Apple Silicon host installs the newest build its
  macOS satisfies (CPython 3.12 on macOS 15 or later keeps the 15.0 build), and a Mac older than every build is
  refused naming the macOS it needs.
- **The CPU pool runs on macOS 14**: Accelerate before macOS 15 has no `BLASSetThreading`, and 0.0.8 then knew no BLAS
  of the process and raised at the pool's setup, so every Triton run stopped at start on macOS 14. That Accelerate is
  now its own kind (`ACCELERATE_UNCONTROLLED`): its threads are not set (results unchanged; a `parallel_for` piece may
  use Accelerate's own threads beside the pool's), `python -m nbxtensor doctor` names it, and `VECLIB_MAXIMUM_THREADS=1`
  set before Python starts stays the user's choice (nbxtensor never sets it).

## [0.0.8] - 2026-11-09

### Added
- **Integrated GPUs described from the device**: `backend.level_zero.gpu_facts` reads an Intel GPU's integrated flag,
  usable memory and largest single allocation (`maxMemAllocSize`) from Level Zero; `backend.device_files.for_pci_id`
  finds a device file by PCI id; `backend.install_help.pci_display_devices` lists the display controllers on the PCI
  bus. Device files for Meteor Lake, Arrow Lake (H, S) and Panther Lake (H, U), the compile targets Intel's Triton
  knows (derived from the closest architectural profile).
- **Level Zero lists only the GPUs a device file describes**: a GPU no backend drives is no longer usable as device 0.
- **A certification carries one proof per code generator**: `autotune_certified` keeps an entry's (or memory-class
  variant's) `proof` and adds the proofs of the same configuration under other generators in `also_proven`; where the
  stored configuration failed the oracle under a new generator and a sweep chose another, that certification is filed
  in the class's `alternates`. A re-proof under a new generator therefore adds its proof and never un-serves another
  build (macOS 14 and 15 Metal wheels with byte-identical kernels are both served); a re-proof under the same
  generator replaces that generator's proof only. Serving picks the card's memory class, then the certification one
  of whose proofs names the running generator, within that class only. Both fields are additive: a reader that knows
  `proof` alone reads a file as before. New names: `certification_proofs`, `class_certifications`,
  `entry_certifications`, `entry_proofs`, `certification_for_generator`, `class_proven_since`, `reproof_source`,
  `ALSO_PROVEN`, `ALTERNATES`.
- **Paged KV cache and its session bookkeeping**: `nbxtensor.memory.paged_kv.PagedTritonKVCache` (per-layer page
  pools on each layer's card, the block table, append and decode through it, `truncate`, `gather_pages`), moved from
  the engine with an `on_reallocate(uid, generation)` hook in place of its call into the engine's replay plans;
  `chunk_attention`, `chunk_mask` and `require_causal_mask`: a prefill chunk at a cached length attending over the
  cache's keys gathered as whole pages, with an explicit 0/-inf mask.
- **`nbxtensor.memory.pages`** (moved from the engine): the page pool, page tables, reference counts and fenced
  release. Pure bookkeeping, standard library only: importing it loads no triton and no torch, so the engine's
  compiled (torch) cache reads the same tables.
- **`nbxtensor.memory.kv_session`** (moved from the engine): the positions a serving session's cache holds between
  turns, matched by token ids (`KVSession`, `held_ids`, `forgetting_on_failure`), and `chunk_rows`, the rows of each
  prefill chunk.
- **`paged_kv_gather`** (`paged_kv_gather_kernel`): a layer's K or V of every sequence as whole pages, contiguous,
  heads re-expanded to the query heads, widened exactly to the output dtype.
- **`autotune_certified.served_certification`**: the certification served one key on a memory class, read by a planner
  that holds no kernel tuner; `generator=` takes the running generator a caller pricing many keys asked once (on a
  process with no card visible, each ask probes the driver again).
- **`nbxtensor.terminal`, the one terminal rule of a command line built on the library** (`python -m nbxtensor`,
  `neurobrix`): one stderr handler, INFO by default, `-v` the developer lines, `-vv` an error's full stack output too, and
  `NBX_LOG=debug|info|warning|error` from the environment (a name that is no level is refused by name).
- **`backend.install_help.compiler_missing`**: names a machine without the C (or C++) compiler Triton builds a kernel
  with, read from the frame Triton raises in (`triton/runtime/build.py`, `_find_compiler`), never from the text.
- **`backend.install_help.hidden_gpus`** (the GPUs the backend's visibility variable - the table's new `visible_env`,
  `CUDA_VISIBLE_DEVICES` on CUDA, ROCm's three on HIP - hides from this process, against the PCI bus) and
  **`backend.cpu_backend.triton_cpu_installed`**.
- **`io.read_rate.read_seconds`** (how long this storage takes to read so many bytes, measured now) and
  **`memory.replay.first_replay` / `vmm_granularity`** (the chunk probe's first replay made ahead, its cost
  pricing the others).
- **`pointer_tables.TablePins` and `end_call_pins`**: a holder for the pins of per-call pointer tables built for a cache
  of experts that outlives the call. The cache ends them before it lets the pages they cover go, and at its release; a
  table over wraps already held ends its pins at once.

### Changed
- **A kernel served through a generator alias says so in the debug log, not on the terminal**: the line
  appeared once per kernel at default verbosity (6 to 9 lines on a plain run under a macOS 14 wheel); it is a
  developer line (`-v` / `NBX_LOG=debug`), and the plan's explanation still counts the kernels served that way.
- **An out-of-tree backend's certificate identity no longer includes its Python binding**: the CPython extension module
  tagged for one Python (`*.cpython-312-*.so`, `*.cp312-*.pyd`) is built per Python and generates no code, so the Metal wheels for Python
  3.10-3.13 share one identity when their code generator is the same bytes. Proven on 235-236 kernels per wheel set: the
  compiled .ttir, .ttgir, .msl and .metallib are byte-identical. The identity of an installed backend changes once:
  its certificates are re-labelled or re-proven under the new identity (`neurobrix autotune certify --reprove-generator`).
- **The library logs; it does not print**: every line goes through `logging`, one logger per module, and importing it
  installs no handler. Its developer lines are DEBUG; warnings and errors reach a command line's terminal.
- **`python -m nbxtensor doctor` lists the GPUs the process sees**: it listed every display controller on the host's
  PCI bus (four in a container given one); the others are counted as not visible here.
- **`python -m nbxtensor install-metal` downloads nothing when the pinned wheels are already installed**, and says so in
  one line (it re-downloaded 131 MB on every call); pip's own lines only with `NBX_LOG=debug`.
- **Attribution**: author, maintainer and copyright holder Hocine Benkelaya (contact@neurobrix.org); a NOTICE file ships
  beside the LICENSE (supported and funded by Neural Network Holding Ltd, commercial distribution by WizWorks OÜ); the
  README carries the same attribution.

### Fixed
- **No Triton warning at the first compile of `masked_fill`**: a uint8 mask reached `tl.where` as its condition, which
  Triton calls deprecated; the condition is cast to a boolean, the compiled code identical.
- **A mapped mixture-of-experts store no longer keeps every decoded expert resident on Apple GPUs**: a per-call
  table's pins ended at the call (re-wrapping the store's arena at a new address while it could still be read) or not at
  all (the decode path: a wrap left over every expert the store had let go). Held by `TablePins`, they end when the
  store says.

## [0.0.5] - 2026-11-07

### Fixed
- **The library runs on Windows**: weights are read at their offset without `os.preadv` (Windows' `ReadFile` with an
  OVERLAPPED offset), the BLAS's thread control is found beside numpy (`numpy.libs`) instead of through /proc, and the
  GPU libraries are opened by their Windows names (nvcuda.dll, cudart64_12.dll from the runtime wheel's `bin`, nvml.dll,
  amdhip64_6.dll, ze_loader.dll, OpenCL.dll). Written and tested with Windows simulated: the project has no Windows
  machine yet.
- **`python -m nbxtensor doctor` on a Mac without Triton exits 1**: it named the fix and exited 0, so a script could
  not tell that nothing could run yet.
- **The library imports on Windows**: its page size came from `os.sysconf`, which Windows does not have; and the code
  generator's identity now reads a backend's files as `/` paths with its `.pyd` and `.dll` binaries, so the same code
  has the same identity on every system.
- **A certified setting that is not served says why**: where the directory holds a key proven under another code
  generator than the running one, the line named a memory class that matched ("certified for 18 GB, this card is
  18 GB, not served"); it now names both generators and the re-proof command. A setting proven on another memory class
  is still said as such.

## [0.0.4] - 2026-11-07

### Added
- **Triton for the Apple GPU in one command**: `python -m nbxtensor install-metal` installs the Metal wheels of the
  project's fork NeuroBrix/triton-ext (Triton built with triton-ext, and imperatormk's AppleGPU backend as
  `nbx-triton-apple`, triton-lang/triton-ext#126), each by the release URL and sha256 written in the library,
  through pip with `--no-deps --require-hashes --no-index` - never an extra index nor a package name resolved on PyPI. The
  wheels are for Python 3.12 and macOS 15 or later (release apple-v0.1.0+triton3.8.0); it refuses by name off an
  Apple-silicon Mac, on another Python, or below the macOS the wheels are built for. `python -m nbxtensor doctor` on a Mac
  without it says so and names the command; the Metal backend's refusal names it too. On a Mac, nbxtensor depends on
  `pyobjc-framework-Metal`, through which it opens the Metal device; without it the run fell to a CPU profile and was
  refused for triton-cpu, it is now refused by name with its install line.

### Fixed
- **nbxtensor installs on a Mac**: it depended on `triton` on every platform, and PyPI publishes no Triton for macOS, so
  `pip install nbxtensor` - and with it the NeuroBrix engine, even its PyTorch engine on MPS - could not resolve on a
  clean macOS environment. Triton is now a dependency where PyPI has it; on a Mac it is built from source with its Metal
  backend (the README's install), and the library says by name what to build when it is absent.

## [0.0.3] - 2026-11-06

### Fixed
- **The backend is the one whose card is on the machine**: nbxtensor depends on the CUDA runtime wheel on Linux, and a runtime library loads without its card - on an AMD or Intel machine 0.0.2 named the CUDA backend and never tried HIP or Level Zero. Detection now tries only the runtime libraries of the GPU vendors present on the PCI bus (all of them where the bus cannot be read). The CUDA runtime wheel stays a Linux dependency: without an NVIDIA card it is not used.
- **The package summary says where it runs**: wherever Triton runs - NVIDIA, AMD, Intel and Apple GPUs (it still named NVIDIA and Apple only).

## [0.0.2] - 2026-11-06

### Added
- **`backend.launcher.prewarm_compiler()`**: computes Triton's cache key (`triton_key`, the sha256 of libtriton and of Triton's sources, about 1.3 s on a V100 host) in a daemon thread, so a process's first kernel compile no longer waits for it; an application calls it at start, while it loads weights.
- **Intel GPUs through Level Zero** (`backend.level_zero`, `backend.level_zero_driver`; the `xpu` backend, chosen when the system's Level Zero loader reports a GPU): a runtime over Level Zero that serves the allocator (device and page-locked host memory, in-order command lists as streams, timed events), and a launch driver for the SPIR-V kernels Intel's Triton build compiles, with Intel's own argument ABI; the compile target is built without torch or SYCL (Level Zero's counts, the OpenCL ICD's extensions, the device file's architecture name). Proven against stand-ins of libze_loader and the OpenCL ICD.
- **What to install when a GPU is present and unusable** (`backend.install_help`, `python -m nbxtensor doctor`): for every NVIDIA, AMD or Intel GPU on the PCI bus, whether its runtime library and its Triton backend are installed, with the vendor's install commands when one is not; the refusal when no GPU runtime answers carries the same steps instead of a bare error. The README's "Install on AMD / Intel GPUs" section gives them.
- **Device files** for AMD CDNA4 (gfx950), RDNA3 (gfx11xx) and RDNA4 (gfx120x), and Intel Data Center GPU Max (pvc), Arc A-series and Flex (dg2), Arc B-series (bmg) and Lunar Lake (lnl), every value with its source.
- **A HIP launch driver for AMD GPUs** (`backend.launcher.HipDriver`, chosen when the runtime detects HIP): the HIP module API through the HIP runtime library the runtime already loaded, the launch Triton's own AMD launcher performs (hsaco code objects, `hipModuleLaunchKernel`, the kernel's arguments then the scratch pointers, a block of the code object's wavefront times the kernel's warps), one module per device and code object, the argument count read from the code object's own metadata and a list of another length refused, shared memory past the device's per-block maximum refused as Triton's own AMD launcher refuses it, the wavefront read from the code object and the device file (never defaulted), the launcher contract's `compile` surface shared with the CUDA driver, every missing symbol refused by name; page-locked host memory is asked of `hipHostMalloc` with its flags word. Its tests compile real Triton kernels for gfx90a, gfx942, gfx950, gfx1100 and gfx1201 on a machine without an AMD card and launch them through a stand-in HIP library: no AMD card has run it yet.

### Removed
- **Nine environment switches that changed a kernel**: `NBX_MM_MAX_OUTPUT_ELEMS` (the matrix product's output split, fixed by an int32 element offset), `NBX_FLASH_BLOCK_M_VOLTA` (Volta's flash Q tile, 64, the measured floor of correctness), `NBX_CONV3D_EAGER_FREE_BYTES` (when a 3-D convolution frees its buffers early), `NBX_FLASH_NUM_WARPS` and `NBX_FLASH_NUM_STAGES` (the flash kernel's launch, which its device file's flash rows state), `NBX_DGEMV_ADAPT` (the dequantising GEMV's width adaptation, set by `dequant_gemv.min_programs`), `NBX_D128_DETOUR` (the power-of-two head-dim detour, decided by `flash.pow2_head_dim_correct`; `launch_keys.flash_headdim_detour` loses its `enabled` argument), `NBX_DEPTHWISE_DISABLE` (the depthwise convolution route) and `NBX_GC_ON_OOM` (a garbage-collecting retry of a refused allocation, which is raised, never rescued). A value a kernel needs is a fact of its device file or of a certificate, never a host setting.

### Changed
- **A certified file is parsed and validated once, then read from its compiled index** (`ops.certified_index`): the directory stays JSON, the source contributors edit; the first launch after a change validates a file and writes, per memory class, a binary index of the entries that class is served (length-prefixed keys and certifications, a SHA-256 trailer, never a pickle), named by the fingerprint of everything the validation read; later launches read the index and parse a certification only when its key is asked. A corrupt index is refused by name.
- **The launch recorder receives each pointer's extent** (`backend.launcher.set_launch_recorder`: `fn(prepared, grid, params, extents)`): the byte extent of each pointer's tensor that a driver binding by extent is handed, None for a driver that binds by address - a replay can now launch exactly what was launched.
- **The README opens with what the library is and `pip install nbxtensor`**: the 0.0.1 README began its installation with `pip install -e nbxtensor` from the engine's repository, which PyPI showed as the package's description; it now opens with its title, what it does, the install from PyPI (the repository install is below, for contributors), a GPU example its tests run, why the library exists (no PyTorch, any Triton GPU, the V100's tensor cores back in use with their measured gains, planned memory, certified tuning) and the hardware tested and expected, and it links its API and backend references in the NeuroBrix repository, where they live (they were relative links to files the library's repository does not hold). The package's one-line description no longer names a CPU backend, which the library does not have.

### Fixed
- **CDNA3's shared memory per block is 64 KB**, not 160 KB (the device file had CDNA4's figure; Triton 3.8's AMD target features state 64 KB for gfx942): an autotune config needing more is no longer kept for an MI300.

## [0.0.1] - 2026-11-05

The first release of nbxtensor: an inference-first tensor library whose kernels are written in Triton and which never
imports torch. NeuroBrix's Triton engine is its first client: on 2026-11-05 the engine's final gate ran its 49 catalogue
models through the library on four V100 cards (both card classes, every output judged by eye), and the library's tests,
five reference models and an uncertified autotune sweep ran in an environment where torch is not installed, with no
attempt to import it.

**What the library holds**
- **A tensor without torch**: `nbxtensor.Tensor` with its dtype table (`dtypes.yml`: every width, safetensors code and
  key spelling in one place), strides counted in elements, ATen's view rule, broadcasting, Array API type promotion with
  weak Python scalars, seeded random streams, quantized weights (grouped int4 with scales and minima), and DLPack for
  exchange (`__dlpack__`, `from_dlpack`): a torch user writes `torch.from_dlpack(t)` on their side.
- **Triton kernels for the operators of inference graphs**, each declaring its cost (outputs, workspace and scratch with
  their lifetimes, bytes moved, flops) so a planner prices a model before running it: elementwise and comparison ops,
  reductions, softmax, layer, group, RMS and batch norms, matrix products and matrix-vector products (on the V100's
  m8n8k4 matrix unit where certified faster), 1-D, 2-D and 3-D convolutions and transposed convolutions, pooling and
  resampling, rotary embeddings, attention (flash, split decode, paged decode, vector decode), mixture-of-experts (the
  fused GEMM, the one-token band, the routing alignment), FFT, sorting, top-k, gathers and scatters.
- **Memory that is planned**: allocators per device behind one interface (a pool that splits and merges freed blocks; on
  CUDA with virtual memory management an expandable range), a slab planner (`memory.slab`), and the capture and replay
  of a repeated sequence of launches, verified byte-equal (CUDA graphs on NVIDIA).
- **Kernel settings proven once, per device class**: every autotuned kernel is certified per launch key against a
  float64 oracle and served from a store of proven settings; the library sweeps a key it has no setting for at first
  use, and an application may require certified settings only (a missing key is then an error naming it).
- **Every core of the host**: host work over large arrays (weight conversions at load) runs on a thread pool sized to
  the machine's compute cores, with the BLAS held to the same cores.

**Hardware**: NVIDIA (CUDA) and Mac GPUs (Metal through triton-ext), with device files for every NVIDIA architecture
and Mac chip; AMD Instinct (HIP) and Intel GPUs (Level Zero) through their own drivers; there is no CPU kernel backend.

**Named refusals**: a missing fact is an error that names it, never a default - a dtype absent from the table, a
device fact absent from its device file, a strided slice, a signed integer promoted with `uint64`, a Python integer
outside an integer array's range, a pointer Metal declines to bind in place, a per-row bias of more than four rows in
`addmm`, an uncertified key where certified settings are required.

**Known limitations**: inference only (no autograd); slicing has step 1; no array namespace (`__array_namespace__`)
yet; `conv_transpose2d` runs on the FMA kernel only (no matrix-unit path; no catalogue model forms it); on Apple silicon,
two of NeuroBrix's video models do not complete on the M4 Pro yet - mochi-1-preview (the PyTorch engine's memory at its
decoder's temporal stream) and Allegro / Allegro-TI2V on the Triton engine with its replay (a Metal command buffer out of
memory; the fix is in test).

### Added
- **`nbxtensor.memory.slab.first_fit_extent`**: the slab a run needs, the highest offset the slab's own first fit
  reaches over the run's allocations and frees - between its live peak and the sum of its blocks.
- **nbxtensor describes the NVIDIA and AMD devices itself**: `backend/devices/nvidia/` (Volta, Ampere, Hopper) and
  `backend/devices/amd/` (CDNA, CDNA2, CDNA3) hold the facts its kernels read - tiles, shared memory, registers,
  warp size, the matrix unit, the autotune ladders and screen, the attention thresholds - as Apple's did; an
  application's vendor file only adds its own keys beside them (a key in both is refused).
- **The fused mixture-of-experts GEMM runs on the V100's matrix unit** (`fused_moe_m8n8k4_kernel`, `moe_wrappers.invoke_fused_moe_m8n8k4`): the FMA kernel's contract - the alignment's blocks, the expert pointer table, the top-k division, the routed weight - on the m8n8k4 unit at the profile's tiles, the routing aligned at the tile's rows. Its certificate decides per key against the FMA kernel (`fused_moe_unit_tile`); on a V100 the unit measured 2.5-5x faster on every prefill projection timed (DeepSeek-Coder-V2-Lite's 20-token gate 2.49 -> 0.96 ms, Qwen3-30B-A3B's 512-token gate 7.24 -> 1.40 ms).
- **nbxtensor names the device in force publicly**: `nbxtensor.backend.device_files.in_force()`, `for_arch(arch)` and `forget()`, and `nbxtensor.backend.launcher.bind_target(target)` for a derivation that launches nothing; the engine's key census and paged KV cache read them instead of the library's private configuration module.

### Changed
- **The launch recorder receives each pointer's extent** (`backend.launcher.set_launch_recorder`: `fn(prepared, grid, params, extents)`): the byte extent of each pointer's tensor that a driver binding by extent is handed, None for a driver that binds by address - a replay can now launch exactly what was launched.
- **Every device file states the tolerance an integer kernel output is certified at**: `autotune_screen_rtol.int64: 0.0` - met exactly (the MoE alignment's routing tables); the certifier invents no tolerance and refused every alignment key without it.
- **The MoE alignment's three stages take their chunk widths and warps from their certificates**: `moe_align_stage{1,2,3}_kernel` ran per-backend literal widths (128 or the experts' count on CUDA, 32-64 on Metal) at 4 warps; each is now certified per key (the block, the padded expert count, the layer's pairs in the profile's `elements` classes), its candidates pruned to the blocks that fit the profile's `memory.max_shared_memory_per_block`. Every candidate computes the same routing; the choice is speed only.
- **`nbxtensor.memory.pointer_tables.build_ptr_tables` is public**: the expert pointer tables a MoE kernel reads (on Metal captured under a pinned scope), built by the engine's MoE layer and by its certifier alike; it was the private `_build_ptr_tables`.
- **The split decode's reduce takes its warps from its certificate**: `flash_decode_reduce_kernel` ran at a literal 4 warps after both split decodes (vector and paged); it is now certified per key (the splits, the value head dim, the output dtype) through `attention_wrappers.decode_reduce`, and `decode_attn_vec.decode_vec_splits` names the vector decode's split rule for the wrapper, the census and the certifier alike.
- **The paged decode attention takes its position tile and warps from its certificate**: `paged_decode_attention` ran the judged tile (32, `PAGED_DECODE_JUDGED_TILE`, removed) at 4 warps; the tile is now certified per key among the candidates that divide the page, and the call takes no tile argument. A split's positions are whole pages' worth of the largest tile (`PAGED_DECODE_SPLIT_ALIGN`), so every candidate cuts the splits alike. The certificate is keyed by the splits the longest sequence makes (`paged_decode_attn.paged_decode_splits`), the same count a replayed decode step is bucketed by, so a replayed step and the step it is verified against run one configuration.
- **A matrix product the V100's matrix unit can take runs on the unit or on its FMA kernel as its certificate measured**: `mm` and `addmm` took the m8n8k4 unit whenever its smallest tile filled, at the first tile of the profile that fit, a launch the certification never compared with anything. The FMA launch now keeps its autotune key on the unit too; certifying it times every unit tile the profile declares beside the FMA configurations, against the same oracle, and the entry names the unit's tile only when it was faster (a 80 x 4096 x 4096 fp16 product: FMA 0.404 ms, the first tile 0.207, the second 0.191 - the second is served). A run with no certificate keeps the declared unit; a confirmation run refuses the missing key.
- **A 1-D transposed convolution runs as a GEMM and an overlap-add** (`conv_transpose_wrapper`, groups 1, dilation 1, no output padding): `x^T [L, C_in] @ W [C_in, C_out*K]` through `mm` (the length on the rows, which the autotune key classes) - the matrix unit where the hardware profile declares one - then `col2im1d_kernel` gathers each output position's taps. The scatter kernel looped over every input channel and tap per output element; the vocoders' upsamplers ran 20-307x slower on a V100. Same output dtype; the waveform of a chatterbox sentence agrees with the scatter kernel's at 49.5 dB SNR, its transcription exact.
- **The vector decode attention takes its key block and warps from its certificate**: `decode_attn_vec_split_kernel` ran 32 keys a step and 4 warps, read from environment variables (`NBX_DV_BLOCK_N`, `NBX_DV_WARPS`) with those defaults; both are now candidates certified per key (the keys' bucket, the head dims, the GQA group, the bias). The split (256 keys a program, at most 64) stays the kernel's: it defines the partials.
- **A one-token mixture-of-experts layer on half-precision experts takes its tiles from its certificate**: the gateup, the down projection's partials and their sum (`moe_decode_vec`) ran a hand table (32 x 128, 4 warps; 256 / 2 warps for the sum); each is now certified per key over the ladder the table was measured from (Qwen3-30B-A3B's 2048 x 768 experts on a V100: gateup 16 x 64, down 16 x 256, sum 1024).
- **The fused mixture-of-experts GEMM takes its tile from its certificate**: `fused_moe_kernel`'s column and reduction tiles, warps and stages were literals (64 x 32, 4 warps, 2 stages, `moe_wrappers._MOE_BN/_MOE_BK`); they are now candidates the certification measures per key - the GEMM's dims, the valid (token, expert) pairs' bucket and the layer's experts (`launch_keys.fused_moe_launches`). The row block stays the routing alignment's. A 512-token Qwen3-30B-A3B prefill's gate projection takes 128 columns.
- **A 1-D transposed convolution runs as a GEMM and an overlap-add** (`conv_transpose_wrapper`, groups 1, dilation 1, no output padding): `W^T [C_out*K, C_in] @ x` through `mm` - the matrix unit where the hardware profile declares one - then `col2im1d_kernel` gathers each output position's taps. The scatter kernel looped over every input channel and tap per output element; the vocoders' upsamplers ran 20-307x slower on a V100. Same output dtype; the waveform of a chatterbox sentence agrees with the scatter kernel's at 49.5 dB SNR, its transcription exact.
- **Depthwise convolutions read their input coalesced**: the depthwise kernel's tile put the channels on its fastest axis, H*W elements apart in memory, so no load coalesced; it now computes a (channels x rows x columns) output tile with the width fastest. On a V100: SANA-Video's 11200-channel 3x3 4.5-8 times faster (2.63 -> 0.33 ms, at or past torch's 0.38 ms), the vocoders' one-row depthwise 1.6-2.4 times faster (orpheus-3b's first audio 3.68 -> 1.85 s); every depthwise key re-certified on both memory classes.
- **An fp32 1 x 1 convolution runs on the V100's matrix unit**: the convolution's implicit GEMM carries fp32 operands as hi + lo through three MMAs (as the GEMM already did), but only where the hardware profile declares a measured row for the kernel window and the tile fills - on a V100 the 1 x 1 window (1.26-1.95 times faster on the video VAEs' shapes); a 3 x 3 measured slower than the FMA path at every tile and keeps it. The census forms no autotune key where the unit runs.
- **The matrix product and the linear layer declare what they allocate** (`nbxtensor.ops.linalg_wrappers.mm_cost` / `addmm_cost`, beside `bmm_cost`): the casts, the decode rows' GEMV and the weight copy a row-major weight costs there, the bias made contiguous, the output at its store dtype, an epilogue's output; each equal to the allocator's measured peak on the device, over the dtypes, the decode and tiled row counts, both weight layouts and the bias forms.

### Fixed
- **nbxtensor finds the NVIDIA card on a machine that has only the driver**: its CUDA backend opens the CUDA runtime library (`libcudart.so.12`), which the driver does not ship; on a clean Linux machine no GPU runtime was found and the card was read as a CPU. nbxtensor now depends on `nvidia-cuda-runtime-cu12` on Linux.
- **The README's examples run in their own interpreter**: the suite ran them in its own process, and the settings
  example's `set_store(None)` reset the certified store every later test of that process read (a test of the live
  directory found it empty in the suite and green alone).
- **The Metal runtime no longer invents its dispatch limits**: the command buffers a queue may hold in flight and the
  dispatches one buffer may carry fell back to 32 and 512 written in the runtime when the device file did not state them;
  they are read from the device file, and a missing one is refused by name.
- **The half-precision MoE decode band no longer tries configs past the device's shared memory**: `moe_gateup_vec_half_kernel` and `moe_down_split_vec_half_kernel` prune their tiles to the [BLOCK_K, BLOCK_N] fp32 blocks `memory.max_shared_memory_per_block` holds before any compile (on Apple's 32 KB a 256 x 64 block aborted the Metal emitter); the door is `_configs.fits_shared_memory`.
- **The library alone autotunes on NVIDIA**: without an application's hardware profile, a kernel's device facts
  (`memory.max_registers_per_block` and the like) were read through the profile and found absent, so a reduction or
  a softmax without a certified configuration was refused; they are now read from the device file of the card the
  launch targets. The backend conformance suite passes on CUDA with nbxtensor alone.
- **A request larger than a card's whole expandable range is refused as the out-of-memory it is**: on a device whose
  large blocks grow in an expandable (VMM) range, such a request raised a plain error without its figures; it now
  raises `DeviceOOMError` with the requested, live, pool-cached and driver-free bytes, as the driver path does, so a
  caller that reshapes the work on a refusal catches it.
- **A certified entry naming parameters its kernel lacks is no longer served**: the directory's check compared a
  key's arity and dtype with the kernel, never the configuration's parameter names, so the depthwise convolution's
  entries from its former tile (`BLOCK_HW`, `BLOCK_C`) were served to the new one (`BC`, `TH`, `TW`). Such a file is now
  refused by name; the Apple and V100 depthwise entries were certified again in the new space (1aa40649, f78b9c4b).
- **A certified-only launch whose key cannot be formed is refused by name**: the key builder raising left the key empty, which skipped the certified lookup and let Triton's autotuner sweep inside a run promised to serve the certified directory only; it is now a `KeyNotCertified` naming the kernel and the exception.
- **The Triton allocator's expandable range maps in chunks the engine measures on a real run, and a refusal remaps the
  memory it takes back**: the chunk was measured per mapping call (2 MiB on a V100), and a refusal released the chunks
  it reclaimed and created them again - SANA-Video_2B_720p on a V100-16GB mapped 89 GB over a run and was 33-44 % slower
  than without the range. The first launch now replays a real run's allocation record, which the library carries, with
  the range off and at each candidate chunk, and keeps the smallest within the off replay's noise (32 MiB on the V100
  16 GB, 64 MiB on the 32 GB); a reclaim maps its chunks again where they are needed. SANA-Video 16g runs at the off figure, and on
  a 32 GB card the range holds 8 GB less at its peak.
- **The Triton allocator's large class grows in an expandable range on a CUDA device with virtual memory management**: one reserved address range per device, physical chunks mapped into it as the pool grows, and at a refusal one synchronisation, then every mapped chunk lying whole inside a free block unmapped and mapped again where the request needs it - a free remainder beside a live tensor no longer pins its pages (Wan2.1-I2V triton on a V100-16GB was refused a 731 MB attention product with 1.1 GB of 48 MB remainders pinned in driver segments). The method of PyTorch's `expandable_segments`; the chunk is a measured fact of the generated profile (`vmm_chunk_bytes`: the smallest multiple of the granularity whose map costs no more than an ordinary allocation, 2 MiB on V100), refused by name when absent; a device without VMM keeps its driver segments. The small class and the weight arenas are unchanged; `memory.pool.simulate` replays the same rules.
- **A refused small allocation is retried at the size of the segment the pool records**: a small request grows the device by a 2 MiB segment the pool then carves later small blocks from, but the retries after a refusal (the pool's flush, the idle slabs' release, the opt-in collection) asked the driver for the request's bytes - a 1 KiB driver allocation the pool treated as 2 MiB. Found while reading the allocator for the expandable segments (2026-11-02), on the path a full card takes; a test pins it.
- **The Triton allocator's pool no longer lets a scalar pin a multi-gigabyte block**: a request took "the smallest free block that holds it" in one class, so a 17 KB scalar carved a freed 2.5 GB block and pinned its remainder alive, a 632 MB request the next - Allegro triton on a V100-16GB (gate of 2026-11-01) was refused a 2.5 GB gelu output with 4.4 GB of free blocks in pinned segments (Allegro-TI2V, CogVideoX-5b-I2V, Wan2.1/2.2-I2V, MiniCPM-o the same). The pool now has two size classes (a request of at most 1 MiB is carved from 2 MiB small segments, torch's caching allocator's kSmallSize / kSmallBuffer) and the half rule (a large block is split only when what is left is at most the request); its wholly free segments stay parked across a growth and return to the driver at a refusal, as before 164e89dc, whose flush before every growth - which emptied the small free segments the scalars then carved large blocks for - is withdrawn. The real run's allocation record replayed through the pool's own rules (`memory.pool.simulate`, M3's replay) completes with the least held of every pooled rule tried, on Allegro 16g, mochi-1-preview 32g and Kokoro alike.
- **nbxtensor's `addmm` refuses a per-row bias `[M, N]` above four rows instead of computing it wrong**: its kernel adds one bias row to every output row, so such a bias was applied with its first row only. It is now refused by name (a bias `[N]` or `[1, N]`, which every catalogue model uses, is unchanged; a per-row bias at up to four rows is still served).

### Removed
- **`decode_attn_vec_grouped_kernel` and the environment switches of the vector decode** (`NBX_DV_GROUPED`, `NBX_DV_SEG`, `NBX_DV_BLOCK_N`, `NBX_DV_WARPS`): the grouped variant ran only behind its switch.
- **`flash_decode_split_kernel` and its route**: armed only by an environment switch (`NBX_FLASH_DECODE`, with `NBX_FD_BLOCK_N` and `NBX_FD_SEG`) and measured slower than the vector decode kernels; `flash_decode.py` keeps the fixed-order reduce they share.
- **`conv1d_forward_kernel`**: launched by no route (a 1-D convolution runs through `conv2d`).

[Unreleased]: https://github.com/NeuroBrix/nbxtensor/compare/v0.1.4...HEAD
[0.1.4]: https://github.com/NeuroBrix/nbxtensor/compare/v0.1.3...v0.1.4
[0.1.3]: https://github.com/NeuroBrix/nbxtensor/compare/v0.1.2...v0.1.3
[0.1.2]: https://github.com/NeuroBrix/nbxtensor/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/NeuroBrix/nbxtensor/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/NeuroBrix/nbxtensor/compare/v0.0.9...v0.1.0
[0.0.8]: https://github.com/NeuroBrix/nbxtensor/compare/v0.0.5...v0.0.8
[0.0.5]: https://github.com/NeuroBrix/nbxtensor/compare/v0.0.4...v0.0.5
[0.0.4]: https://github.com/NeuroBrix/nbxtensor/compare/v0.0.3...v0.0.4
[0.0.3]: https://github.com/NeuroBrix/nbxtensor/compare/v0.0.2...v0.0.3
[0.0.2]: https://github.com/NeuroBrix/nbxtensor/compare/v0.0.1...v0.0.2
[0.0.1]: https://github.com/NeuroBrix/nbxtensor/releases/tag/v0.0.1
