# M4 numerical investigation

These are offline experiments on the pinned Qwen2.5 32B Q4_K_M artifact. All block, row and channel indices start at zero. A cut of 27 means blocks 0 through 26 have completed. The [capacity exclusions](m4-capacity.md) and frozen limits still apply. No diagnostic changes a serving kernel, placement policy or acceptance test.

## Where the Vulkan prefix diverges

The CPU and RX 9070 XT Vulkan runs used the same local model and 39 prompt IDs. Tracing left the returned prefix exactly unchanged on both devices. The embedding at row 1 matched, and the maximum difference after the first attention normalization over all prompt rows was 4.77e-7. The first query projection on row 1 already differed by 0.01085 when fed **identical CPU-normalized inputs**. This reproduces drift locally without transport or splitting between machines.

The isolated projection reads the original GGUF bytes and invokes GGML with all 39 rows, then separately with the selected row alone. For comparison it decodes the quantized weights to FP32, sums products in FP64 and rounds once to FP32. This measures arithmetic on the stored model. It cannot recover the unquantized model. The CPU projection agrees with an explicit GGML Q8_K activation conversion and vector dot to within 1e-6 on the first query. Its peak distance from the double calculation is 0.00883. Default Vulkan differs from double by 0.00507 there. Each backend introduces its own approximation.

| Location | Observation |
| --- | --- |
| Block 2 | Peak per-row relative L2 first exceeds 0.038, reaching 0.161 |
| Block 3 | Maximum absolute difference first exceeds 1.45, reaching 1.521 |
| Block 5, row 1 | Residual difference rises from 0.433 to 162.597 |
| Block 26 | Maximum absolute difference reaches 178.471 |

These comparisons use the frozen boundary limits as landmarks. Intermediate blocks are diagnostic samples. Their peak relative and absolute differences can occur on different rows.

### Block 5

The largest contribution appears in the gated feed-forward path. With the CPU input held fixed, up-projection channel 10445 gives 157.758 on CPU, 156.000 on Vulkan and 157.752 in the double calculation. Requesting FP32 accumulation on that Vulkan multiplication yields 157.742. The maximum error against double falls from 1.7523 to 0.01073. The single-row dispatch also differs from the prompt batch, so changing batch shape is a separate experiment.

With each device using its own inputs, the SwiGLU product differs by 134.56 at that channel. Down-projection channel 3094 differs by 162.208. Feeding the CPU SwiGLU tensor to both down projections reduces that channel's difference to 0.251. The large downstream difference is primarily propagated from the input. The reference residual itself peaks near 14731 at that row.

| Vulkan setting disabled in a fresh process | Block 5 from identical CPU block 4 output | Blocks 0–5 cumulative |
| --- | ---: | ---: |
| None | 240.928 | 162.597 |
| F16 | 1.858 | 88.959 |
| COOPMAT | 27.968 | 69.453 |
| INTEGER_DOT_PRODUCT, FUSION or MMVQ individually | 240.928 | 162.597 |

Precision and kernel selection matter. Disabling F16 changes multiple kernels. The isolated accumulation request supplies a narrower intervention. Neither experiment establishes a qualifying end-to-end fix.

## Middle spans

The first 19 blocks run on CPU in three chunks. Blocks 19 through 26 then run individually on CPU. Each stage retains its own KV for the prompt and 40 subsequent calls, using the fixture targets and held-out tokens as inputs. All seven available CPU cuts through 27 matched the desktop binary oracle exactly on all 41 calls. Replaying the GPU head from cut 27 reproduced every logit exactly.

For each start from 19 through 26, the diagnostic compares one isolated GPU block and a contiguous GPU span ending at cut 27, each starting from identical CPU outputs. It then evaluates three inputs to a freshly reset Vulkan head. These use the span's outputs on all calls, on the prompt only or on subsequent calls only. The other inputs come from CPU. The interventions occur at cut 27, so later GPU outputs can still carry effects from the span's prompt KV.

| Vulkan span | Peak boundary | All calls trajectory | Prompt only | Subsequent only |
| --- | ---: | ---: | ---: | ---: |
| [19, 27) | 1.494 | 0.000667 | 0.001144 | 0.000409 |
| [22, 27) | 1.799 | 0.000154 | 0.001582 | 0.000740 |
| [24, 27) | 0.428 | 0.000472 | 0.002252 | 0.001536 |
| [26, 27) | 0.277 | 0.000206 | 0.000473 | 0.003702 |

The trajectory metric is the absolute mean signed change in negative log likelihood over 32 targets. The interventions need not add linearly. Every tested Vulkan middle span exceeded the 1.45 boundary limit or the 0.00018 trajectory limit. A small residual error alone cannot predict acceptance. These desktop measurements do not establish the CUDA arithmetic path.


### Isolated late projections

Block 23 produces the largest isolated prompt error among these eight blocks, 1.508 at row 1, channel 4675. The peak difference before its FFN is 0.108. At that channel the down projection gives 39.760 on CPU and 38.219 on Vulkan with their own inputs. With identical CPU SwiGLU inputs Vulkan gives 38.803, leaving a direct kernel difference of 0.957. Asking for FP32 accumulation gives 39.779 against 39.786 in double. Both upstream differences and local projection arithmetic contribute here.

Block 26 peaks at row 0, channel 3388. The down projection gives -19.283 on CPU and -19.089 on Vulkan with identical inputs. FP32 accumulation yields -19.216 against -19.228 in double. The projection samples alone cannot attribute the trajectory change to a particular channel.

## Reproduction

From an existing M4 checkout with its configured build and local capacity model, run the applicable command in Windows PowerShell.

```powershell
# Desktop with private/capacity/reference.bin
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/kernel-drift.ps1 -Role desktop -Sweep
python benchmarks/m4-drift/report.py private/capacity

# Laptop, standalone
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/kernel-drift.ps1
```

The launcher checks the model digest, rebuilds the binaries and writes numeric summaries under `private/capacity`. No pairing or new model download is needed. Desktop tracing covers 27 blocks. Laptop tracing covers six to fit in VRAM. Both run the eight isolated and cumulative middle comparisons with locally reconstructed CPU activations. Only the desktop checks the binary oracle and scores the shared Vulkan head. Laptop CPU arithmetic may differ from the desktop. A CUDA FP32 request can also select the same kernel as the default. Check actual values before drawing conclusions.

The [compact report](../benchmarks/m4-drift/desktop.json) includes selected signals, layer maxima, kernel controls and scores. Run `python benchmarks/m4-drift/report.py` without arguments to check the recorded results without loading the model.
