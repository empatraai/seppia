# Looped Qwen4 (recurrent depth)

A looped checkpoint keeps the Qwen4 base weights untouched and adds a small adapter that
re-runs the core layers `T` times. seppia loads the adapter with `--loop DIR` and overrides
the pass count with `--loop-passes N`.

## Adapter

`load_loop` reads the JSON metadata and the safetensors weights from the directory.

| Key | Meaning |
| --- | --- |
| `num_passes` | trained depth (`T`) |
| `core_start`, `core_end` | layer range that repeats |
| `mixer_layers` | layers with a cross-pass mixer |
| `mixer_source` | `core_exit`: `m_prev` is the previous pass exit |
| `s_hat_mode` | `rms_match` |
| `delta_rms_match` | scale the entry and mixer deltas to the reference RMS |

Tensors: `workspace_entry.{norm_a,norm_s}.weight`, `entry_a_t [in_dim, rank]`,
`entry_b_t [rank, stream]`, per-pass `gs_tanh`, `gm`, per-layer `mixer.<L>.{norm.weight, mix_a_t, mix_b_t}`
and per-pass `gamma`, `one_plus_dkappa`.

`gs_tanh` and `one_plus_dkappa` are stored pre-folded: apply them directly, never through
another `tanh`. `gm` and `gamma` are raw.

## Visit plan

`loop_visits` emits layers `[0, core_start)`, then `T` passes over `[core_start, core_end)`,
then `[core_end, num_layers)`. The first visit of a layer carries `first_visit`; it is the
visit that records recurrent snapshots for speculative rollback, and the pass wrap clears
the cached hyper-connection norm because the next layer is `core_start`, not `core_end`.

## Speculative decoding

The core layers of a looped model are stateful: pass `p` of token `i` reads the KV and the
GDN state written by pass `p-1` of the same token. A batched verification forward processes
rows pass-major (all rows at pass 0, then all rows at pass 1), so row `i` sees the pass-0
state of the drafted rows before it, while sequential decoding sees their final pass. The
greedy streams are therefore not identical, and seppia falls back to plain decoding for
looped models.

`SEPPIA_LOOP_SPEC=1` enables the batched path for experiments. Drafts are then verifiable
but the output is not guaranteed to match sequential greedy decoding.
## Verification

RTX 4090, `UD-IQ4_XS`, `kv=seal2`, 32K context, greedy, 600 generated tokens:

| Run | Result |
| --- | --- |
| T=1 against the same binary without `--loop` | identical content and reasoning on two prompts |
| T=2 | 156.6 tok/s |
| T=3 | 122.9 tok/s (theory for 72 layer-equivalents: ~120) |
| T=3, needle at 30,851 tokens | returns the passcode, prefill 10.1 s |
| T=3, 1M context with vision | loads in 7.6 s, 25.06 GiB VRAM, answers correctly |

`test_kernels_qwen4_loop` (l0) checks the CUDA entry/mixer hooks against the host math on
random rows and the zero-gate identity.
