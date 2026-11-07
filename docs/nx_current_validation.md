# Current Nx validation and ExPhil workloads

**AI-generated.** Implementation, experiments and interpretation by Astra.

This work updates Edifice's opt-in upstream profile, checks controller sampling,
and makes compilation, completed execution and compiled memory distinguishable.
The published-package defaults remain supported. No checkpoint prototype is used.

## Dependency choice

The candidate is Nx/EXLA `ebe2b9fad5e4eba64004342ebf78607e057ffab8`
(October 26). It includes unrolled Threefry, gradient fixes and container blocks.
The November 6 successor updates Fine to 0.2; ExPhil's Pythonx requires Fine 0.1.
We therefore use the preceding revision rather than override that requirement.
ExPhil also needs `complex ~> 1.0` for the upstream configuration.

Use `EDIFICE_UPSTREAM_NX=1 mix deps.get`. Changing profiles rewrites the local
lockfile; the committed default lockfile remains the published-package profile.
In ExPhil, also set `EDIFICE_LOCAL_NX=0` and point `EDIFICE_PATH` to this checkout.
Its devenv otherwise selects the local Nx fork.

The local CUDA setup required an existing newer NCCL library ahead of the
shell's NCCL on `LD_LIBRARY_PATH`. Without it XLA reported an unresolved
`ncclCommQueryProperties`. Native builds and benchmarks used isolated worktrees;
no training processes were running. Browser GPU use remained present.

## Sampling decision

The upstream RNG now unrolls the same fixed-round calculation that motivated
`Edifice.Utils.SamplingRandom`. The exact-stream tests compare values and the
next key, including odd shapes and chained draws. The ExPhil comparison checks
seeded complete-controller priming streams and ordinary/reset/resync/windowed
latency in fresh VMs, reversing implementation order on its second round.

The helper stays in place: Edifice's default published Nx 1.0 dependency lacks
this optimization. Removing it globally would undo the inference improvement
for those consumers. Once the optimized Nx is a supported published baseline,
these measurements and parity tests provide a removal path without a new flag.
The benchmark's historical `rolled` label now means upstream Nx, which is itself
unrolled on the candidate; it does not describe the candidate's implementation.

## Profiling API

`Edifice.Profile.measure(fun, args, opts)` compiles with caching disabled, then
measures warm calls. It waits for each output tensor by reading at most one
value. These times include dispatch and those small transfers. Place arguments
on the desired backend first to exclude input transfers.

A `:validate` function can check one result before warmup, outside the timers.
Results include compilation time, p50/p95, all warm samples, and optional EXLA
compiled memory and cost estimates. Inspection recompiles the same function
separately, outside the timers. It does not equate compiler estimates with
allocator reservation or whole-process peak GPU usage. Older EXLA returns nil
inspection fields; EXLA remains optional.

`Profile.run/2` passes architecture options to the builder. Its forward mode now
measures actual compilation rather than timing `Axon.build`. Its new
`:forward_backward` mode uses a weighted synthetic loss to exercise gradients.
Step mode advances carried state, synchronizes each result, and reports state
initialization separately from step compilation. Compiler options such as the
client are honored in both paths.

```elixir
Edifice.Profile.run(:mamba2_full,
  mode: :forward_backward,
  embed_dim: 264, hidden_size: 512, num_layers: 2,
  state_size: 16, seq_len: 160, batch_size: 128,
  compiler: EXLA, compiler_options: [client: :cuda],
  warmup: 3, iterations: 10
)
```

## Context experiment

Run from this checkout's devenv after compiling the upstream profile:

```sh
EDIFICE_UPSTREAM_NX=1 MIX_ENV=test mix compile
EDIFICE_UPSTREAM_NX=1 MIX_ENV=test mix run bench/mamba2_context_sweep.exs /tmp/mamba2-context
```

Each case runs in a fresh VM. The fixed configuration is two layers, width 512,
state size 16, f32 and 264 input features, derived from the November 5 ExPhil
experiment. Compare batch 128 at lengths 80/160/320; then batch 64 and chunk
sizes 16/64 at length 160. Other settings stay fixed. The default chunk is 32.
The runner refuses another GPU compute job and rejects detected contention.
Every measured output and gradient is checked for finite values outside timers.

These are synthetic backbone forward/gradient and one-frame measurements.
They exclude learned input embeddings, controller heads, optimizer state,
data loading, and gameplay. Memory headroom in this experiment alone does not
establish that a full training configuration fits. Learning quality must be
compared with held-out data and deployment-condition gameplay separately.





## Measured context costs

RTX 5090, XLA 0.11, selected upstream revision, Edifice's OTP 27 runtime.
Each row is a separate VM, with three warmups and ten timed forward/gradient
calls (100 step calls). All forward outputs, gradients and recurrent-step
outputs were finite. No competing GPU compute job was detected. Browser GPU
activity remained present. These are single-run measurements, not confidence
intervals. Raw samples and compiler estimates are in
`bench/results/nx_current_2026-11-06/`.

| Batch | Frames | Chunk | Forward p50 ms | Forward + gradient p50 / p95 ms | Temporary buffers GiB |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 80 | 32 | 2.733 | 12.157 / 12.919 | 1.215 |
| 128 | 160 | 32 | 5.509 | 22.717 / 22.986 | 2.212 |
| 128 | 320 | 32 | 11.546 | 39.996 / 40.501 | 4.415 |
| 64 | 160 | 32 | 2.562 | 12.729 / 13.019 | 1.163 |
| 128 | 160 | 16 | 5.707 | 21.978 / 22.624 | 2.195 |
| 128 | 160 | 64 | 5.552 | 21.118 / 21.526 | 2.458 |

Temporary buffers exclude arguments, outputs, model/optimizer storage outside
the executable and runtime allocations. The inspected executable is compiled
separately from the timed callable, so these are estimates for the same
calculation, not an allocation trace of those exact timed calls.

The one-frame backbone p50 was 0.255–0.302 ms. These are not complete controller
latencies or measurements of history replay after rollback/resync.

**Next experiment:** canonical Mamba-2/state 16, window 160, batch 128, chunk 32,
against a freshly trained window-80 control on the same broader replay corpus.
Keep the optimizer, seed set, held-out games and training budgets fixed; report
both equal-update and equal-time results. The longer model sees more history
per example, so equal updates do not mean equal compute. Compare at deployment
delay and include full-controller resync latency before promoting either model.
This experiment was selected, not launched; no policy was promoted.

Length 160 nearly doubles the measured backbone cost while staying well within
the device's capacity in this isolated workload. Length 320 also fits, but costs
more without learning evidence yet. Batch 64 is a fallback if the full training
pipeline needs more headroom; it changes the optimization experiment unless
its effective batch is handled explicitly. Chunk 64 was about 7% faster for the
backward workload here but used about 11% more temporary memory. One run is not
enough reason to change the default chunk size.

## Validation record

The compatible upstream build passed 55 Edifice tests and two properties,
including the existing Mamba/reference-gradient/stateful cases and the new
profiler cases. Nine downstream sampling/stateful tests and two complete CUDA
optimizer updates also passed in the initial compatibility check. Final checks
use a candidate build compiled separately under ExPhil's own runtime.

Sampling exact-value/key tests passed, and all eight paired controller priming
streams matched in the exploratory 16-run comparison. That comparison used the
November 6 native build before the dependency conflict was discovered; its Nx
Elixir code is identical to the selected revision. Full provenance and timing
variation are recorded in ExPhil's `docs/research/NX_CURRENT_VALIDATION.md`.

**AI-generated poem**

> Count the work and wait its end;
> let measured limits guide what we extend.

Final downstream checks used the candidate rebuilt with ExPhil's OTP 28:
both CUDA optimizer updates passed, and all nine CUDA sampling/stateful cases
passed with `precision: :highest`. Default matrix precision failed one
Mamba-2 sequence/step comparison; the tolerance was not widened. The profiler's
seven non-EXLA cases also passed with EXLA removed from the VM's code path.

The final targeted CUDA run passed all 22 Mamba-2/profiler tests. Compilation
with warnings as errors, changed-file formatting and diff checks passed.
The optional component-only benchmark now also honors `BENCH_CHUNK`; the
recorded sweep did not enable component-only measurements.
