# 64 — Turn off TF32 on the CUDA provider

**Status:** TODO
**Phase:** 1 — Restoration engine
**Depends on:** 63
**SRS:** §6, §12
**Stack:** §C
**Assigned to:** Agent
**Started:** —
**Outcome:** —

## Goal

Make a GPU restore match the CPU restore and the golden within SRS §12.1 on every NVIDIA GPU, including GPUs with TF32 tensor cores.

## Evidence

- The engine registers the CUDA execution provider with no options: `ort::ep::CUDA::default().build().error_on_failure()` (`crates/melomae-core/src/inference/onnx.rs:85`). ONNX Runtime then uses its own defaults.
- The ONNX Runtime CUDA execution provider page (<https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html>, read on 2026-12-20) gives `use_tf32` "Default value: 1". It says that TF32 rounds float32 inputs to 10 bits of mantissa. It also gives `cudnn_conv_algo_search` the default `EXHAUSTIVE`.
- The `ort` 2.0.0-rc.15 doc comment for `with_tf32` says that the option is disabled by default (`ort-2.0.0-rc.15/src/ep/cuda.rs:252`). That statement is wrong for ONNX Runtime 1.31.1, because `CUDA::default()` sets no option and the runtime default is on.
- Measured on 2026-12-20 on an NVIDIA GeForce RTX 5050 Laptop GPU (compute capability 12.0, driver 617.71), at base `3827c67`, with `python tools/fetch_cuda.py` installed:
  - `cargo test -p melomae-core --test inference_gpu gpu_restore_matches` failed in `pnpm verify` and again when run alone. Both runs gave `GPU vs CPU channel 0: max abs 2.631911e-1, RMSE 1.712537e-2, limits 1e-3 and 1e-4`.
  - The same test with `.with_tf32(false)` added at `onnx.rs:85` passed. GPU vs CPU: max abs 6.935745e-5 and 4.011020e-5, RMSE 4.326720e-6 and 3.488743e-6. GPU vs golden: max abs 3.365576e-4 and 3.070235e-4, RMSE 2.233395e-5 and 1.877611e-5.
- Task 63 recorded a pass of the same test on the owner's earlier machine. The record does not name that GPU.
- Because of this failure, `pnpm verify` cannot pass on this machine, so task 31 cannot finish here.

## Scope

1. Register the CUDA execution provider with TF32 turned off (`with_tf32(false)`) at `onnx.rs:85`. Keep `error_on_failure` and every other option unchanged.
2. Write the reason beside the call. Cite the ONNX Runtime default and the wrong `ort` doc comment.
3. Add one line to `docs/melomae-stack.md` §C: the CUDA provider runs with TF32 off, so that a GPU restore stays within SRS §12.1.
4. Measure the GPU real-time factor of the release CLI on the 6 s fixture, with TF32 on and with TF32 off. Record both numbers with their logs in `Outcome`.

## Out of scope

- `cudnn_conv_algo_search`. The parity test passed with the default `EXHAUSTIVE` once TF32 was off.
- A move to CUDA 13 (task 63 owner decision 3)
- A reduced-precision model (B-004)
- The full GPU speed record (task 54)

## Test-first plan

1. Run `cargo test -p melomae-core --test inference_gpu gpu_restore_matches -- --nocapture` on a GPU with TF32 tensor cores. It fails, because the GPU output differs from the CPU output by more than 1e-3. Record the printed line.
2. Make the change. Run the same test. It passes within SRS §12.1.

On a GPU without TF32 tensor cores (before Ampere), this test passes with or without the change. Run the red step on a TF32-capable GPU only.

## Acceptance criteria

- [ ] The GPU parity test fails first on a TF32-capable GPU, and passes after the change.
- [ ] `Outcome` records the GPU real-time factor with TF32 on and off, each with its log.
- [ ] `pnpm verify` passes on the RTX 5050 machine.

## Verify

```powershell
cargo test -p melomae-core --test inference_gpu -- --nocapture
pnpm verify
```

## Most likely wrong

The claim that every Ampere or newer GPU fails without this change. It was measured on one Blackwell GPU only.
