# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [unreleased]

### Changed

- The `check_program` example uses ωB97X-D3BJ/def2-SVP instead of HF/STO-3G.
- The docs are built with [afh-docs](https://github.com/atomsforhumanity/afh-docs), AFH's shared setup on Zensical, and are versioned: [qccompute.docs.afh.org](https://qccompute.docs.afh.org/) redirects to `latest/` (the newest release), each minor release has its own copy (`X.Y/`) and `next/` follows the `next` branch, with a version selector. Every site publishes `llms.txt`, `llms-full.txt` and a Markdown copy of each page for agents. Links to the old unversioned pages redirect to `latest/`.
- The `qccodec` extra requires qccodec 0.22.0.

## [0.23.0] - 2026-11-19

The final release of the 0.23.0 alphas and release candidate: their entries below make up its changes since 0.22. Since 0.23.0rc1:

### Changed

- Requires qcdata 0.24.0 or later; the README and docs install the final releases and link to the stable docs.

### Fixed

- A calculation whose input names subprograms gets its caller's whole count when it sets no `threads`, even when its plan asks for GPUs for those subprograms. Before, it got 1 thread, as a calculation running on the GPU does, and its children's `threads` keywords were lowered to 1 without a word.
- A `threads` keyword above the caller's count is lowered to the count with a `RuntimeWarning` that says where the count comes from. The [Threads](https://qccompute.docs.afh.org/threads/) page now says that `OMP_NUM_THREADS` caps top-level keywords too, and how to keep NumPy on one thread without capping calculations.

## [0.23.0rc1] - 2026-11-18

The release candidate: these are the final interfaces; only bug fixes follow before 0.23.0.

### Changed

- **Breaking:** one thread count per calculation: its `threads` keyword, else its caller's whole count (`Runner(threads=)`, else `OMP_NUM_THREADS`, else the usable CPUs; a parent's or a session's for subprograms and requests). A calculation given GPUs and no `threads` gets 1. The [Threads](https://qccompute.docs.afh.org/threads/) page is the one place this is explained.
- **Breaking:** lists, a session's `compute_many` and requests on one session share the count; store hits don't count. A batch program gets the whole list in one call with the sum of its inputs' shares.
- **Breaking:** nothing runs more threads at once than the count it runs under (the runner's, a calculation's, a session's); extra work waits, first come first served. Calls from several threads, `submit`, lists and sessions all share the runner's count; an idle open session holds nothing. A top-level call from a thread that is running a calculation raises `RuntimeError` at once. The runner warns once when calculations that each take its whole count wait.
- Waiting calculations can be cancelled or stopped; timeouts count from when a calculation starts.
- **Breaking:** memory follows a calculation's share of its holder (all of it at the whole count); GPUs are given out whole.
- `qccompute.session` returns the program's own session behind a thin wrapper that counts its requests' threads; the numbers are exactly the program's.
- The `qccodec` extra requires qccodec 0.22.0a7.

### Removed

- **Breaking:** `Resources.threads`: programs no longer suggest thread counts, and a plan that sets it is refused.
- **Breaking:** `Runner(backend=)`, `Runner(per_gpu=)`, `Runner.as_completed` (use `concurrent.futures.as_completed` over `submit` futures, or `compute(list)`) and `submit(priority=)`. `Runner`'s positional arguments are `(threads, gpus, isolation)`.

### Fixed

- Requests of a thread-safe program's own session opened at top level hold the BLAS and OpenMP pools at its count.
- A request of a subprogram's session gets the parent's time left when it starts, not at the session's opening.

## [0.23.0a7] - 2026-11-17

### Added

- `QCCOMPUTE_KEEP_SCRATCH=1` keeps temporary scratch directories, in process and in workers, for debugging (`qccompute.program.KEEP_SCRATCH`); a killed worker's error then says where its scratch is.

### Changed

- **Breaking:** a calculation whose input names subprograms holds its own BLAS and OpenMP pools at one thread, in process and in workers, for one input, a batch or a session; its grant (`ctx.threads`) is its subprograms'. A program with heavy linear algebra of its own may raise its pools while it works, if it restores them around its subprograms' calls. Before, a parent asking for the whole grant had its own pools at the whole grant too, and an idle OpenBLAS thread spins for about 0.1 s after each call: parent and children together ran up to twice the grant's threads. qcopt over axtb g-xTB, 38 submitted TS searches, IRCs and end minimizations on 8 threads: 80–140 s before, 24–26 s after.
- The `qccodec` extra requires qccodec 0.22.0a6.

### Fixed

- A worker killed for a timeout or a cancel no longer leaves its calculations' scratch behind: a `Worker` gives its worker a directory (`python -m qccompute.serve PROGRAM --scratch DIR`) and removes it when it closes the worker.

## [0.23.0a6] - 2026-11-17

### Added

- A calculation's BLAS and OpenMP thread counts are held at its threads around every program call, in process and in workers, and the caller's are restored afterwards (+2.4 µs per in-process call). A calculation now gives the same bits in process and in a worker: qcopt on taxol went from 15 of 43 frames bitwise to 43 of 43, and 16 caffeine optimizations in one list from 3.9 s to 2.2 s. New dependency: `threadpoolctl`.
- `submit(..., priority=)`: waiting work runs highest priority first, first in first out within a priority. `Future.cancel()` ends a running calculation: in a worker its whole process tree is killed; in process it stops cooperatively. A cancelled output is never stored.
- `runner.stop(future)` and `qccompute.stop(future)` ask a running program to stop at its next step (`ctx.stop_requested()`); it returns its partial output under kind `stopped`, which is never stored.
- A worker runs a subprogram itself when every program the call names is there with the same identities, may run in process and plans no GPU. Otherwise the call goes to the client. qcopt over axtb in workers: 12.8–15.0 → 10.9 ms per gradient, and 16 submitted optimizations 1.5–2.0 → 1.0–1.2 s, with every frame bitwise identical.

### Changed

- **Breaking:** an `unnamed_subprogram` refusal fails the calculation whatever the program does afterwards, in process, in workers and in batches.
- **Breaking:** an explicit `execution.devices=[]` is kept (it ran on no device); the runner fills `devices` only when the program left it unset.
- **Breaking:** memory grants are no longer rounded.
- **Breaking:** `submit` returns a `Future` subclass; `Runner.close()` cancels waiting submissions and kills workers still running. Timeouts also kill a calculation's whole process tree.
- qccompute no longer reads `.calctype.value`, so inputs copied with `model_copy(update=)` work.
- The guide says that a rerun is all cache hits only when the workflow asks for the same inputs; a timing-dependent workflow keeps its own decision state.
- Requires qcdata 0.24.0a8.

### Fixed

- A worker's output pipes are closed when it ends.


## [0.23.0a5] - 2026-11-17

### Added

- `Runner.submit` and `qccompute.submit` run one calculation and return a `concurrent.futures.Future` of its output; a store hit or a refused input resolves at once. A guide page shows a dynamic workflow (per reaction, TS, then IRC, then both ends, many reactions at once, with no stage barriers).
- `progress=` on `compute`, `as_completed`, `session` and `submit`: programs emit small JSON events through `ctx.progress` (None when nobody listens); the runner adds `path`, a subprogram's events come through its parent, workers stream them back, and store hits emit nothing.
- `session(..., threads=)` sets a session's grant when it opens.
- `FunctionProgram(..., takes_input=True, settings=)`: the functions receive the input too, `settings` declares its keywords, and `threads` is always accepted.
- The runner records `cpu_model`, `libc` and `devices` (the granted GPUs' names) on every output, beside `hostname`, unless the program set them.
- An output the runner has just stored names its run in `execution.store_run`, as a hit does, so results can be cited exactly (with qcstore's `get(key, run=)`).
- `timings["batch"]`, a batch's wall time, on batch outputs.
- A program instance registered from the user's own module runs in a worker: the worker finds it by its entry point, a module attribute, or a pickle; one that can't be rebuilt fails with kind `environment` and says how to fix it.
- A warning, once per runner and program, when calls queue on the lock of an in-process program that isn't thread-safe; it names `isolation="process"`.

### Changed

- **Breaking:** `ctx.compute` and `ctx.session` refuse a program the calling input doesn't name among its subprograms (kind `input`, code `unnamed_subprogram`), so a run's identities cover every program it used.
- **Breaking:** a session's `compute_many` runs its requests side by side, packed into the session's grant (`threads=`, else the runner's): 13 xtb gradients went from 0.2 s to 0.06 s, the same as `compute(list)`.
- **Breaking:** a batch output keeps a `wall_time` its program set; environment fields are filled only where unset.
- **Breaking:** `FunctionProgram` accepts `threads`; `execution.threads` is the grant; `resolved.settings` holds the keywords given; a function's `ProgramError` passes through (was kind `internal`).
- Requires qcdata 0.24.0a6.


## [0.23.0a4] - 2026-11-17

### Changed

- **Breaking:** `Capabilities.gpu` and `Resources.exclusive` are removed: nothing read them, and a calculation's GPUs are its plan's. `Capabilities` forbids extra fields, so programs that set them must drop them.
- **Breaking:** the `memory_gib` and `device_memory_gib` keywords replace the memory share in `ctx`, as `threads` does, capped at the runner's memory or the GPU's, and for a subprogram at its parent's grant. A subprogram's GPU-memory share is also capped at its parent's grant.
- **Breaking:** the worker hello no longer has `extras`.
- **Breaking:** `FunctionProgram` and the toy program accept an `accuracy` target, as keyword or session request, and record it as met (`{"target": ..., "thresholds": {}, "estimate": {...: 0.0}}`). They no longer refuse it as `no_effect`, so a session over them can pass a request's target on. Requires qcdata 0.24.0a5.
- Workers without GPUs are pooled by program, whatever the threads of their calls: a list's batches of different sizes share one worker, and each call gets its own threads in `ctx`.
- A batch output whose program leaves `execution.threads` unset reports its own input's part of the batch's threads, not the whole batch's, so `wall_time × threads` adds up across a store (#52).
- The docs say what the runner does with memory: a calculation run alone gets the runner's (or its parent's) memory; in lists and batches each gets its share; `memory_gib` and `device_memory_gib` in a plan are informational.

### Added

- `RunContext.device_ordinals()`: the granted GPUs as this process's CUDA ordinals, in a worker or in process, for indices and UUIDs. `Runner(gpus="auto")` sets `CUDA_DEVICE_ORDER=PCI_BUS_ID` when `CUDA_VISIBLE_DEVICES` is unset; `visible_gpus` handles UUIDs and stops at a `-1` entry.


## [0.23.0a3] - 2026-11-17

### Changed

- **Breaking:** a batch's `ctx.threads` is the sum of its inputs' planned threads, capped at the runner's (or the parent's grant); its GPUs are the most any input asks for. A list of 32 qcopt TS searches on 8 cores went from 9.5 s to 3.1 s.
- **Breaking:** a calculation's GPUs come from `plan.resources.gpus`, whatever `caps.gpu` says; a single top-level call no longer takes every GPU. Workers see only their granted GPUs (`CUDA_VISIBLE_DEVICES=""` when none).
- **Breaking:** `Store.put(output, *, tags=(), meta=None)`: the store reads identities from `output.execution.identities`.
- **Breaking:** `ComputeSession(..., *, program_version)` is required; a session's `program_version` is known at open.
- **Breaking:** `FunctionProgram` and the toy program refuse the `accuracy` keyword with code `no_effect`. A `ComputeSession` passes a request's accuracy on as the `accuracy` keyword. Requires qcdata 0.24.0a4.

### Added

- `execution.identities` on every output that ran: single inputs, lists, batches, refusals, failures, subprogram outputs, worker programs.
- Worker pools: GPU workers are pooled by program and GPUs (at most `per_gpu`), shared by calls and sessions; CPU workers by program and threads. 8 AIMNet2 sessions share one worker instead of starting eight.
- In-process timeouts: once a calculation's time runs out, its `ctx.compute` and `ctx.session` calls fail with kind `timeout` without running, so a program with subprograms stops at its next step. Programs in workers are still killed.

### Fixed

- A batch ran on one thread (#39).
- A GPU program started a second worker for a list's batch, loading its model twice.
- Faster worker reads when no array files are present.


## [0.23.0a2] - 2026-11-17

### Changed

- **Breaking:** a calculation gets the threads it asks for: its `threads` keyword, else its plan's `resources.threads`, else 1, capped at the runner's. `resources.threads = None` asks for the whole runner, or the parent's whole grant for a subprogram. This applies to single inputs, sessions and subprograms; before, every single calculation got the whole machine (a water gradient took 221 ms and 9.9 CPU-s on a large node; now 1.3 ms).
- **Breaking:** every input is planned before it runs; an input its plan refuses fails without running.
- **Breaking:** `FunctionProgram(..., version=None)`: its version and numerics default to a digest of the functions' code, so editing a function never serves stale stored results.
- **Breaking:** the identities of a program named with several specs are joined with `;`.
- **Breaking:** `WorkerSession(worker, key, inp, program_version="", on_close=None, grant=None)`; `Host(program, array_dir=None)`.
- Stored failures of kind `convergence`, and of kind `program` caused by one, are reused, as decision 29 says; `rerun=True` gets past them.

### Added

- Worker protocol: hello flags `array_files` and `calls`, and an `options` op. Subprograms of a program hosted in a worker run in the caller's process, so a program registered there (a `FunctionProgram` in a script) works as a subprogram of geomeTRIC. Arrays over 1 MiB cross as `.npy` files (a 1200 × 1200 Hessian: 852 ms inline, 20 ms as files).
- `qccompute.default_runner`; a sessions example and a docs page on lineages, seeds, commits and resets.

### Fixed

- Every second geomeTRIC run failed with `FileNotFoundError`: a nested worker inherited a deleted scratch directory as its working directory.
- The migration-guide link.


## [0.23.0a1] - 2026-11-17

The first alpha of qccompute as the runner for AFH programs. qccompute now depends on
qcdata only. External programs come from qccodec, the optional add-on
(`pip install qccompute[qccodec]`), as programs like any other. Breaking changes come
without compatibility shims; [the migration guide](https://github.com/atomsforhumanity/qccompute/blob/0.23.0a1/docs/migration.md)
covers moving from 0.22.

### Added

- `Runner(threads=None, gpus="auto", backend="local", isolation="auto", *, per_gpu=1)` with `compute(inputs, *, store=None, timeout=None, rerun=False, tags=(), meta=None, raise_exc=True)`, `as_completed(...)` and `session(inp, calctypes=None)`. `qccompute.compute` and `qccompute.session` are the default runner's: this machine, made on first use, workers closed at exit.
- One path for every program: find it (the `qccompute.programs` entry points, or `register_program`), plan, place it in this process or a worker, call `compute` or `compute_batch` with a `RunContext`, record execution.
- Resource shares: a calculation's share is the larger of its share of the runner's threads and of its GPUs (`per_gpu` calculations per GPU). Host and device memory follow the share, and calculations are admitted while shares sum to at most 1. `RunContext` carries `threads`, `gpus`, `memory_gib`, `device_memory_gib`, `timeout`, `plan`, a scratch directory made on first use, `compute()` and `session()`.
- A store hook: with `store=`, each input is looked up by `store.key(inp)` and the numerics identities of the programs it names (`numerics(spec)`, defaulting to the version). Only runs with the same identities are reused, and failures only of kinds `input`, `unsupported` and `convergence`. `tags` go on every returned key, cache hits included. Warm-started outputs are never stored.
- `qccompute.worker.Worker` and `WorkerSession`: programs with `in_process=False`, or under `isolation="process"`, run in a worker process over `qccompute.serve`'s JSON lines. A timeout kills the worker; a dead worker is `worker_died`.
- `qccompute.program.FunctionProgram(name, energy_gradient, hessian=None, *, version="0")`: Python functions as a program.
- The optional `numerics(spec) -> str` in the Program protocol.

### Changed

- **Breaking:** failures raise `qcdata.ProgramError`, with the failed output as `.output`. A list, or a session's `compute_many`, runs everything, then raises one `qcdata.ProgramErrors` holding every result in order (`.results`). `raise_exc=False` returns failures in place.
- **Breaking:** a program's `compute(inp, ctx=None)` raises for a failed calculation. `compute_batch` returns failures in place. A runner always passes a `ctx`, and a program with subprograms called directly hands itself to `qccompute.compute`.
- **Breaking:** `session(inp, calctypes=None)`; `RunContext` is made only by runners.

### Removed

- **Breaking:** the qccodec dependency and every codec path: `compute` options `codec`, `environment`, `executables`, `scratch_dir`, `rm_scratch_dir`, `collect_logs`, `collect_files`, `collect_wfn`, `propagate_wfn`, `options`, `print_logs`, `update_func`, `update_interval` and `max_workers`; `compute_args`; `qccompute.exceptions`; `get_program`; `qccompute.utils`; the extras `geometric`, `tcpb` and `all`.
- **Breaking:** `local_context`, `Capabilities.driver`, and `check_program(children=)`.

## [0.22.1] - 2026-11-17

### Changed

- Requires `qcdata<0.24` and `qccodec<0.22`. The next releases of the qc* stack change these interfaces without compatibility, so this release line keeps resolving to a working set.
- Moved documentation from `qccompute.docs.atomsforhumanity.org` to `qccompute.docs.afh.org`.

## [0.22.0] - 2026-10-23

### Changed

- Requires qcdata 0.23.1 and qccodec 0.21.0: optimization results hold `frames` (each step's `structure` and `results`) instead of per-step `ProgramOutput`s, `ProgramInput.structure` is optional for chain calculations (`path_optimization` takes `structures["initial_chain"]`), and the Sella codec runs IRCs. `compute_args` accepts `structure=None` and list-valued `structures`. Examples use `inp.require_structure()`.

## [0.21.0] - 2026-10-23

### Added

- Lists batch inputs whose codec can evaluate them together (qccodec 0.19.0: AIMNet2, TorchANI, MACE, Orb, and FAIR-Chem energies and gradients sharing a model and keywords). Each batch of up to `codec.max_batch` inputs is one call in the calling process, after the list's programs, so loaded models stay cached between `compute` calls; each value is decoded as if its input had run alone, and `execution.extras` records `batch_size` and `batch_index`. A batch that runs out of memory is halved until it fits; one that fails otherwise is recomputed one input at a time. Lists with `collect_files` or `collect_wfn` do not batch. 40 AIMNet2 gradients on a laptop GPU took 0.05 s instead of 0.41 s.

### Changed

- Requires `qccodec>=0.19.0`.

## [0.20.0] - 2026-10-22

### Added

- Python calculations in a list (geomeTRIC optimizations, machine-learned potentials, tblite) run side by side in worker processes, drawing on the same `max_workers` budget as programs. Workers start with `python -m qccompute._worker`, never re-importing the caller's script, so flat scripts need no `__main__` guard. Each starts with `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS`, and `NUMEXPR_NUM_THREADS` set to its granted threads (unless already set) and, for GPU calculations, its own `CUDA_VISIBLE_DEVICES`. Progress updates reach `update_func`; a worker that dies fails only its calculation; Ctrl-C stops the workers and the programs they started. Codecs that exist only in the caller's process are sent pickled; ones that cannot be pickled, single Python inputs, `max_workers=1`, and lists inside a calculation run in-process, one at a time. Four geomeTRIC optimizations of a six-water cluster with xtb gradients took 7.3 s instead of 49.7 s.

## [0.19.0] - 2026-10-21

### Added

- Lists of calculations respect the resources each one declares (qccodec 0.17.0): `max_workers` is a budget of CPU threads (default: the usable cores), and a calculation draws the threads its codec declares (ORCA `pal`, Psi4 `-n`, CREST `threads`, xtb `parallel`). GPU calculations (TeraChem) each run with their own `CUDA_VISIBLE_DEVICES`, as many at once as there are GPUs (from `CUDA_VISIBLE_DEVICES` or `nvidia-smi`), or one at a time when none are found. Calculations start in input order, so large ones are not starved.

### Changed

- Requires `qccodec>=0.17.0`.

## [0.18.0] - 2026-10-21

### Added

- Supports Python 3.15; CI tests the oldest (3.11) and newest (3.15) supported versions.
- `compute` takes a list (or tuple) of inputs and returns a list of outputs in input order; the inputs may be for different programs. Calculations that run as programs run side by side in threads, up to `max_workers` at once (default: the CPU cores this process may use); calculations that run in Python take over the process's output streams, so they run one at a time, after the programs. Lists computed inside a Python calculation run serially.
- `ComputeErrors`, an `ExceptionGroup` raised after every calculation of a list has run if any failed (with `raise_exc=True`): its sub-exceptions are the per-input errors with `prog_output` and `input_index`, and `outputs` holds every output. With `raise_exc=False` the failed outputs are returned.
- For lists, `update_func` receives `(index, all_logs, new_logs)` and `print_logs` prefixes each line with its input's index. Ctrl-C kills every running program of the list and its process tree.

## [0.17.0] - 2026-10-21

### Changed

- 🚨 Requires Python 3.11 or newer. Python 3.10 reached end of life in October 2026.

## [0.16.1] - 2026-10-20

### Fixed

- Logging handlers that a Python library binds to `sys.stdout` or `sys.stderr` during a calculation (fairchem does this on first import) no longer break logging for the rest of the process. They were left writing to the closed capture file, so every later log message failed with "I/O operation on closed file". They now write to the live streams after the calculation, and later calculations capture them again.

## [0.16.0] - 2026-10-15

### Added

- `compute(..., executables={"orca": "/opt/orca/orca"})` and the environment variable `QCCOMPUTE_<PROGRAM>_EXECUTABLE` choose the executable a program runs from. Child calculations inherit the mapping. Programs always run by their absolute path, recorded in `output.execution.extras["executable"]`.

### Removed

- The `xtb` extra. qccodec 0.14 runs the xtb program on the command line instead of through xtb-python; install xtb itself and put it on `PATH`.

### Changed

- Require `qccodec>=0.14.0`, which adds Psi4, runs xtb on the command line, and reports a program's own explanation when it exits with an error.
- Program-specific examples and program pages moved to qccodec's documentation (https://qccodec.docs.atomsforhumanity.org/programs/), next to the codecs they document, with a tested script for every program and calculation type. qccompute keeps its program-agnostic examples (file input, custom codec). The documentation site is now published by a Docs workflow on every release tag (or by hand).
- When a program exits with an error and its codec explains why (qccodec raises `CalculationError` from decode), that explanation is the raised error's message; the exit status remains in `output.traceback`. Timeouts and missing programs keep their own error types.
- A program that is not on `PATH` now fails before launch with a `ProgramNotFoundError` that names the environment variable and `executables` argument to use.
- Integration tests that run real programs moved to qccodec (`tests/integration/`), next to the codecs they exercise; qccodec uses qccompute as a test-only dependency.
- Development tooling: shared ruff (including Google docstring rules), mypy (fully typed library code), and pytest settings; pre-commit hooks that run the locked tools through `uv run`; one CI workflow; a tag-driven release workflow with `scripts/prepare_release.py` and an approval-gated PyPI deployment. Added CONTRIBUTING.md and AGENTS.md.

## [0.15.0] - 2026-10-14

### Changed

- Replaced the Adapter hierarchy with a single calculation lifecycle: resolve a `qccodec.Codec`, encode, run with `run_subprocess` or `run_python`, decode, collect files, build the output. All program-specific logic, including xTB, geomeTRIC, and tcpb bindings, now lives in qccodec 0.13.
- `compute(input_data, codec=...)` accepts a `qccodec.Codec`. Codecs defined in a script can be passed explicitly or registered by name with `qccodec.register(codec)`, which also makes them available as geomeTRIC gradient children.
- Program-specific decode options are passed as `compute(inp, options={"collect_rotamers": True})` and validated by the codec.
- `propagate_wfn=True` calls the child codec's `propagate_wfn(output, input_data)` between optimizer steps.
- Added `compute(..., environment=...)`; invocation defaults from the codec override inherited values and explicit overrides take precedence. Subprocess overrides are child-local.
- Both output streams are captured and merged; subprocess logs stream line by line without blocking on missing newlines. Python log callbacks run after invocation. Artifacts remain available to decoders through failed executions, and failures are finalized after scratch cleanup.
- xTB and CREST default to a single OpenMP thread.
- Added `compute(..., timeout=seconds)`: each external program, including child calculations of Python integrations, is killed with its whole process tree when it exceeds the limit, raising `ProgramTimeoutError` with partial results and logs attached. Subprocesses now run in their own session on POSIX so timeouts and interrupts never leave orphaned child processes.
- New exception names `CodecNotFoundError` and `InputError`; `AdapterError`, `AdapterNotFoundError`, and `AdapterInputError` remain as aliases for one release.
- Require published `qccodec>=0.13.0` and `qcdata>=0.20.0`.

### Removed

- The QCEngine fallback and the `qccompute[qcengine]` extra; programs without a qccodec codec raise `CodecNotFoundError`. Also removed: `compute(..., qcng_fallback=...)` and `**codec_options`; the Adapter classes and `get_adapter()`; the `gradient_codec` option for geomeTRIC.


## [0.14.0] - 2026-09-16

- Require published `qcdata>=0.19.0` and `qccodec>=0.12.0`; remove temporary sibling source overrides and refactor-branch CI checkouts.
- Regenerate `uv.lock` before release commits and tags, restoring release preparation files if dependency resolution fails.

- Use qcdata’s shared data-type lookup and preserve partial scientific values on failed executions.
- Bind geomeTRIC child specifications with `ProgramInput.from_spec()` and decode failed native executions before returning their outputs.

### Breaking changes for qcdata 0.19.0 and qccodec 0.12.0

- `compute(input_data)` selects the executor from `input_data.program`; `compute_args(program, structure, ...)` remains the convenience constructor.
- Use `ProgramInput` with recursive `ProgramSpec` children for orchestration. geomeTRIC selects its gradient child with `get_subprogram("gradient")` and does not require its own model.
- Scientific values live at `output.results`, producer identity/version at `output.results.provenance`, and runtime information at `output.execution`.
- Failures retain the scientific data type appropriate to the requested calculation, even when empty. File-only execution returns `FileData`.
- Wavefunction propagation returns a new input. Deprecated exception `.results` and stdout keyword aliases were removed; use `.prog_output`, `collect_logs`, and `print_logs`.
- TeraChem FE/PBS reports an intentional incompatibility error for `tcpb==0.16.0`; that dependency needs its own migration.
- QCEngine integration uses the current Pydantic-compatible QCEngine/QCElemental releases.


## [0.13.3] - 2026-08-26

- Updated GitHub references from `coltonbh` to `atomsforhumanity`.
- Moved documentation from `qccompute.coltonhicks.com` to `qccompute.docs.atomsforhumanity.org.`

## [0.13.2] - 2026-07-15

### Fixed

- CREST parser failures now preserve partial structured data from `qccodec`, allowing failed calculations to return an appropriate `ProgramOutput` instead of losing parsed metadata.

## [0.13.1] - 2026-04-07

### Fixed

- Preserved `DualProgramInput.keywords` in `ProgramOutput.input_data` for geomeTRIC runs by avoiding in-place mutation of the caller's input object during optimizer setup.

## [0.13.0] - 2026-03-26

### Changed

- Renamed the package from `qcop` to `qccompute`, updating package metadata, import paths, documentation, examples, and tests to the new name. [#71](https://github.com/atomsforhumanity/qccompute/pull/71)
- Migrated the codebase from `qcio` to `qcdata`, updating imports, docs, examples, and tests to the published `qcdata>=0.17.0` package. [#70](https://github.com/atomsforhumanity/qccompute/pull/70)
- Replaced uses of deprecated `Results` objects with `ProgramOutput` throughout `qccompute`, including exception payloads and adapter return types. [#70](https://github.com/atomsforhumanity/qccompute/pull/70)
- Updated core dependency versions to `qccodec>=0.10.0`, `qcdata>=0.17.0`, and `tcpb>=0.16.0` to align with the published rename away from `qcio`. [#70](https://github.com/atomsforhumanity/qccompute/pull/70)

### Fixed

- Corrected `BaseAdapter.compute()` to attach collected wavefunction files at `ProgramOutput.data.files`, matching the current `qcdata` output model instead of relying on backwards-compatibility shims. [#70](https://github.com/atomsforhumanity/qccompute/pull/70)
- Aligned the pre-commit mypy hook with the published package environment so pre-commit and direct mypy runs report the same type-checking results. [#70](https://github.com/atomsforhumanity/qccompute/pull/70)

### Changed

- Updated TeraChemAdapter to look for scr directory at `scr*` instead of `scr.*`

## [0.12.2] - 2026-04-07

### Changed

- Updated TeraChemAdapter to look for scr directory at `scr*` instead of `scr.*`

## [0.12.1] - 2025-11-18

### Added

- Adapter for ORCA (by @avcopan) [#69](https://github.com/atomsforhumanity/qccompute/pull/69).

## [0.12.0] - 2025-10-09

### Changed

- Aligned adapters, utilities, tests, docs, and examples with qcio's renamed data objects (`ProgramInput`, `DualProgramInput`, `ProgramArgs`, etc.) and standardized `prog_input` terminology across the codebase.
- Bumped core dependencies to `qcio>=0.16.0` and `qccodec>=0.9.0` to match the updated naming scheme.

## [0.11.0] - 2025-10-07

### Changed

- 🚨 Dropped python 3.9 support. Minimum supported version is 3.10. [#67](https://github.com/atomsforhumanity/qccompute/pull/67)
- 🚨 Upgraded to latest `qcio` `v0.15.0` with new data structure nomenclature. [#67](https://github.com/atomsforhumanity/qccompute/pull/67)
- 🚨 Removed `poetry` in favor of `uv` for package management. [#67](https://github.com/atomsforhumanity/qccompute/pull/67)
- 🚨 Renamed `compute` kwarg `collect_stdout` -> `collect_logs`. [#67](https://github.com/atomsforhumanity/qccompute/pull/67)
- 🚨 Renamed `compute` kwarg `print_stdout` -> `print_logs`. [#67](https://github.com/atomsforhumanity/qccompute/pull/67)
- 🚨 `qcop` Exception classes updated to `.results` and `.data` nomenclature. [#67](https://github.com/atomsforhumanity/qccompute/pull/67)

### Removed

- 🚨 Removed `xtb` support from the installation options as it is no longer supported and cannot install on python 3.12+. [#67](https://github.com/atomsforhumanity/qccompute/pull/67)

## [0.10.2] - 2025-04-01

### Changed

- Renamed `inp_obj` to `input_data` throughput project to standardize on the naming convention in `qcio`.
- The check for Crest execution failure that looks for "FAILED" in the stdout now occur before results parsing rather than after.
- Updated to using the new `qccodec` API for parsing results rather than the older `qcparse` functions.
- Updated `qcio` dependency to `>=0.14.0` since this is required for `qccodec`.

## [0.10.1] - 2025-03-05

### Changed

- Updated exception hierarchy to use all positional arguments to facilitate pickle serialization.
- Dropped exception `.args` hacking in `BaseAdapter.compute()` as it is no longer necessary when I pass `results` and `data` as arguments to `super().__init__(...)` in `QCOPBaseError`.

## [0.10.0] - 2025-03-04

### Changed

- Simplified exception hierarchy and standardized interfaces for all `qcop` exceptions.
- Wrapped all external program errors, like `qcparse` errors, in `ExternalProgramError` so that we can maintain a clean interface for upstream callers, like `ChemCloud`, to manage exceptions.

## [0.9.8] - 2025-02-28

### Added

- `try/except` statement to `self.program_version` call inside `BaseAdapter.compute()` that would trigger a second exception if the original issue was the quantum chemistry program was not available on the `$PATH`.

## [0.9.7] - 2025-02-25

### Changed

- Only add identifiers from the input structure to CREST's generated conformer and rotamers if `topo: True` meaning CREST prohibited topology changes.
- Updated `poetry.lock` package dependencies.

### Fixed

- CREST Adapter's call to `Structure.add_identifiers()` need to pass kwargs and not a dictionary due to an update to the `qcio` API.

## [0.9.6] - 2025-02-07

### Added

- `Try/Except` statement for TeraChem version parsing. If `libcuda.so.1` is not found, TeraChem will not print the version string to `stdout`. This will no longer throw an exception and will return `Could not parse version` instead.

## [0.9.5] - 2025-02-07

### Changed

- Loosened `tcpb` dependency from `^0.14.1` to `>=0.14.1`.

## [0.9.4] - 2025-01-15

### Changed

- More flexibly defined `qcparse` dependency from `^0.6.4` to `>=0.6.4`.

## [0.9.3] - 2025-01-15

### Changed

- More flexibly defined `qcio` dependency from `^0.11.8` to `>=0.11.8`.

## [0.9.2] - 2024-10-01

### Added

- `energy`, `gradient`, `hessian`, and `optimization` support the the `CRESTAdapter`.

## [0.9.1] - 2024-09-12

### Added

- `CalcType.optimization` support for TeraChem.
- `typos` pre-commit check.

## [0.9.0] - 2024-09-11

### Changed

- 🚨: Bumped minimum python version from 3.8 -> 3.9 (needed for compatibility with `tcpb`).
- Updated type annotations to use `dict`, `list`, `tuple` instead of `typing.Dict`, etc.

### Removed

- `black` and `isort` in favor of modern `ruff`.

### Added

- TeraChem protocol buffer server (and frontend) adapters.

## [0.8.1] - 2024-08-13

### Added

- `CRESTAdapter` that supports `CalcType.conformer_search`.
- `mkdocs` documentation.

## [0.8.0] - 2024-07-19

### Changed

- Updated to [qcio 0.11.0](https://github.com/atomsforhumanity/qcdata/releases/tag/0.10.5) which removed `NoResults` and requires explicit passing of a `.results` value to `ProgramOutput` rather than implicitly passing `None` and having `qcio` set `.results = NoResult`. It also moved `.files` from `ProgramOutput` to the `results` objects.

## [0.7.5] - 2024-07-17

### Changed

- Only respect `collect_file` for for `Adapter.compute` if the adapter has `.uses_files=True`.
- Moved the `program_version = self.program_version(stdout)` call from `BaseAdapter.compute(...)` to outside the `try` block so that program version is collected even if the calculation fails.
- Cleaned up `xtb` cached version implementation.
- Added `confirm_version` check to `release.py`.

## [0.7.4] - 2024-07-16

### Changed

- Added `threading.Lock()` to `capture_sys_stdout` so that it is thread safe.
- Cached `XTBAdapter.program_version` result since calls to `importlib.metadata.version(...)` call `os.listdir()` and when doing very many `xtb` calls these became substantial (almost 1/2 the execution time). We have to use `importlib.metadata.version` rather than `xtb.__version__` directly because their `__version__` string is wrong.

## [0.7.3] - 2024-07-12

### Added

- `release.py` script for automated releases.

### Changed

- Upgraded to `qcio 0.10.2` which reverts back to the default of `Structure.identifiers` instead of `Structure.ids`.
- Fix depreciated call to `qcparse.parse_results` for the TeraChem adapter.

## [0.7.2] - 2024-07-12

### Added

- `xtb` to optional installs and error message for `XtbAdapter` to indicate it can be installed with `pip install qcop[xtb]`.
- `qcop.adapters.utils.set_env_variable` context manager to address the fact that one must set the env var `OMP_NUM_THREADS=1` _before_ importing any of the `xtb` library or else performance is severely impacted (around 10x). They spawn threads within threads so if you leave the default value (which is the number of cores on your machine) you get way more threads than this! E.g., on my 16 core machine I'll get 47 threads spawned for a single calculation. If I set this to `1` I actually get the correct number of threads, which is `16`. One must set this value _before_ importing any piece of the `xtb` library, so if your script imports anything from `xtb` before calling `qcop.compute("xtb", ...)` wrap this import with the `qcop.adapters.utils.set_env_variable` wrapper like this:

  ```python
  from qcop.adapters.utils import set_env_variable

  with set_env_variable("OMP_NUM_THREADS", "1"):
      import xtb
      import xtb.interface
      import xtb.libxtb
      from xtb.utils import Solvent

  ### The rest of your script
  ```

## [0.7.1] - 2024-07-10

### Fixed

- Incorrect check in `BaseAdapter.compute()` using `isinstance(inp_obj, FileInput)`. Updated to `type(inp_obj) is FileInput` to work with updated `qcio` inheritance hierarchy.

## [0.7.0] - 2024-07-10

### Added

- Added validation check for programs that do not support file inputs if files are passed as an input.

### Changed

- 🚨 Updated to `qcio 0.10.1` which uses `Structure` in place of `Molecule`.
- Changed `Adapter.write_files` to `Adapter.uses_files` to more clearly define purpose of this variable.
- `tmpdir` context manager only creates a temporary directory if `mkdir` is passed as the first argument. This works in conjunction with `Adapter.uses_files` so that adapters that do not use file I/O (e.g., pure Python programs) do not have the additional overhead of creating and removing temporary directories for their calculations.

## [0.6.2] - 2024-06-13

### Added

- `try/except` to top-level `compute` function that will append the `.program_output` object to the exception if the `get_adapter` function raises an exception.

### Changed

- Modified exception hierarchy to include fewer `**kwarg` arguments, use mostly `args` instead, and fixed issue where some exceptions still didn't have `.program_output` set on them.

## [0.6.1] - 2024-06-10

### Fixed

- `*args` and `**kwargs` passing to parent classes in `AdapterError` and subclasses to fix celery serialization issues in BigChem.

### Changed

- 🚨 Changed `compute` kwarg `collect_wavefunction` to `collect_wfn` to match `BaseAdapter` nomenclature. (Cheating in this breaking change since I don't think this feature is used by outsiders yet...)

## [0.6.0] - 2024-04-23

### Fixed

- Fixed all mypy errors that were previously not raised because `qcio` did not contain a `py.types` file.

### Changed

- Updated to latest `qcio` data structures eliminating `SinglePointOutput`, `OptimizationOutput`, and `ProgramFailure` in favor of a Generic `ProgramOutput` object. Backwards compatibility is maintained by `qcio` so that old `SinglePointOutput`, `OptimizationOutput`, and `ProgramFailure` objects are still accepted in end user code with `FutureWarning` messages.
- `BaseAdapter` is generic over `InputType` and `ResultsType`.
- `ProgramAdapter` is generic over `StructuredInputType` and `ResultsType`.
- Adapters now inherit from these Generic classes and specify compatible types explicitly.
- Updated examples and tests to reflect the new `qcio` data structures nomenclature, emphasizing `pi` for `ProgramInput` and `po` for `ProgramOutput` objects.

## [0.5.5] - 2024-04-12

### Added

- `AttributeError` check to `capture_sys_stdout` so that when running inside celery and `sys.stdout` is `LoggingProxy` object, we can still capture the stdout correctly.

## [0.5.4] - 2024-04-12

### Added

- `try/finally` blocks to `tmpdir` context managers to ensure that temporary directories are always cleaned up and the original `cwd` is restored, even if an exception is raised.
- Properly capture `qcparse` encoder/parser exceptions in `TeraChemAdapter` and raise `qcop.AdapterInputError`.

### Changed

- Moved `self.validate_input(inp_obj)`, `self.program_version(stdout)`, and `self.collect_wfn(...)` inside of `try/except`block in`BaseAdapter.compute()`. This is more correct by catching all possible qcop exceptions and returning a `ProgramFailure` object on the raised exception. This helps eliminate 500 errors in ChemCloud when a user passes an invalid input object to a program adapter or requests a wavefunction from a program that doesn't support it.
- Redefined signature to `collect_wfn` to `collect_wfn() -> Dict[str: Union[str, bytes]]` so that it can run before constructing the `ProgramFailure` object in `BaseAdapter.compute()`.

## [0.5.3] - 2024-04-11

### Added

- `capture_sys_stdout` context manager to capture `stdout` from non-python libraries (e.g., C/C++). This is necessary for processes that do not write to Python's `sys.stdout` object, such as `xtb`.
- `xtb` to developer dependencies and a `xtb` tests to the test suite.

### Changed

- `xtb` does not close file handles correctly so we'd get `OSError: [Errno 24] Too many open files` after running a few hundred jobs. `XTBAdapter` now uses the new `capture_sys_stdout` context manager to capture `stdout`.
- `xtb.program_version` now returns `importlib.metadata('xtb')` because `xtb` incorrectly hardcodes the version in the `__init__.py` file. Issue [here](https://github.com/grimme-lab/xtb-python/issues/108).

## [0.5.2] - 2024-04-10

### Added

- Added `xtb` adapter. `qcengine.get_program` adds almost >1 second of overhead to each call, which makes `xtb` unusable via `qcengine` since a single `xtb` execution make take only ~0.003 seconds.

## [0.5.1] - 2024-03-29

### Changed

- Upgraded to `qcio>=0.8.1` to fix QCElemental behavior that auto-rotates Structures without user consent.
- Modified all example scripts to be standalone without referencing an external `.xyz` file and to use `try/except` statements now that `raise_exc=True` is the default.

### Added

- `py.typed` file to enable type checking in other projects that use `qcop`.

## [0.5.0] - 2024-03-16

### Changed

- Changed default `compute` behavior to `raise_exc=True` instead of `raise_exc=False`.

### Removed

- Non operational placeholder `psi4` integration test.

## [0.4.8] - 2024-01-12

### Added

- `GeometricError` to `qcop.exceptions` module. Without this when `geometric` raised an exception it wouldn't be caught by the `except QCOPBaseError` block in `adapter.compute()` and the `ProgramFailure` object wouldn't be returned to the user. This fixes a 500 error in ChemCloud Server when `geometric` fails to converge and raises an exception (a `geometric` exception) that isn't found by the server.

### Changed

- `QCEngineError` now a subclass of `ExternalProgramError` instead of `QCOPBaseError`.
- `ExternalProgramExecutionError` renamed to `ExternalSubprocessError` to better reflect its purpose.

## [0.4.7] - 2023-09-27

### Changed

- Removed TeraChem input file encoding as this was refactored to the `qcparse` library.
- Updated `qcparse` dependency from `>=0.5.1` to `>=0.5.2` to support the new encoding API.
- Updated `qcio` dependency to reflect the same minimum version as `qcparse`.

## [0.4.6] - 2023-09-22

### Changed

- `adapter.collect_wfn()` now raises `AdapterInputError` rather than `NotImplementedError` if `propagate_wfn=True` is passed. This change allows these errors to be captured by the `except QCOPBaseError as e:` block in `adapter.compute()` so that the `ProgramFailure` object can be returned to the user. This fixes a 500 error in ChemCloud Server when a user passes `propagate_wfn=True` to a program that doesn't support it.

## [0.4.5] - 2023-09-19

### Added

- `README.md` documentation.

### Changed

- Dropped Python version from `^3.8.1` to `3.8`.
- Updated `qcparse` dependency from `>=0.5.0` to `>=0.5.1` to support Python `^3.8` change.

## [0.4.4] - 2023-09-08

### Added

- Added `ProgramFailure` object to `exception.args` in `BaseAdapter.compute()` method so that Celery will correctly serialize the object and pass the `exception.program_failure` object from workers to clients.

### Changed

- Updated `qcio` from `>=0.5.0` to `>=0.6.0`.
- Dropped multiple inheritance on `ExternalProgramExecutionError` by removing `CalledProcessError`. Retained the original attributes.

## [0.4.3] - 2023-09-03

### Fixed

- Extras specification in pyproject.toml so that `qcengine`, `qcelemental`, and `geometric` don't get installed by default but may be optionally installed if compatibility is desired.

## [0.4.2] - 2023-09-02

###

- TeraChem adapter was writing `CalcType.energy` instead of `energy` for `runtype` in `tc.in` file.

## [0.4.1] - 2023-09-02

### Added

- Added a `ProgramFailure` object to all program related exceptions raised by `adapter.compute()`. Now every exception returned from `.compute()` will have the full traceback context and provenance data for error handling. Very helpful so that BigChem can operate on a `raise_exc=True` paradigm to take advantage of python standard failure/retry logic based on exceptions but still return the entire `ProgramFailure` object for returning to end users via ChemCloud.

### Fixed

- `stdout` now gets correctly added to `ProgramFailure` object.

## [0.4.0] - 2023-08-31

### Changed

- Updated pydantic from `v1` -> `v2`.

## [0.3.2] - 2023-08-18

### Added

- `GeometricEngine` now appends all computed trajectory results to the raised exception if subprogram crashes so a user can inspect the failed results.

## [0.3.1] - 2023-07-19

### Fixed

- Tiny bug in `ensure_geometric` test.

## [0.3.0] - 2023-07-19

### Added

- `GeometricAdapter`
- Added `.collect_wfn` and `.propagate_wfn` methods to adapters to facilitate wavefunction passing for sequential program adapters--like geomeTRIC.

### Changed

- Refactored top level `main.compute()` function to mostly live in `BaseAdapter.compute()`. This makes consumption of adapters by dual program adapters, like `GeometricAdapter`, much cleaner.

## [0.2.0] - 2023-07-17

### Changed

- Updated to flattened `qcio v0.3.0` data models.
- Changed order of args to `compute()` to allow for the same pattern to `compute_args`.

## [0.1.0] - 2023-06-29

### Added

- Core compute capabilities exposed in top-level `compute()` function, including `QCEngine` fallback for programs without a `qcop` adapter.
- Created adapter for TeraChem.
- Exposed general purpose computing for any subprocess with `FileAdaptor`

[unreleased]: https://github.com/atomsforhumanity/qccompute/compare/0.23.0...HEAD
[0.23.0]: https://github.com/atomsforhumanity/qccompute/releases/tag/0.23.0
[0.22.0]: https://github.com/atomsforhumanity/qccompute/releases/tag/0.22.0
[0.21.0]: https://github.com/atomsforhumanity/qccompute/releases/tag/0.21.0
[0.20.0]: https://github.com/atomsforhumanity/qccompute/releases/tag/0.20.0
[0.19.0]: https://github.com/atomsforhumanity/qccompute/releases/tag/0.19.0
[0.18.0]: https://github.com/atomsforhumanity/qccompute/releases/tag/0.18.0
[0.17.0]: https://github.com/atomsforhumanity/qccompute/releases/tag/0.17.0
[0.16.1]: https://github.com/atomsforhumanity/qccompute/releases/tag/0.16.1
[0.16.0]: https://github.com/atomsforhumanity/qccompute/releases/tag/0.16.0
[0.15.0]: https://github.com/atomsforhumanity/qccompute/releases/tag/0.15.0
[0.14.0]: https://github.com/atomsforhumanity/qccompute/releases/tag/0.14.0
[0.13.3]: https://github.com/atomsforhumanity/qccompute/releases/tag/0.13.3
[0.13.2]: https://github.com/atomsforhumanity/qccompute/releases/tag/0.13.2
[0.13.1]: https://github.com/atomsforhumanity/qccompute/releases/tag/0.13.1
[0.13.0]: https://github.com/atomsforhumanity/qccompute/releases/tag/0.13.0
[0.12.2]: https://github.com/atomsforhumanity/qcdata/releases/tag/0.12.2
[0.12.1]: https://github.com/atomsforhumanity/qcdata/releases/tag/0.12.1
[0.12.0]: https://github.com/atomsforhumanity/qcdata/releases/tag/0.12.0
[0.11.0]: https://github.com/atomsforhumanity/qcdata/releases/tag/0.11.0
[0.10.2]: https://github.com/atomsforhumanity/qccompute/releases/tag/0.10.2
[0.10.1]: https://github.com/atomsforhumanity/qccompute/releases/tag/0.10.1
[0.10.0]: https://github.com/atomsforhumanity/qccompute/releases/tag/0.10.0
[0.9.8]: https://github.com/atomsforhumanity/qccompute/releases/tag/0.9.8
[0.9.7]: https://github.com/atomsforhumanity/qccompute/releases/tag/0.9.7
[0.9.6]: https://github.com/atomsforhumanity/qccompute/releases/tag/0.9.6
[0.9.5]: https://github.com/atomsforhumanity/qccompute/releases/tag/0.9.5
[0.9.4]: https://github.com/atomsforhumanity/qccompute/releases/tag/0.9.4
[0.9.3]: https://github.com/atomsforhumanity/qccompute/releases/tag/0.9.3
[0.9.2]: https://github.com/atomsforhumanity/qccompute/releases/tag/0.9.2
[0.9.1]: https://github.com/atomsforhumanity/qccompute/releases/tag/0.9.1
[0.9.0]: https://github.com/atomsforhumanity/qccompute/releases/tag/0.9.0
[0.8.1]: https://github.com/atomsforhumanity/qccompute/releases/tag/0.8.1
[0.8.0]: https://github.com/atomsforhumanity/qccompute/releases/tag/0.8.0
[0.7.5]: https://github.com/atomsforhumanity/qccompute/releases/tag/0.7.5
[0.7.4]: https://github.com/atomsforhumanity/qccompute/releases/tag/0.7.4
[0.7.3]: https://github.com/atomsforhumanity/qccompute/releases/tag/0.7.3
[0.7.2]: https://github.com/atomsforhumanity/qccompute/releases/tag/0.7.2
[0.7.1]: https://github.com/atomsforhumanity/qccompute/releases/tag/0.7.1
[0.7.0]: https://github.com/atomsforhumanity/qccompute/releases/tag/0.7.0
[0.6.2]: https://github.com/atomsforhumanity/qccompute/releases/tag/0.6.2
[0.6.1]: https://github.com/atomsforhumanity/qccompute/releases/tag/0.6.1
[0.6.0]: https://github.com/atomsforhumanity/qccompute/releases/tag/0.6.0
[0.5.5]: https://github.com/atomsforhumanity/qccompute/releases/tag/0.5.5
[0.5.4]: https://github.com/atomsforhumanity/qccompute/releases/tag/0.5.4
[0.5.3]: https://github.com/atomsforhumanity/qccompute/releases/tag/0.5.3
[0.5.2]: https://github.com/atomsforhumanity/qccompute/releases/tag/0.5.2
[0.5.1]: https://github.com/atomsforhumanity/qccompute/releases/tag/0.5.1
[0.5.0]: https://github.com/atomsforhumanity/qccompute/releases/tag/0.5.0
[0.4.8]: https://github.com/atomsforhumanity/qccompute/releases/tag/0.4.8
[0.4.7]: https://github.com/atomsforhumanity/qccompute/releases/tag/0.4.7
[0.4.6]: https://github.com/atomsforhumanity/qccompute/releases/tag/0.4.6
[0.4.5]: https://github.com/atomsforhumanity/qccompute/releases/tag/0.4.5
[0.4.4]: https://github.com/atomsforhumanity/qccompute/releases/tag/0.4.4
[0.4.3]: https://github.com/atomsforhumanity/qccompute/releases/tag/0.4.3
[0.4.2]: https://github.com/atomsforhumanity/qccompute/releases/tag/0.4.2
[0.4.1]: https://github.com/atomsforhumanity/qccompute/releases/tag/0.4.1
[0.4.0]: https://github.com/atomsforhumanity/qccompute/releases/tag/0.4.0
[0.3.2]: https://github.com/atomsforhumanity/qccompute/releases/tag/0.3.2
[0.3.1]: https://github.com/atomsforhumanity/qccompute/releases/tag/0.3.1
[0.3.0]: https://github.com/atomsforhumanity/qccompute/releases/tag/0.3.0
[0.2.0]: https://github.com/atomsforhumanity/qccompute/releases/tag/0.2.0
[0.1.0]: https://github.com/atomsforhumanity/qccompute/releases/tag/0.1.0
