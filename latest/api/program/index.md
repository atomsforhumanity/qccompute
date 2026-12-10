# Programs and sessions

The protocol a program implements so qccompute can find, plan, place and run it, and the sessions callers use to evaluate one molecule at many geometries. A program registers one object (an instance) under the `qccompute.programs` entry point group. The protocols are structural and what a program returns for `capabilities` and `plan` may be a plain mapping, so a program without subprograms never imports qccompute. What programs share as data (`Request`, `Accuracy`, `ProgramError`, `Frame`) is in qcdata. Design: [the program interface](<https://qccompute.docs.afh.org/0.23/design/program-interface/index.md>).

`qccompute.testing.check_program(program, inputs)` checks the contract (install `qccompute[testing]` to validate keywords against the program's JSON Schema), and `qccompute.testing.toy` is a complete example program (Lennard-Jones).

## `qccompute.program.Program`

A program qccompute can run: the object registered under `qccompute.programs`.

Structural: a program implements these methods without importing qccompute.

Optional: `numerics(spec) -> str`, which changes whenever results for an unchanged input may change (see `numerics_of`); without it the version stands for it.

Attributes:

| Name | Type | Description |
| --- | --- | --- |
| `name` | `str` | The program's name, as in `ProgramInput.program`. |

### `version() -> str`

The program's version.

### `capabilities() -> Capabilities | Mapping[str, Any]`

What the program can do and how it may be run (a mapping is validated).

### `settings_schema(calctype: CalcType) -> dict[str, Any]`

The JSON Schema of `keywords` (and of `resolved.settings`) for a calctype.

Every key carries `x-unit`, `x-tier` (common, expert), `x-concern` (model, approximation, convergence, algorithm, resource, output) and `x-applies-to` where they apply.

### `record_schema(calctype: CalcType) -> dict[str, Any]`

The JSON Schema of `ProgramOutput.record` for a calctype.

### `plan(inp: ProgramInput) -> Plan | Mapping[str, Any]`

Validate an input and resolve its settings without running it.

A mapping is validated as a `Plan`: `resolved` (a `qcdata.Resolved`), `resources`, `warnings` and the program's own `record`.

Raises:

| Type | Description |
| --- | --- |
| `ProgramError` | The input cannot run (kind `input` or `unsupported`), with a did-you-mean suggestion for unknown keys. |

### `compute(inp: ProgramInput, ctx: RunContext | None = None) -> ProgramOutput[ProgramInput, Data]`

Run a calculation.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `inp` | `ProgramInput` | The input. | *required* |
| `ctx` | `RunContext \| None` | The runner's grant and subprograms; a runner always passes one. None: a direct call, after which a program with subprograms returns `qccompute.compute(inp)`. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `ProgramOutput[ProgramInput, Data]` | The successful output. |

Raises:

| Type | Description |
| --- | --- |
| `ProgramError` | The calculation failed, with its partial results or its whole failed output (`output`). |

## `qccompute.program.SessionProgram`

A program that keeps state between geometries (`capabilities().sessions`).

### `open_session(inp: ProgramInput, ctx: RunContext | None = None, calctypes: frozenset[CalcType] | None = None) -> Session`

Open a session at the input's atoms and first geometry.

Usually `return Session(inp, calctypes=calctypes, ctx=ctx)`: the program's own session class is the protocol object. `calctypes` are the calculation types the session may run (None: everything the method supports; see `session_calctypes`). The keywords are checked against them: a setting that applies to none of them is an input error, and so is a later request of another type.

Raises:

| Type | Description |
| --- | --- |
| `ProgramError` | The input cannot run (kind `input` or `unsupported`). |

## `qccompute.program.BatchProgram`

A program that evaluates many inputs at once (`capabilities().batches`).

### `compute_batch(inputs: Sequence[ProgramInput], ctx: RunContext | None = None) -> list[ProgramOutput[ProgramInput, Data]]`

Run many calculations together.

Under a runner, `ctx` is the batch's: the whole list in one call, with the list's thread count (the sum of its inputs' shares) and the most GPUs any of them asks for. The program divides the threads among the inputs (one each to N one-thread searches run side by side), and records in each output's `execution.threads` what that input used; left unset, the runner records the input's own part. Likewise `execution.wall_time`: each input's own where the program can tell (a lockstep batch knows when each task finished), else left unset, and the runner records the whole batch's. The batch's wall time is always in `timings["batch"]` (s).

Returns:

| Type | Description |
| --- | --- |
| `list[ProgramOutput[ProgramInput, Data]]` | One output per input, in order; a failed calculation is a failed output |
| `list[ProgramOutput[ProgramInput, Data]]` | in its place (`ProgramOutput.failure`), and so is an input the program |
| `list[ProgramOutput[ProgramInput, Data]]` | refuses (kind `input`), so the other inputs still run. The runner |
| `list[ProgramOutput[ProgramInput, Data]]` | raises the failures together, or returns them in place. |

## `qccompute.program.Session`

The same program and molecule at many geometries, warm-started.

Opened from a `ProgramInput` (`mychem.Session(inp)` directly, or `SessionProgram.open_session` under qccompute). The input pins the atoms, charge, multiplicity, model and keywords (method, basis, grids, precision) for the session's lifetime, so all its evaluations lie on one potential energy surface; anything else needs a new session. A request may vary only how tightly it converges (`qcdata.Request.accuracy`), which history it continues (`lineage`, `seed`, `commit`) and which optional outputs it adds (`outputs`). Contract:

- Results are `Frame` objects: the structure evaluated, its `SinglePointData`, and the request's own `warnings` and `record` (an SCF escalation, a stability probe, a fallback), with the shared `warm_start` at the top of the record. `program` and `program_version` are the session's.
- Lineages are any JSON value, keyed by `qcdata.lineage_key`; None is the default lineage. A lineage's history is its last committed success.
- A failed request raises `ProgramError` (with its failed frame) from `compute`; `compute_many` runs every request and then raises `qcdata.ProgramErrors` holding the failures and every frame in order. The session stays usable and the lineage's history is untouched: a caller may retry a smaller step.
- A `hessian` request returns the energy and gradient too.

Attributes:

| Name | Type | Description |
| --- | --- | --- |
| `program` | `str` | The program's name. |
| `program_version` | `str` | The program's version. |

### `program: str`

The program's name.

### `program_version: str`

The program's version.

### `input_data: ProgramInput`

The input the session was opened with: its atoms, settings and defaults.

### `compute(positions: np.ndarray | None = None, calctype: CalcType | str | None = None, *, accuracy: Accuracy | float | None = None, lineage: Lineage = None, outputs: Iterable[str] = (), seed: Iterable[Lineage] = (), commit: bool = True) -> Frame`

Evaluate one geometry.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `positions` | `ndarray \| None` | Atomic positions (bohr), n\_atoms x 3; None: the input's own. | `None` |
| `calctype` | `CalcType \| str \| None` | `energy`, `gradient` or `hessian`; None: the input's. | `None` |
| `accuracy` | `Accuracy \| float \| None` | See `qcdata.Request.accuracy`. | `None` |
| `lineage` | `Lineage` | See `qcdata.Request.lineage`. | `None` |
| `outputs` | `Iterable[str]` | See `qcdata.Request.outputs`. | `()` |
| `seed` | `Iterable[Lineage]` | See `qcdata.Request.seed`. | `()` |
| `commit` | `bool` | See `qcdata.Request.commit`. | `True` |

Returns:

| Type | Description |
| --- | --- |
| `Frame` | The evaluation, successful. |

Raises:

| Type | Description |
| --- | --- |
| `ProgramError` | The evaluation failed; the session stays usable. |

### `compute_many(requests: Sequence[Request]) -> list[Frame]`

Evaluate many geometries (finite differences, path images, IRC branches).

Requests of one lineage run in list order, each reading the lineage's history as it stands at its place (`qcdata.Request.commit`); requests of different lineages may run concurrently. The requests share the session's thread count (`ctx.threads` when it opened): a program that runs several at once gives each the count divided by those it runs, at least 1. The results equal running the requests one at a time, each with the thread count it got.

Every request runs, failed ones included; then, if any failed, the call raises one `qcdata.ProgramErrors` group holding each failure's `qcdata.ProgramError` and every frame in request order (failed frames in place).

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `requests` | `Sequence[Request]` | The evaluations. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `list[Frame]` | One frame per request, in order, all successful. |

Raises:

| Type | Description |
| --- | --- |
| `ProgramErrors` | Some requests failed; `results` holds every frame. |

### `reset(lineage: Lineage = ...) -> None`

Drop warm-start and extrapolation history, after a large jump or a failure.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `lineage` | `Lineage` | The lineage to forget; None is the default lineage. Omitted: all. | `...` |

### `plan() -> Plan`

The settings pinned for the session's lifetime, its resources and record.

### `close() -> None`

Release the session's resources.

## `qccompute.program.RunContext(*, threads: int | None = None, gpus: Sequence[str] = (), memory_gib: float | None = None, device_memory_gib: float | None = None, timeout: float | None = None, plan: Plan | None = None, scratch: Path | None = None, runner: _Subprograms | None = None, progress: ProgressCallback | None = None)`

What a runner gives one calculation: its threads, GPUs, memory and subprograms.

Runners make it and always pass one to `Program.compute`; a program reads its fields. The resource keywords `threads`, `memory_gib` and `device_memory_gib` are what a calculation asks for, and the runner grants them, at most what its caller has. A program uses at most what it is given; a request capped by it is a `resource_capped` warning, not an error.

Attributes:

| Name | Type | Description |
| --- | --- | --- |
| `threads` |  | The calculation's thread count: its `threads` keyword, else its caller's whole count (a runner's, a parent's, a session's), or 1 for a calculation that runs on GPUs (the docs' Threads page). The program uses at most this many, fewer where more don't help. Its subprograms run under it: never more of them at once than it holds, and a list of them shares it. None: no runner (a direct call). While the program runs, the runner holds the process's BLAS and OpenMP pools at this count (in this process, BLAS counts are process-wide), or at one thread when the input names subprograms. |
| `gpus` | `tuple[str, ...]` | Identifiers of the GPUs granted, whole (as for `CUDA_VISIBLE_DEVICES`: indices or UUIDs); `device_ordinals` gives this process's CUDA ordinals. |
| `memory_gib` |  | Host memory granted (GiB): the calculation's share of its caller's (its threads' or its GPUs' share of the runner's, a parent's, a session's). The input's `memory_gib` keyword replaces it, at most the caller's. None: not known. |
| `device_memory_gib` |  | Memory granted on each GPU (GiB): the GPU's, at most a subprogram's parent's. The input's `device_memory_gib` keyword replaces it, at most that. None: not known or no GPU granted. |
| `plan` |  | The runner's plan of this input, when it made one, so the program need not plan again; exactly what `program.plan(input)` returned. |
| `progress` |  | Where the program reports what it is doing while it runs, if the caller listens; None when nobody does, so a program checks it before building an event. Call it with a small JSON object, the program's own (qcopt: one per step, `{"event": "step", "step": 12, "energy": ...}` in qcdata's units); the caller receives it with `"path"` added, the program names from the caller's input down to this one. It may be called from several threads. Nothing is stored. |

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `threads` | `int \| None` | The calculation's thread count. | `None` |
| `gpus` | `Sequence[str]` | GPU identifiers granted. | `()` |
| `memory_gib` | `float \| None` | Host memory granted (GiB). | `None` |
| `device_memory_gib` | `float \| None` | Memory granted on each GPU (GiB). | `None` |
| `timeout` | `float \| None` | Seconds the calculation may run, from now. | `None` |
| `plan` | `Plan \| None` | The runner's plan of the input. | `None` |
| `scratch` | `Path \| None` | A directory the calculation may write to, kept afterwards; None: a temporary one made on first use of `scratch`. | `None` |
| `runner` | `_Subprograms \| None` | What runs subprograms (a runner, or in a worker its client); None: the default runner. | `None` |
| `progress` | `ProgressCallback \| None` | Where the program's progress events go; None: nowhere. | `None` |

### `timeout: float | None`

Seconds the calculation has left, if the caller set a limit.

A program that starts processes kills them when it runs out and fails with kind `timeout`; one that loops (SCF cycles, optimizer steps) checks it. The runner kills a program in a worker process when it runs out, but cannot stop one in its own process: there the limit is the program's to honour, and the runner only refuses to start its subprograms afterwards (`ctx.compute`, `ctx.session` and the session's requests fail with kind `timeout`). Subprograms get what is left. A calculation that is cancelled while it runs (`future.cancel()` on a submitted one) has no time left: 0.

### `scratch: Path`

A directory the calculation may write to, made on first use.

A temporary directory made here is removed when the runner's call returns, or in a worker process that is killed (a timeout, a cancel) when its client lets it go; a program called directly with `RunContext()` removes it itself (or uses its own temporary directory). With `QCCOMPUTE_KEEP_SCRATCH` set (`KEEP_SCRATCH`), every one is kept, for debugging.

### `stop_requested() -> bool`

Whether the caller asked this calculation to stop (`runner.stop(future)`).

A program that works in steps (an optimizer, a path search, a dynamics run) checks it where it can end cleanly, before each step, and ends there: its output is a failure of kind `stopped` holding what it reached (a search's frames so far), raised as for any failure (`ProgramError(out.error, output=out)`). The request covers the whole calculation, its subprograms included: a program whose subprogram stopped stops too, with kind `stopped`. A program with no steps need not check. The runner never stores a stopped output. A cheap check (a flag, or in a worker a file's existence): call it every step.

### `device_ordinals() -> list[int]`

The granted GPUs as CUDA device ordinals in this process, in grant order.

A program selects its devices with these (`torch.device("cuda", i)`, `cudaSetDevice(i)`), so every program maps a grant alike:

- When this process's `CUDA_VISIBLE_DEVICES` is set, a GPU's ordinal is its position there. A worker process is started with `CUDA_VISIBLE_DEVICES` set to its grant, so its GPUs are 0, 1, ...; in the runner's process GPU `"2"` of `CUDA_VISIBLE_DEVICES=1,2` is ordinal 1. UUIDs (`GPU-...`, `MIG-...`) match by value or unique prefix.
- When it is unset, an index is its own ordinal, and a UUID is the index `nvidia-smi` gives it. `nvidia-smi` numbers GPUs in PCI bus order, so a runner that lists them with it sets `CUDA_DEVICE_ORDER=PCI_BUS_ID` (unless set), for CUDA to number them alike. A process that starts CUDA before it makes its runner sets that itself.

Returns:

| Type | Description |
| --- | --- |
| `list[int]` | One ordinal per granted GPU; empty when none is granted. |

Raises:

| Type | Description |
| --- | --- |
| `ProgramError` | Kind `environment`: a granted GPU is not one this process can see. |

### `cleanup() -> None`

Remove the scratch directory if this context made it (runners call this).

Kept when `QCCOMPUTE_KEEP_SCRATCH` is set (`KEEP_SCRATCH`).

### `compute(inputs: Any, /, *, raise_exc: bool = True) -> Any`

```python
compute(inputs: ProgramInput | FileInput, /, *, raise_exc: bool = True) -> ProgramOutput[Any, Data]
```

```python
compute(inputs: Sequence[ProgramInput | FileInput], /, *, raise_exc: bool = True) -> list[ProgramOutput[Any, Data]]
```

Run subprograms under this calculation's thread count, as `Runner.compute` does.

One gets this calculation's threads unless it sets `threads` (at most these); a list shares them, and never more run at once than this calculation holds, however many threads of the program call. Failures raise as from `qccompute.compute`: `qcdata.ProgramError` for one input, `qcdata.ProgramErrors` for a list; `raise_exc=False` returns them in place. A subprogram's failure that the program lets escape fails it with kind `program` and the subprogram's error as `cause`.

Every program a subprogram's input names must be named by this calculation's input, among its subprograms (recursively), so that the run's identities cover every program it used; another is refused, whatever `raise_exc`, and the calculation fails with that refusal (kind `input`, code `unnamed_subprogram`) whatever the program returns or raises afterwards.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `inputs` | `Any` | One input, or a list of independent inputs. | *required* |
| `raise_exc` | `bool` | Raise for failures; False returns failed outputs. | `True` |

Returns:

| Type | Description |
| --- | --- |
| `Any` | The output, or the outputs in input order. |

Raises:

| Type | Description |
| --- | --- |
| `ProgramError` | A subprogram failed (with `raise_exc`); or kind `input`, code `unnamed_subprogram`: the input does not name the program. |
| `ProgramErrors` | Some subprograms of a list failed (with `raise_exc`). |

### `session(spec: ProgramInput | ProgramSpec, structure: Structure | None = None, *, threads: int | None = None, calctypes: Iterable[CalcType | str] | None = None) -> Session`

Open a session of a subprogram under this calculation's thread count.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `spec` | `ProgramInput \| ProgramSpec` | The subprogram's input, or its spec with `structure`. | *required* |
| `structure` | `Structure \| None` | With a spec: the atoms, charge, multiplicity and first geometry. | `None` |
| `threads` | `int \| None` | The session's thread count, at most this calculation's (a program running 8 tasks side by side on 16 threads gives each session 2), which its host memory follows; None: the input's `threads` keyword, else this calculation's whole count. Its requests run under both. | `None` |
| `calctypes` | `Iterable[CalcType \| str] \| None` | The calctypes the session may run (see `session_calctypes`). | `None` |

Returns:

| Type | Description |
| --- | --- |
| `Session` | The session; close it (or use it as a context manager) when done. It may be |
| `Session` | called from several threads at once: the runner serializes sessions of |
| `Session` | programs that are not thread-safe. |

Raises:

| Type | Description |
| --- | --- |
| `ProgramError` | The program refuses the input; or kind `input`, code `unnamed_subprogram`: this calculation's input does not name it (see `compute`). |

## `qccompute.program.Capabilities`

What a program can do and how it may be run.

Attributes:

| Name | Type | Description |
| --- | --- | --- |
| `calctypes` | `frozenset[CalcType]` | The calculation types it computes. |
| `methods` | `dict[str, frozenset[CalcType]] \| None` | The methods it implements, each with the calctypes it computes, if it can list them (GFN-FF has no Hessian where GFN2 has one). |
| `sessions` | `bool` | Whether it implements `SessionProgram.open_session`. |
| `batches` | `bool` | Whether it implements `BatchProgram.compute_batch`. |
| `in_process` | `bool` | Whether it may run in the runner's own process (it neither writes to the process's stdout/stderr file descriptors nor changes process-global state); otherwise the runner uses a worker process. A program whose input names subprograms may raise its own BLAS and OpenMP pools (held at 1) up to its thread count, only while none of its subprograms runs, restoring them before it returns. |
| `thread_safe` | `bool` | Whether separate calculations and sessions may run concurrently in threads of one process (the program releases the GIL and shares no mutable state); the runner then runs them side by side in threads instead of one at a time. |

Whether a calculation uses GPUs is its plan's (`Resources.gpus`), not a capability: a program whose subprograms use GPUs plans theirs.

## `qccompute.program.Plan`

A calculation planned but not run.

Attributes:

| Name | Type | Description |
| --- | --- | --- |
| `resolved` | `Resolved` | The settings with every `"auto"` replaced, and why; exactly what the run's `ProgramOutput.resolved` will hold. |
| `resources` | `Resources` | The GPUs the calculation needs, which the runner grants, and its memory, informational. A program with subprograms gives the largest over its subprograms' plans. |
| `warnings` | `list[ProgramWarning]` | What the program would warn about. |
| `record` | `dict[str, Any]` | The program's own detail of the plan (a placement, arithmetic and memory plan), shaped like a run's record. |

## `qccompute.program.Resources`

What one calculation asks of the machine, besides threads.

Programs don't suggest thread counts: a calculation's threads are its `threads` keyword, else its caller's whole count (the docs' Threads page). The runner grants the GPUs asked for, whole. Memory is informational: the runner records it in the plan and never schedules or caps by it (qc\* makes no memory estimates). What memory a calculation is granted is in `RunContext`: `memory_gib` and `device_memory_gib`.

Attributes:

| Name | Type | Description |
| --- | --- | --- |
| `memory_gib` | `float \| None` | Host memory the calculation expects to use (GiB), if known; informational, not scheduled. |
| `gpus` | `int` | GPUs the calculation uses: the runner grants this many (a program whose subprograms use GPUs plans theirs). A program in a worker sees only those granted. |
| `device_memory_gib` | `float \| None` | Memory per GPU the calculation expects to use (GiB), if known; informational, not scheduled. |

## `qccompute.program.FunctionProgram(name: str, energy_gradient: Callable[..., tuple[float, Any]], hessian: Callable[..., Any] | None = None, *, version: str | None = None, takes_input: bool = False, settings: Mapping[str, Any] | None = None)`

A program made of Python functions of the positions.

For a model surface, an ML potential in a script, or teaching: the smallest complete program. Its keywords are the shared `threads` (its thread count; the runner holds the BLAS pools at it), the shared `accuracy`, which it records as met, since the functions converge nothing (`{"target", "thresholds": {}, "estimate"}` with an estimate of 0.0 per target, as qcdata's conventions give), and the settings it declares; any other keyword is an `unknown_key` input error. It runs in process and is thread-safe::

```text
def morse(x):  # positions (bohr, n x 3) -> energy (Eh), gradient (Eh/bohr)
    ...
    return energy, gradient

qccompute.register_program(FunctionProgram("morse", morse))
out = qccompute.compute(ProgramInput(program="morse", calctype="gradient",
                                     structure=h2))
```

With `takes_input=True` the functions also get the input, so one program serves any molecule and setting: `energy_gradient(positions, inp)` reads the symbols, charge, multiplicity, model and keywords (an engine over a library's calculator). Without it they get the positions alone and the program ignores the model.

An exception from a function is a failed calculation of kind `internal`, with the function's traceback in the failed output; a `qcdata.ProgramError` it raises (kind `input` for a setting's value it refuses) is the calculation's failure.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `name` | `str` | The program's name, as in `ProgramInput.program`. | *required* |
| `energy_gradient` | `Callable[..., tuple[float, Any]]` | Positions (bohr, n\_atoms x 3), and with `takes_input` the input, to the energy (Eh) and the gradient (Eh/bohr, n\_atoms x 3). | *required* |
| `hessian` | `Callable[..., Any] \| None` | The same arguments to the Hessian (Eh/bohr^2, 3 n\_atoms x 3 n\_atoms); without it the program computes energies and gradients only. | `None` |
| `version` | `str \| None` | The program's version and numerics identity, for provenance and the store. None: a digest of the functions (`fn-` and 16 hex digits), taken on each use, of their code, constants, defaults, closures and the module globals they read, recursing into the Python functions they call. Editing a function or a value it reads (an energy scale) changes it, so a store never serves results of the old function. An object the functions use that is not plain data (an ML model) counts by its type and attributes; give `version` when that is not enough (a model's checksum). | `None` |
| `takes_input` | `bool` | Call the functions with the input after the positions. | `False` |
| `settings` | `Mapping[str, Any] \| None` | The JSON Schema of the keywords the functions read (an object schema; its `properties` name them, with `x-unit`, `x-tier` and `x-concern` as for any program). Needs `takes_input`: a keyword the functions never see would change nothing. The program refuses keys it does not name; checking their values is the functions' (or `qccompute.testing`'s, against the schema). | `None` |

Raises:

| Type | Description |
| --- | --- |
| `ValueError` | `settings` without `takes_input`, or naming `accuracy` or `threads`, which every FunctionProgram accepts. |

### `version() -> str`

The version given, else the digest of the functions as they are now.

### `numerics(spec: Any = None) -> str`

The numerics identity: the version (by default the functions' digest).

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `spec` | `Any` | The input or subprogram spec; the functions are the same for all. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `str` | The identity. |

### `capabilities() -> Capabilities`

Energies and gradients (and Hessians with a Hessian function).

### `settings_schema(calctype: CalcType) -> dict[str, Any]`

The settings declared, and the shared `accuracy` and `threads`.

### `record_schema(calctype: CalcType) -> dict[str, Any]`

The shared `accuracy`, when a target is given.

### `plan(inp: ProgramInput) -> Plan`

Check the input: a structure, a supported calctype, keywords it knows.

The resolved settings are the keywords given. An `accuracy` target is met: the plan's record holds the record key `accuracy`, which the run records.

Raises:

| Type | Description |
| --- | --- |
| `ProgramError` | Kind `input` (`unknown_key`; `threads` that is not a positive integer; a malformed `accuracy`, `no_effect` for one with no target; no structure) or `unsupported`. |

### `compute(inp: ProgramInput, ctx: RunContext | None = None) -> ProgramOutput[ProgramInput, Data]`

Evaluate the functions at the input's structure.

Raises:

| Type | Description |
| --- | --- |
| `ProgramError` | The input is refused, or a function raised (kind `internal`; the failed output holds its traceback). |

## `qccompute.program.ComputeSession(compute: Callable[..., Any], inp: ProgramInput, calctypes: Iterable[CalcType | str] | None = None, *, program_version: str)`

A session over compute, for programs without sessions of their own.

Each request becomes the session's input at the new positions and calctype, computed by `compute`: a runner's `compute` (one input raises `qcdata.ProgramError` on failure; a list with `raise_exc=False` returns failed outputs in place). A runner computes `compute_many`'s requests as a list, side by side, sharing the session's thread count. It keeps no history: every request starts fresh (`warm_start` false), so `lineage`, `seed` and `commit` change nothing. A request's `accuracy` becomes the `accuracy` keyword of the input it computes, replacing the session input's own; the program records it as it records the keyword (a program with no convergence settings, as met). A `hessian` result without a gradient is completed by a gradient calculation.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `compute` | `Callable[..., Any]` | Computes one input, or a list with `raise_exc=False`. | *required* |
| `inp` | `ProgramInput` | The program, model, keywords and structure; its geometry and calctype are the defaults of a request. | *required* |
| `calctypes` | `Iterable[CalcType \| str] \| None` | The calctypes the session may run (see `session_calctypes`; by default energy, gradient and Hessian, which the program may still refuse). | `None` |
| `program_version` | `str` | The program's version (`program.version()`), the session's from its opening. | *required* |

### `input_data: ProgramInput`

The input the session was opened with.

### `compute(positions: np.ndarray | None = None, calctype: CalcType | str | None = None, *, accuracy: Accuracy | float | None = None, lineage: Lineage = None, outputs: Iterable[str] = (), seed: Iterable[Lineage] = (), commit: bool = True) -> Frame`

Evaluate one geometry; see `Session.compute`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `positions` | `ndarray \| None` | Atomic positions (bohr); None: the input's own. | `None` |
| `calctype` | `CalcType \| str \| None` | `energy`, `gradient` or `hessian`; None: the input's. | `None` |
| `accuracy` | `Accuracy \| float \| None` | The input's `accuracy` keyword for this request (a number targets the calctype's highest derivative); None: the input's own. | `None` |
| `lineage` | `Lineage` | Ignored: a stateless session keeps no history. | `None` |
| `outputs` | `Iterable[str]` | Not supported; must be empty. | `()` |
| `seed` | `Iterable[Lineage]` | Ignored, like `lineage`. | `()` |
| `commit` | `bool` | Ignored, like `lineage`. | `True` |

Returns:

| Type | Description |
| --- | --- |
| `Frame` | The evaluation. |

Raises:

| Type | Description |
| --- | --- |
| `ProgramError` | The calculation failed, or outputs were requested. |

### `compute_many(requests: Sequence[Request]) -> list[Frame]`

Evaluate many geometries in one call to compute.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `requests` | `Sequence[Request]` | The evaluations. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `list[Frame]` | One frame per request, in order. |

Raises:

| Type | Description |
| --- | --- |
| `ProgramErrors` | Some requests failed; `results` holds every frame. |

### `reset(lineage: Lineage = ...) -> None`

Nothing to reset: a stateless session keeps no history.

### `plan() -> Plan`

Not known to a stateless session: the input's keywords, unresolved.

### `close() -> None`

Close the session.

## `qccompute.program.register_program(program: Program) -> None`

Make a program findable by name in this process, ahead of installed ones.

For programs that are not installed packages: in tests, notebooks and scripts. Runners in this process find it through `find_program`, and so do the subprograms of a program in a worker process (geomeTRIC's gradients), which run back in this process. A registered program that itself runs in a worker process (`in_process=False`, or a runner with `isolation="process"`) reaches it as a top-level attribute of an importable module when it is one, else pickled: its class and what it holds must then be importable in the worker (nothing defined in the script being run, no lambdas or closures), or running it there fails with kind `environment`, saying so.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `program` | `Program` | An object implementing `Program`. | *required* |

Raises:

| Type | Description |
| --- | --- |
| `TypeError` | The object does not implement `Program`, or is a class. |

## `qccompute.program.unregister_program(name: str) -> None`

Forget a program added with `register_program`; installed programs stay.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `name` | `str` | The program's name. | *required* |

## `qccompute.program.find_program(name: str) -> Program | None`

The program of this name: registered in this process, else installed.

Installed programs are read from the `qccompute.programs` entry points and loaded once per process.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `name` | `str` | The program's name, as in `ProgramInput.program`. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Program \| None` | The program object, or None if none is registered or installed. |

Raises:

| Type | Description |
| --- | --- |
| `TypeError` | The installed object does not implement `Program`, or is a class. |

## `qccompute.program.available_programs() -> list[str]`

Names of the programs qccompute can find, without loading any.

The programs registered in this process and those installed packages offer under the `qccompute.programs` entry points. A package may offer a program whose executable is not on this machine (qccodec offers every external program it has an adapter for: ORCA, Psi4, TeraChem, ...); running it then fails with kind `environment`. An external program's `numerics` says `not installed` when its executable cannot be found.

Returns:

| Type | Description |
| --- | --- |
| `list[str]` | The names, sorted. |

## `qccompute.program.numerics_of(program: Program, spec: ProgramSpec | FileInput) -> str`

A program's numerics identity for a spec: `program.numerics(spec)`, else its version.

`numerics(spec) -> str` is optional in the protocol: a string that changes whenever the program's results for an unchanged input may change (a numerics epoch the program bumps; an external program: its executable's sha256; an ML potential: its model's checksum). It takes the spec (an input, or a subprogram's `ProgramSpec`), so a program of several methods can give each its own. A store files every run under the identities of the programs that made it, and a runner reuses a run only when they are those it would run now.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `program` | `Program` | The program. | *required* |
| `spec` | `ProgramSpec \| FileInput` | The input, or the subprogram's spec, it would run. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `str` | The identity. |

## `qccompute.program.capabilities_of(program: Program) -> Capabilities`

A program's capabilities, validated: it may return a mapping or any object.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `program` | `Program` | The program. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Capabilities` | Its `Capabilities`. |

## `qccompute.program.plan_of(program: Program, inp: ProgramInput) -> Plan`

A program's plan for an input, validated: it may return a mapping or any object.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `program` | `Program` | The program. | *required* |
| `inp` | `ProgramInput` | The input. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Plan` | The `Plan`. |

Raises:

| Type | Description |
| --- | --- |
| `ProgramError` | The input cannot run. |

## `qccompute.testing.check_program(program: Program, inputs: Sequence[ProgramInput], *, energy_tol: float = 1e-08) -> list[str]`

Check that a program meets the AFH program contract.

The program is registered while the checks run, so a program with subprograms called directly (`ctx=None`) reaches itself through `qccompute.compute`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `program` | `Program` | The program object (what its `qccompute.programs` entry point loads). | *required* |
| `inputs` | `Sequence[ProgramInput]` | Small inputs the program can compute quickly, covering the calctypes to check; the first one also exercises the thread grant, sessions and batches. | *required* |
| `energy_tol` | `float` | Tolerance (Eh) for energy components adding up and for sessions and batches agreeing with plain computes. | `1e-08` |

Returns:

| Type | Description |
| --- | --- |
| `list[str]` | The names of the checks that ran. |

Raises:

| Type | Description |
| --- | --- |
| `ConformanceError` | One or more checks failed; the message lists all of them. |
