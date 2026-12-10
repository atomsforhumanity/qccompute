# Running

`qccompute.compute`, `qccompute.submit` and `qccompute.session` are the methods of the default runner. A `Runner` of your own takes a share of the machine; see the [guide](<https://qccompute.docs.afh.org/0.23/index.md>).

## `qccompute.runner.compute(inputs: Input | Sequence[Input], *, store: Store | None = None, timeout: float | None = None, rerun: bool = False, tags: Sequence[str] = (), meta: Mapping[str, Any] | None = None, raise_exc: bool = True, progress: ProgressCallback | None = None) -> Output | list[Output]`

```python
compute(inputs: Input, *, store: Store | None = None, timeout: float | None = None, rerun: bool = False, tags: Sequence[str] = (), meta: Mapping[str, Any] | None = None, raise_exc: bool = True, progress: ProgressCallback | None = None) -> Output
```

```python
compute(inputs: Sequence[Input], *, store: Store | None = None, timeout: float | None = None, rerun: bool = False, tags: Sequence[str] = (), meta: Mapping[str, Any] | None = None, raise_exc: bool = True, progress: ProgressCallback | None = None) -> list[Output]
```

Run one input or a list on this machine: `Runner.compute` of the default runner.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `inputs` | `Input \| Sequence[Input]` | One input, or a list of them (of any programs). | *required* |
| `store` | `Store \| None` | See `Runner.compute`. | `None` |
| `timeout` | `float \| None` | See `Runner.compute`. | `None` |
| `rerun` | `bool` | See `Runner.compute`. | `False` |
| `tags` | `Sequence[str]` | See `Runner.compute`. | `()` |
| `meta` | `Mapping[str, Any] \| None` | See `Runner.compute`. | `None` |
| `raise_exc` | `bool` | See `Runner.compute`. | `True` |
| `progress` | `ProgressCallback \| None` | See `Runner.compute`. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `Output \| list[Output]` | The output, or the outputs in input order. |

Raises:

| Type | Description |
| --- | --- |
| `ProgramError` | The calculation failed; `output` is the failed output. |
| `ProgramErrors` | Some calculations of a list failed. |

## `qccompute.runner.submit(inp: Input, *, store: Store | None = None, timeout: float | None = None, rerun: bool = False, tags: Sequence[str] = (), meta: Mapping[str, Any] | None = None, progress: ProgressCallback | None = None) -> Future[Output]`

Start one calculation on this machine: `Runner.submit` of the default runner.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `inp` | `Input` | The input. | *required* |
| `store` | `Store \| None` | See `Runner.compute`. | `None` |
| `timeout` | `float \| None` | See `Runner.compute`. | `None` |
| `rerun` | `bool` | See `Runner.compute`. | `False` |
| `tags` | `Sequence[str]` | See `Runner.compute`. | `()` |
| `meta` | `Mapping[str, Any] \| None` | See `Runner.compute`. | `None` |
| `progress` | `ProgressCallback \| None` | See `Runner.compute`. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `Future[Output]` | A future of the output; `result()` raises `qcdata.ProgramError` for a |
| `Future[Output]` | failed calculation, and `cancel()` ends it even while it runs (see |
| `Future[Output]` | `Runner.submit`). |

## `qccompute.runner.session(inp: ProgramInput, calctypes: Iterable[CalcType | str] | None = None, *, threads: int | None = None, progress: ProgressCallback | None = None) -> Session`

Open a session on this machine: `Runner.session` of the default runner.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `inp` | `ProgramInput` | The program, model, keywords, structure, and the default calctype. | *required* |
| `calctypes` | `Iterable[CalcType \| str] \| None` | The calctypes the session may run. | `None` |
| `threads` | `int \| None` | See `Runner.session`. | `None` |
| `progress` | `ProgressCallback \| None` | See `Runner.session`. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `Session` | The session. |

## `qccompute.runner.Runner(threads: int | None = None, gpus: Literal['auto'] | Sequence[str] = 'auto', isolation: Literal['auto', 'process'] = 'auto')`

Runs programs on a share of this machine: one input, a list, or a session.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `threads` | `int \| None` | The runner's thread count: the most threads its calculations run at once, and what a calculation that sets no `threads` gets. None: `OMP_NUM_THREADS` if set (a dispatcher's choice), else every core this process may use (its affinity and cgroup quota). | `None` |
| `gpus` | `Literal['auto'] \| Sequence[str]` | GPUs it may use: `"auto"` for every visible GPU (`CUDA_VISIBLE_DEVICES` or `nvidia-smi`, see `visible_gpus`), or a list of device identifiers as for `CUDA_VISIBLE_DEVICES`; `()` for none. With `"auto"` and `CUDA_VISIBLE_DEVICES` unset, the runner sets `CUDA_DEVICE_ORDER=PCI_BUS_ID` (unless set), so CUDA numbers the GPUs as `nvidia-smi` does. A calculation gets whole GPUs. | `'auto'` |
| `isolation` | `Literal['auto', 'process']` | `"auto"` runs programs in this process unless they cannot share it (`in_process=False`), which run in worker processes; `"process"` runs every program in a worker process, so a crash ends only the worker. | `'auto'` |

A runner never changes a number: it hands each calculation its thread count, GPUs and memory (`qccompute.program.RunContext`) and the program decides. It never runs more threads at once than its own count; work beyond it waits its turn (the docs' Threads page). Close a runner (or use it as a context manager) to stop its worker processes.

### `gpus: tuple[str, ...]`

The GPUs this runner uses (found on first use for `"auto"`).

### `close() -> None`

Stop this runner's worker processes; it cannot run in workers afterwards.

Submitted calculations that have not started are cancelled, and so is work waiting for the runner's threads. A worker still running a calculation (from another thread) is killed with every process it started; that calculation fails with kind `environment`.

### `identities(inp: Input) -> dict[str, str]`

The numerics identity of the input's program and of every subprogram.

`{name: numerics}`, by name, recursively through the subprograms' own subprograms, from the programs this runner would run now, each asked with its own spec (`qccompute.program.numerics_of`). A program named with several specs gets its distinct identities sorted and joined by `";"` (`"gfn2:5;gxtb-2.0.1:7"`), so the map stays `{program: string}`. A program that is not installed is left out.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `inp` | `Input` | The input. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `dict[str, str]` | The identities the runner sets on the input's output |
| `dict[str, str]` | (`execution.identities`), and a store files its run under. |

### `compute(inputs: Input | Sequence[Input], *, store: Store | None = None, timeout: float | None = None, rerun: bool = False, tags: Sequence[str] = (), meta: Mapping[str, Any] | None = None, raise_exc: bool = True, progress: ProgressCallback | None = None) -> Output | list[Output]`

```python
compute(inputs: Input, *, store: Store | None = None, timeout: float | None = None, rerun: bool = False, tags: Sequence[str] = (), meta: Mapping[str, Any] | None = None, raise_exc: bool = True, progress: ProgressCallback | None = None) -> Output
```

```python
compute(inputs: Sequence[Input], *, store: Store | None = None, timeout: float | None = None, rerun: bool = False, tags: Sequence[str] = (), meta: Mapping[str, Any] | None = None, raise_exc: bool = True, progress: ProgressCallback | None = None) -> list[Output]
```

Run one input, or a list of independent inputs side by side.

Every input is planned first: an input its program refuses fails at once, without running. One calculation gets the runner's whole thread count unless it sets `threads`; a list shares it, each input getting the count divided by the inputs that run (store hits don't count), and inputs of a program with batches go to it together in one call. Work beyond the runner's count waits its turn. The docs' Threads page explains the rules.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `inputs` | `Input \| Sequence[Input]` | One input, or a list of them (of any programs). | *required* |
| `store` | `Store \| None` | Look each input up first and return a reusable stored output; store every output that ran, with the identities of the programs that made it (`identities`). A stored run is reused only when its identities are those of the programs the runner would run now: a success always, a failure only when the input determines it (kind `input`, `unsupported` or `convergence`, or `program` with such a cause); `rerun=True` runs past it. | `None` |
| `timeout` | `float \| None` | Seconds each calculation may run, from when it starts; past it, the calculation fails with kind `timeout`. Programs that start processes enforce it, and the runner kills programs in worker processes. In this process it is the program's to honour (`ctx.timeout`): the runner cannot stop a thread, and only starts none of its subprograms after it. For a hard limit on any program, use `isolation="process"`. | `None` |
| `rerun` | `bool` | Run even when the store has a reusable output. | `False` |
| `tags` | `Sequence[str]` | Tags for every key computed or reused (needs `store`). | `()` |
| `meta` | `Mapping[str, Any] \| None` | Metadata stored with each run (needs `store`). | `None` |
| `raise_exc` | `bool` | Raise for failures (after every input of a list ran); False returns failed outputs in place. | `True` |
| `progress` | `ProgressCallback \| None` | Called with the events programs emit while they run (qcopt: one per step): small JSON objects, each with `"path"`, the program names from the input down to the program that emitted it (a subprogram's events come through its parent). It may be called from several threads at once, and must be quick; an exception it raises is a warning. Stored outputs emit nothing; nothing is stored. A list's events do not say which input they are from: `submit` each input with a callable of its own for that. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `Output \| list[Output]` | The output, or the outputs in input order. |

Raises:

| Type | Description |
| --- | --- |
| `ProgramError` | The calculation failed; its `output` is the failed output, with partial results and logs. |
| `ProgramErrors` | Some calculations of a list failed; `results` holds every output in input order. |
| `RuntimeError` | Called from a thread that is running a calculation or a session request (a program uses `ctx.compute`). |

### `submit(inp: Input, *, store: Store | None = None, timeout: float | None = None, rerun: bool = False, tags: Sequence[str] = (), meta: Mapping[str, Any] | None = None, progress: ProgressCallback | None = None) -> Future[Output]`

Start one calculation and return at once: a future of its output.

For workflows whose next calculations depend on earlier ones (per reaction, a transition-state search, then the IRC from its saddle, then both ends minimized): submit each calculation when its inputs are known, and the next as each future finishes (`concurrent.futures.wait`, `as_completed` or `add_done_callback`).

A stored output, or an input its program refuses, resolves the future before this returns. The others start in the order submitted, as the runner's threads allow: a calculation without a `threads` keyword takes all of them, so to run many at once, set `threads` (usually 1) on each input (the docs' Threads page). A calculation never waits on a future itself: a program runs its subprograms through `ctx.compute`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `inp` | `Input` | The input. | *required* |
| `store` | `Store \| None` | See `compute`. | `None` |
| `timeout` | `float \| None` | See `compute`; counted from when the calculation starts. | `None` |
| `rerun` | `bool` | See `compute`. | `False` |
| `tags` | `Sequence[str]` | See `compute`. | `()` |
| `meta` | `Mapping[str, Any] \| None` | See `compute`. | `None` |
| `progress` | `ProgressCallback \| None` | See `compute`; the calculation's events, from the threads that run it. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `Future[Output]` | The future: its `result()` is the output, or raises |
| `Future[Output]` | `qcdata.ProgramError` with the failed output, as `compute` does. |
| `Future[Output]` | `future.cancel()` cancels the calculation even while it runs: a |
| `Future[Output]` | waiting one never starts; a running one in a worker process is killed |
| `Future[Output]` | with every process it started, and one in this process ends at its next |
| `Future[Output]` | look at `ctx.timeout` (which reads 0) and starts no more subprograms, |
| `Future[Output]` | as for a timeout. A cancelled calculation's output is never stored. |

Raises:

| Type | Description |
| --- | --- |
| `RuntimeError` | Called from a thread that is running a calculation or a session request. |

### `stop(future: Future[Output]) -> bool`

Ask a submitted calculation to stop at its next step, keeping what it reached.

The program sees the request as `ctx.stop_requested()` (in a worker process too), ends at its next step and returns its partial output (a search's frames so far) as a failure of kind `stopped`: `future.result()` raises `qcdata.ProgramError` with it as `output`. The request covers the calculation's subprograms, and one that has not started yet stops at its first step. A program with no steps runs to its end. A stopped output is never stored. Unlike `future.cancel()`, which discards the calculation, a stop keeps what it reached.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `future` | `Future[Output]` | A future from `submit`. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | Whether the request was made: False once the calculation is done. |

Raises:

| Type | Description |
| --- | --- |
| `ValueError` | The future is not one `submit` made. |

### `session(inp: ProgramInput, calctypes: Iterable[CalcType | str] | None = None, *, threads: int | None = None, progress: ProgressCallback | None = None) -> Session`

Open a session: one program and molecule at many geometries.

A program with sessions of its own (`capabilities().sessions`) opens one, pinned to the input's settings and warm-started between geometries: in this process it is the program's own session, behind a thin wrapper that counts its requests' threads. Programs in worker processes give a session over the worker's pipe, with the same methods; sessions of a program on a GPU share its worker there. For any other program the session runs each geometry through `compute`, from scratch (`record["warm_start"]` is false): it is a convenience, not a speed-up.

The session's thread count is `threads`, else its input's `threads` keyword, else the runner's whole count (1 for a session given GPUs). Each request runs on it: the requests of a `compute_many`, and requests from several threads at once, share it. An open session that computes nothing holds no threads. A session gets the GPUs its plan asks for.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `inp` | `ProgramInput` | The program, model, keywords and structure; its calctype and geometry are the defaults of a request. | *required* |
| `calctypes` | `Iterable[CalcType \| str] \| None` | The calctypes the session may run (default: everything the method supports; declaring narrows it). | `None` |
| `threads` | `int \| None` | The session's thread count (at most the runner's). | `None` |
| `progress` | `ProgressCallback \| None` | Called with the events the program emits while the session runs requests; see `compute`. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `Session` | The session; use it as a context manager, or close it. |

Raises:

| Type | Description |
| --- | --- |
| `ProgramError` | The program is not installed or rejects the input. |

## `qccompute.runner.Store`

What a runner needs of a calculation store (`qcstore.Store` implements it).

A key names a calculation: `qcdata.calculation_key(inp)`, the input as given. Which code produced a run's numbers is kept apart from the key, as the run's identities: `{program: numerics}` for the input's program and every subprogram it names, which the runner sets on every output it returns (`output.execution.identities`).

### `key(inp: Input) -> str`

The key of an input.

### `get(key: str, identities: Mapping[str, str]) -> Output | None`

The preferred run of a key made with exactly these identities, if any.

### `put(output: Output, *, tags: Sequence[str] = (), meta: Mapping[str, Any] | None = None) -> str`

Store a run under its input's key and `output.execution.identities`.

### `tag(key: str, *tags: str) -> None`

Add tags to a key.

## `qccompute.runner.default_runner() -> Runner`

The runner of `qccompute.compute`: this machine, made on first use.

It shares every core this process may use and every visible GPU (each calculation gets the threads it asks for: 1 unless its input or program says more), runs programs in this process unless they cannot share it, and closes its workers at exit. It cannot be reconfigured; make a `Runner` for anything else.

## Workers

## `qccompute.worker.Worker(program: str, *, threads: int | None = None, gpus: Sequence[str] | None = None, environment: Mapping[str, str] | None = None)`

One program in a worker process of its own.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `program` | `str` | The program's name (an installed program) or `module:attribute`. | *required* |
| `threads` | `int \| None` | CPU threads the process's numerical libraries start with (the `THREAD_VARIABLES`, unless the environment sets them); each call's own threads come in its `ctx`, at which the worker holds the BLAS and OpenMP pools while the call runs. None: not set. | `None` |
| `gpus` | `Sequence[str] \| None` | GPUs the process sees (`CUDA_VISIBLE_DEVICES`); None: as this one. | `None` |
| `environment` | `Mapping[str, str] \| None` | More environment variables for the process. | `None` |

Raises:

| Type | Description |
| --- | --- |
| `ProgramError` | The worker did not start (kind `environment`, code `worker_died`): the program is not installed, or its import failed. |

### `alive: bool`

Whether the worker can take work.

### `version() -> str`

The program's version, from the worker's hello.

### `compute(inp: ProgramInput | FileInput, ctx: RunContext | None = None) -> ProgramOutput[Any, Data]`

Run one calculation in the worker.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `inp` | `ProgramInput \| FileInput` | The input. | *required* |
| `ctx` | `RunContext \| None` | The grant; its `timeout` is enforced by killing the worker, and the program's subprograms run within it. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `ProgramOutput[Any, Data]` | The successful output. |

Raises:

| Type | Description |
| --- | --- |
| `ProgramError` | The calculation failed (`output` is the failed output), timed out, or the worker died. |

### `compute_batch(inputs: Sequence[ProgramInput | FileInput], ctx: RunContext | None = None) -> list[ProgramOutput[Any, Data]]`

Run many calculations together in the worker; failures in place.

Raises:

| Type | Description |
| --- | --- |
| `ProgramError` | The worker died or timed out. |

### `plan(inp: ProgramInput) -> Plan`

The program's plan of an input.

Raises:

| Type | Description |
| --- | --- |
| `ProgramError` | The program refuses the input. |

### `session(inp: ProgramInput, calctypes: Iterable[CalcType | str] | None = None, ctx: RunContext | None = None, *, on_close: Callable[[], None] | None = None) -> WorkerSession | ComputeSession`

Open a session in the worker: the program's own, else one over compute.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `inp` | `ProgramInput` | The program, model, keywords, structure, and the default calctype. | *required* |
| `calctypes` | `Iterable[CalcType \| str] \| None` | The calctypes the session may run. | `None` |
| `ctx` | `RunContext \| None` | The session's grant. | `None` |
| `on_close` | `Callable[[], None] \| None` | Called when the session closes (a runner returns the worker to its pool). | `None` |

Returns:

| Type | Description |
| --- | --- |
| `WorkerSession \| ComputeSession` | The session. |

Raises:

| Type | Description |
| --- | --- |
| `ProgramError` | The program refuses the input, or the worker died. |

### `close() -> None`

Stop the worker: end of input closes its sessions and it exits.

A worker with a message in flight (a calculation running in another thread) is killed with every process it started, rather than waited for.

## `qccompute.worker.WorkerSession(worker: _Peer, key: str, inp: ProgramInput, program_version: str = '', on_close: Callable[[], None] | None = None, grant: RunContext | None = None)`

A session in another process; see `qccompute.program.Session`.

A program's own session in a worker, or, inside a worker, a subprogram's session in its client. Positions and results cross the pipe as shortest round-trip decimals (large arrays as `.npy` files), so they are bit for bit those of the session in process.

### `input_data: ProgramInput`

The input the session was opened with.

### `compute(positions: np.ndarray | None = None, calctype: CalcType | str | None = None, *, accuracy: Accuracy | float | None = None, lineage: Lineage = None, outputs: Iterable[str] = (), seed: Iterable[Lineage] = (), commit: bool = True) -> Frame`

Evaluate one geometry; see `qccompute.program.Session.compute`.

Raises:

| Type | Description |
| --- | --- |
| `ProgramError` | The evaluation failed (with its failed frame), or the worker died. |

### `compute_many(requests: Sequence[Request]) -> list[Frame]`

Evaluate many geometries; see `qccompute.program.Session.compute_many`.

Requests with non-finite positions fail here (the wire carries no NaN); the others run in the worker.

Raises:

| Type | Description |
| --- | --- |
| `ProgramErrors` | Some requests failed; `results` holds every frame. |

### `reset(lineage: Lineage = ...) -> None`

Forget one lineage's history (None: the default one); omitted: all.

### `plan() -> Plan`

The session's pinned plan.

### `close() -> None`

Close the session in the worker.

## `qccompute.serve`

The worker: one loop that hosts any program's sessions in its own process.

```text
python -m qccompute.serve mychem                  # stdin/stdout, one client
python -m qccompute.serve mychem --socket PATH    # a Unix socket, one client at a time
python -m qccompute.serve mychem --scratch DIR    # temporary scratch made in DIR
```

A `qccompute.worker.Worker` gives its worker a `--scratch` directory of its own and removes it when the worker ends, so a killed worker leaves no scratch behind.

A worker keeps a program alive between calls (warm starts, a live GPU context) and isolates it: a crash ends the worker, not its caller. The program is found by name (`qccompute.program.find_program`: registered in this process, else the `qccompute.programs` entry points), given as `module:attribute`, or as `pickle:PATH`, a file holding it pickled (a runner's, for a program registered in its process that no module holds). The loop uses only qcdata and the protocol, and knows nothing of the program beyond it. Design: `docs/design/program-interface.md`, "Workers".

Wire, one JSON message per line:

- The first line is the hello: `{"protocol": 1, "program", "version", "capabilities",   "array_files": true, "calls": true}`. `array_files` and `calls` say what the `options` message may turn on.
- Every message carries an `id`; replies are `{"id", "ok": true, "result"}` or `{"id", "ok": false, "error": ErrorInfo}`. `ok: false` is for the message itself (bad JSON, an unknown op or session, a failed open or plan); a failed calculation is a result: a failed Frame or ProgramOutput.
- Ops: `open {input, calctypes, ctx}` -\> `{"session", "program_version"}`; `compute   {session, positions, calctype, accuracy, lineage, outputs, seed, commit}` -\> Frame; `compute_many {session, requests}` -\> \[Frame\]; `reset {session, lineage}` (absent: every lineage; null: the default one); `plan {session}`, `{session, calctype}` or `{input}`; `close {session}`; `compute {input, ctx}` (a one-off) -\> ProgramOutput; `compute_batch {inputs, ctx}` -\> \[ProgramOutput\]; `lineages   {session}` where the session offers them; `options {array_dir, calls}`.
- `ctx` is `{threads, memory_gib, device_memory_gib, timeout, scratch_dir, gpus,   progress, stop_file, identities}`. The GPU is fixed when the worker is spawned, so `gpus` must be empty or match `CUDA_VISIBLE_DEVICES`. `stop_file` names a file whose existence asks the calculation to stop at its next step (`ctx.stop_requested()`): the client creates it while the message is in flight, and removes it after. While the message runs, the worker holds its BLAS and OpenMP pools at `threads` (at one thread for an input that names subprograms, whose grant it is). With `progress: true` the program's progress events (`ctx.progress`), each with its `path` from the worker's program down (`[]` for its own; a subprogram's name for one the worker ran itself), stream to the client while a message is in flight, as lines `{"id", "progress": event}` naming the message (for a session, each request's message); an event that is not JSON is dropped, with a note on stderr. A plain client never asks for them and never gets one.
- Numbers are shortest round-trip decimals, so positions and results cross bit for bit. No NaN or Infinity: a message holding one is refused, and a non-finite result becomes a failed frame (kind `numerical`, code `non_finite`).
- `options` sets what this connection uses; a plain JSON-lines client never sends it and gets neither:
- `array_dir`: a directory both sides can read and write (workers are local). An array field over 1 MiB, in a message either way, crosses as a `.npy` file there, with qcdata's pointer `{path, shape, dtype, sha256}` in its place (the format of a saved model's arrays); the reader checks it and deletes the file.
- `calls: true`: the client runs the subprograms of this worker's program (its `ctx.compute` and `ctx.session`) that the worker cannot run exactly as the client would, so they see the programs the client sees, registered ones included, and share its grant. The worker runs a call itself when every program its input names is found here with the `identities` the client gave in the message's `ctx`, may run in process, and its plan uses no GPU. While a message is in flight the worker may write call lines, `{"call", "op", ...}` with the ops above (`compute     {input}`, `compute_batch {inputs}`, `open {input, calctypes, ctx: {threads}}` and the session ops); the client answers each on stdin, `{"call", "ok", "result"}` or `{"call", "ok": false, "error"}`, in any order. Without it, subprograms run in the worker's own default runner.
- End of input closes every session and exits 0. After a reply whose error has the code `device_lost` (a GPU fault that poisoned the device context) the worker exits 3: nothing more can run in this process.

Hygiene: stdout carries protocol lines only. At start the worker writes the protocol to a dup of the original stdout and points file descriptor 1 at stderr, because CUDA, BLAS and other libraries print.

### `MessageError(message: str, kind: ErrorKind = ErrorKind.input, code: str | None = None)`

A message the worker cannot act on: an `ok: false` reply.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `message` | `str` | What is wrong with the message. | *required* |
| `kind` | `ErrorKind` | The error kind. | `input` |
| `code` | `str \| None` | A code refining the kind. | `None` |

#### `of(e: ProgramError) -> MessageError`

A program's refusal (of an open or a plan) as a message error.

### `Host(program: Program, array_dir: Path | None = None, scratch: Path | None = None)`

The sessions of one program in this process, and the ops on them.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `program` | `Program` | The program the worker hosts. | *required* |
| `array_dir` | `Path \| None` | Where array files cross (the `options` message sets it per connection); None: arrays cross inline. | `None` |

Attributes:

| Name | Type | Description |
| --- | --- | --- |
| `connection` | `_Connection \| None` | The client being served, through which the program's subprograms run when it asked for `calls`. |

#### `hello() -> dict[str, Any]`

The worker's first line: protocol, program, version, capabilities, options.

#### `handle(msg: dict[str, Any]) -> Any`

The result of one message: models, lists of them, or plain values.

Raises:

| Type | Description |
| --- | --- |
| `MessageError` | The message cannot be acted on. |

#### `answer(msg: dict[str, Any], key: str = 'id') -> str`

The reply line to one parsed message, under `key` (`id`, or `call`).

#### `op_options(msg: dict[str, Any]) -> dict[str, Any]`

Set this connection's array directory and calls; the options in effect.

#### `op_open(msg: dict[str, Any]) -> dict[str, str]`

Open a session; its id and the program's version.

#### `op_compute(msg: dict[str, Any]) -> Any`

A session's frame, or a one-off output for `input`.

#### `op_compute_batch(msg: dict[str, Any]) -> Any`

Outputs of many one-off inputs, computed together; failures in place.

#### `op_compute_many(msg: dict[str, Any]) -> Any`

A session's frames for many requests, in order.

#### `op_reset(msg: dict[str, Any]) -> None`

Forget one lineage (null: the default one), or every lineage when absent.

#### `op_lineages(msg: dict[str, Any]) -> Any`

The session's lineages with history, where the session offers them.

#### `op_plan(msg: dict[str, Any]) -> Any`

A session's plan, its input's plan at another calctype, or an input's plan.

#### `op_close(msg: dict[str, Any]) -> None`

Close a session.

#### `close_all() -> None`

Close every session, reporting (not raising) failures.

### `load_program(spec: str) -> Program`

The program a spec names.

A name (`find_program`), the object at `module:attribute`, or `pickle:PATH`: a file holding the program pickled, which a runner writes for a program registered in its process that no module holds (`qccompute.runner._worker_spec`).

Raises:

| Type | Description |
| --- | --- |
| `SystemExit` | No such program. |

### `serve(host: Host, lines: Iterable[str], write: Callable[[str], None]) -> int`

Answer every message of `lines` through `write`, after the hello.

Each call is one connection: its `options` start unset.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `host` | `Host` | The program's sessions. | *required* |
| `lines` | `Iterable[str]` | Message lines. | *required* |
| `write` | `Callable[[str], None]` | Writes one reply line (without its newline). | *required* |

Returns:

| Type | Description |
| --- | --- |
| `int` | The exit status: 0 at the end of input, `EXIT_DEVICE_LOST` after a |
| `int` | `device_lost` reply. |

### `main(argv: list[str] | None = None) -> int`

Run a worker; the exit status.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `argv` | `list[str] \| None` | Command-line arguments (default: `sys.argv`). | `None` |
