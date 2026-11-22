<!-- SPDX-License-Identifier: Apache-2.0 -->

# The Async Rust API

This note describes `apache-spark-connect-async`, an async Rust API for Spark Connect, and the core
that it shares with the synchronous API, `apache-spark-connect`. It covers the problem, the
design decisions and the gap each one closes, the layering, compatibility, a migration guide, and
prior art. The user guide is [The Async API](../../docs/async/index.md).

## Problem

The repository's Rust API was built as the engine of the `pyspark-client-rust` drop-in, and it is
shaped like PySpark: `docs/architecture.md` calls it "a synchronous Rust API shaped like
PySpark", the gate in `dev/design/acceptance.md` is PySpark's own Connect test suite, and most of
its API changes since the rewrite of SPARK-58960 came from PySpark parity work. That serves the
drop-in, but it shows in the Rust API in nine places. Each is listed with what the existing API
has at the base of this change.

1. **Every action blocks, on a hidden runtime.** Every action of `apache-spark-connect` blocks the
   calling thread on a process-wide Tokio runtime; its one documented `async fn` is
   `SparkSession::interrupt_operation_async`. A program that runs on Tokio, such as a server
   handler, can't await a query, and a blocked call can't be given up by dropping it. Calls inside
   a runtime don't panic: the existing API blocks in place inside a multi-thread runtime, and runs
   the call on a thread of its own inside a current-thread one.
2. **Rows are dynamic values.** `collect()` returns `Vec<Row>` of `Value`s, read with `get`,
   `get_by_name` and accessors such as `as_i64`. `Value::Decimal` holds text, `Value::Date` an `i32`
   of days and `Value::Timestamp` an `i64` of microseconds. Nothing reads a row into the caller's
   own type. (Maps keep their typed keys, in the server's order.)
3. **The error type names Python exceptions.** `SparkErrorKind` starts with `ValueError`,
   `TypeError`, `IndexError`, `AttributeError`, `KeyError`, `RuntimeError`, `NotImplementedError`,
   `AssertionError` and `PicklingError`, each documented as the PySpark exception it stands for.
4. **Methods that only Python can call.** `map_in_pandas`, `apply_in_pandas`,
   `apply_in_pandas_with_state`, `transform_with_state_in_pandas`, `register_python_listener`,
   `python_worker_logs` and others take payloads that the Python side builds and pickles, which a
   Rust caller can't make.
5. **Optional arguments are extra method names.** `range` and `range_full`, `sql`,
   `sql_with_args` and `sql_with_references`, `show` and `show_string`, `explain`, `explain_mode`
   and `explain_string`, `sample` and `sample_opt`, `cast` and `cast_str`, `lit`, `lit_string`,
   `lit_double` and `lit_boolean`, `list_tables`, `list_tables_in_database` and
   `list_tables_with_pattern`, and many more, each set one PySpark method with optional
   arguments.
6. **Argument types differ between methods.** `filter` takes a `Column` where `select` takes
   anything that converts into one; the arguments of `sql_with_args` are `Expression`s; `range`
   returns a `Result` while other transformations don't. (SPARK-61600 and SPARK-61603 have since
   made `agg`, `sort` and other list arguments take columns.)
7. **PySpark's positional arguments are flattened.** `concat_ws` takes one list, the separator
   first, and a `&str` converts into the column of that name, so `concat_ws(["-", "a"])` asks for a
   column named `-`; the separator needs `lit_string("-")`. Other functions whose SQL arguments are
   literals take them as columns in the same way.
8. **The docs are written against PySpark.** About 780 doc lines of the crate say that an item
   mirrors a PySpark function, and describe it in PySpark's terms.
9. **Rust UDFs need Python.** `#[spark_wasm_udf]` compiles a Rust function to WebAssembly, but the
   client runs a Python packer, with `pyspark` installed, to wrap it in a Python UDF, and the
   executors run it in Spark's Python worker. Since SPARK-61141 it runs once per Arrow batch rather
   than once per row, which fixes its speed but not the Python dependency.

Changing the existing API in place would break the contract that `pyspark-rs` wraps, and the
drop-in needs that API's shape. So this change adds a second API beside it, over one core that
both share.

## Goals

- An API for Rust programs, sync or async: futures that can be spawned and cancelled, typed
  results, one Rust error type, and Rust argument types.
- The same plans as the existing API for the same operations, checked by tests.
- Additive: `apache-spark-connect`, `pyspark-rs` and the Python package keep their APIs and their
  requests.
- One core: neither Rust front end has client logic that the other lacks.

Not goals: replacing `apache-spark-connect` in 4.x; the pandas and Python-only features; removing
Python from the UDF path, which needs a Spark change.

## Layering

```
apache-spark-connect-proto
  <- apache-spark-connect-core        plan building, transport, Arrow decoding, actions (async)
       <- apache-spark-connect         synchronous, PySpark-shaped
            <- pyspark-rs              PyO3 bindings of the pyspark-client-rust package
       <- apache-spark-connect-async   async, shaped for Rust; blocking forms behind a feature
apache-spark-connect-blocking          Blocking: runs a future to completion from synchronous code
```

| Crate | Owns | Depends on |
|---|---|---|
| `apache-spark-connect-core` | Plan building (types, rows, expressions, columns, functions, windows, plans), the protos of writes, streaming, ML, pipelines and Rust UDFs, execution requests and Arrow decoding, transport (channel, retries, reattach, artifacts, errors), and every action of the client as an async function in `actions` | the protos |
| `apache-spark-connect-blocking` | `Blocking`: polls a future on the calling thread with a multi-thread Tokio runtime entered | Tokio |
| `apache-spark-connect` | The PySpark-shaped API: its names, positional and optional arguments, Python-style errors and the pandas and Python-only methods; each action is one blocking call to the core's | the core, the blocking crate |
| `apache-spark-connect-async` | The async API: its session, DataFrame, `Column`, functions, values and typed rows, actions and streams, readers and writers, catalog, streaming, ML, pipelines, Rust UDFs and `Error`; with the `blocking` feature, a blocking form of each call | the core; the blocking crate with the `blocking` feature |

A call runs the same way in both front ends. The core's action is an async function whose future
owns its inputs, so it is `Send + 'static`; an action that executes chooses its operation id
before it sends the request and reports the execution to an observer as its responses arrive. The
async API returns that future, or a builder of its options that `.await` runs. The synchronous API
runs it with `Blocking::block_on`, once per action. The core has no runtime of its own and no
`block_on` or `get_runtime` outside its tests.

`apache-spark-connect` re-exports the modules that moved into the core at their old paths, so its
public paths and docs don't change. The blocking crate is published before
`apache-spark-connect`, and the async crate after the crates it depends on.

## Design Decisions

Each decision names the gap of the Problem section that it closes.

### Async calls, cancellation by drop, and an opt-in blocking API (gap 1)

Every call of the async API that talks to the server returns a future, or a builder of its
options that is awaited, and sends nothing until it is awaited. The futures own what they need
(cheap `Arc` clones of the session and the plan), so they are `Send + 'static` and a task can run
them.

Dropping a future gives up its call and stops its operation on the server. An execution has three
phases:

- before the server accepts it: the client chose the operation id, and runs the initial
  `ExecutePlan` call as a task of its own. Dropping the future sends `Interrupt` for that id at
  once, and the task, once the server answers, drops the response stream, which sends
  `ReleaseExecute`. The release goes after the server has registered the operation, so it can't
  arrive first;
- after the server accepts it: dropping the result stream, or the future of an action that reads
  one, sends `ReleaseExecute`, which also stops a running query;
- after the result is complete: nothing more is sent.

Tests hold an execution at each of these points, against a server that waits there, in both
runtime flavors.

Code that isn't async uses the `blocking` feature: `spark_connect_async::blocking` has the same
types, whose calls that talk to the server block and return what the async future returns, in the
style of `reqwest::blocking`. A builder that async code awaits gets `run()`, and what the server
sends in parts becomes an `Iterator`. Each blocking call is one async call, run to completion by
`Blocking` on the calling thread. `Blocking` polls the future there with a multi-thread runtime
entered, whose threads drive the connections and timers, and parks the thread between polls; it
never calls `Runtime::block_on` or `Handle::block_on`, which panic inside a runtime. So a blocking
call works outside a runtime and inside one of either flavor, in a task or in `spawn_blocking`;
inside a current-thread runtime it holds that runtime's thread until it returns. The one case
Tokio can't tell apart, a current-thread runtime's thread that has entered a multi-thread
runtime's handle, panics. The synchronous API runs its actions through the same `Blocking`, and a
test runs both the synchronous API and the blocking API inside `#[tokio::main]` of both flavors.

Alternatives: `block_in_place` alone panics on a current-thread runtime; `futures::executor` has
no reactor for the I/O; one `Runtime::run(future)` type instead of blocking wrapper types makes
every call longer to write.

### Typed results (gap 2)

The actions return what the caller asks for:

- `collect()` returns the Arrow `RecordBatch`es of the result, with the column names of the
  schema the server sends; `stream()` returns them as the server sends them, as a `Stream` that
  also has the server's schema, the operation id and what the execution reported;
- `collect_rows()` returns `Row`s of `Value`s, where dates, timestamps, times and intervals are
  `chrono` types and a decimal is a `Decimal`;
- `collect_as::<T>()` and `stream_as::<T>()` read rows into any type that implements serde's
  `Deserialize`: a struct by column name, a tuple by position, or one value for a row of one
  column. A `NULL` reads into `None` of an `Option`, a map into any serde map or `Vec<(K, V)>` in
  the server's order, and a value that doesn't fit its type is an error of kind `Decode` that names
  the row and the column.

The deserializer reads the Arrow arrays directly: timestamps keep their nanoseconds, decimals stay
exact, and `de::from_record_batch` can lend strings and bytes from the batch. `Decimal` is the
crate's own type, an `i128` unscaled value with a precision and a scale, since `rust_decimal`
can't hold every `DECIMAL(38)` and `bigdecimal` would be a new dependency. `lit` makes a literal
of a Rust value, of the Spark type of its Rust type, and sends the literal that the existing API
sends for the same value.

Alternatives: a `FromRow` derive macro is a convention of its own where serde is the standard;
`serde_arrow` is a new dependency whose mapping of Spark's types would need checking; Arrow alone
leaves every caller to write the conversion.

### One error type (gap 3)

Every call returns `spark_connect_async::Result<T>`, whose error is `Error`, for the client's
errors and the server's. `kind()` is a Rust category: `InvalidArgument`, `Transport`, `Analysis`,
`Parse`, `Execution`, `Cancelled`, `Timeout`, `Decode`, `Unsupported` or `Internal`, in a
non-exhaustive `ErrorKind`. An error the server raised keeps its condition (`error_class()`), its
SQL state, its message parameters in the server's order, and the positions in SQL text where it
occurred (`query_contexts()`), with the gRPC code, the operation id, the server's stack trace and
the breaking change the server reports. `Error` implements `std::error::Error`.

The async API sends no origin with its expressions, since the protocol's origins are Python and
JVM call sites, so an error has no query contexts of DataFrame code; an error in SQL text still has
its contexts.

Alternatives: renaming `SparkErrorKind` breaks the existing API; an enum variant per server error
class can't keep up with an open-ended set of classes.

### No Python-only methods (gap 4)

The async API has no method that needs a Python payload: `map_in_pandas`, the pandas and Arrow
applies, the Python UDF and UDTF payloads, Python data sources, Python listeners, the Python
worker logs, the Python UDF profiler and Python artifacts stay in `apache-spark-connect`. The
coverage table lists each as excluded, with its reason. So do `foreach_batch` and `foreach` of
structured streaming, since the protocol takes only Python or Scala functions there.

### One method per operation (gap 5)

Where the existing API has a method for each set of optional arguments, the async API has one
method, in one of four forms:

- a call to the server returns a builder of its options, which `.await` sends:
  `session.sql(query).arg(..).named_arg(..).reference(name, &df)`, the catalog's
  `list_tables().database(..).pattern(..)`, `show().rows(5).truncate(0).vertical()`;
- a transformation takes one value that has the defaults, with builder methods for the rest:
  `range(10)`, `range(5..10)` or `range(RangeSpec::new(0..100).step(2).partitions(4))`;
  `sample(0.1)` or `sample(Sample::fraction(0.1).with_replacement().seed(7))`; `repartition(8)` or
  `repartition(Partitioning::hash(cols))`; `UnionByName`, `AsOfJoin`, `NearestByJoin`;
- an argument that comes in several types takes a trait: `cast` takes a `DataType` or a type in
  Spark SQL's syntax (`IntoDataType`), `alias` one name, several, or a name with metadata
  (`AliasSpec`), and the arguments of hints and SQL statements are Rust values or columns
  (`IntoArgument`);
- a SQL function takes a trailing `Option` for an optional argument, where `None` leaves it out.

Reader and writer options are one generic `option(key, value)`, whose value is a string, a bool,
an integer or a float; typed option structs per format would be large and track each source's
options.

### Columns everywhere, and transformations that can't fail (gap 6)

Every column parameter is `impl Into<Column>`, where a `&str` or a `String` is the column of that
name, and every list is `impl IntoIterator`. Transformations send nothing and return a DataFrame,
never a `Result`. A value that the client can check is rejected by a typed constructor, such as
`RandomSplit::try_new`, which rejects weights that aren't finite; the server rejects the rest at
the action.

The async API has its own `Column`, a newtype over the core's, so that its methods and docs are
written for Rust callers. It converts into the core's column and back with `.into()`, for code that
also uses `apache-spark-connect`. The arithmetic and logical operators are `std::ops` operators;
comparisons are methods, since Rust's comparison operators return `bool`; `CASE WHEN` is a type of
its own, `when(..).when(..).otherwise(..)`.

### Literal parameters as Rust values (gap 7)

A parameter of a SQL function takes what its SQL argument is: a column (`impl Into<Column>`), a
Rust value such as `&str`, `i32` or `f64` where the argument is always a literal, a value or a
column (`IntoArgument`, where a `&str` is a string), or a trailing `Option`. So
`concat_ws("-", ["a", "b"])` takes its separator as a string, `named_struct` takes pairs of names
and values, and `greatest` takes any number of columns.

`scripts/gen_async_functions.py` generates the functions from the core's function builders and a
table of parameter types derived from PySpark 4.3.0's, and CI checks that the generated module is
current. The functions whose arguments the generated form can't express are written by hand.

### Documentation for Rust callers (gap 8)

The async crate's rustdoc is written for Rust callers and doesn't describe items as PySpark's. The
documentation of each SQL function is the description of its function in Apache Spark 4.3.0,
extracted by `scripts/extract_spark_function_descriptions.py`. The user guide, `docs/async/`, has
its examples compiled by the docs check, as are this note's.

### Rust UDFs (gap 9)

The attribute is `#[spark_udf]`: it names what the code is, a Rust function that Spark calls, not
where a server runs it today. What gets built (a WebAssembly module now) is a build setting, and
where it runs is the server's choice. `apache-spark-connect` gets the new names (`#[spark_udf]`,
`rust_udf`, `rust-udf`) and keeps the old ones as deprecated aliases. In the async API,
`#[spark_udf(crate = spark_connect_async)]` generates its columns, `session.udf().register(name,
&udf)` registers a UDF for SQL, and `udf.call(cols)` applies one. Its UDF builder exposes no eval
type, packer or Python payload, so the payload can change behind it: a later Spark Connect message
that names a function and its types could replace the Python UDF wrapper, which would stay as the
fallback for servers without it. Spark calls a function once per Arrow batch where its types allow,
and once per row otherwise.

Removing Python from the UDF path, on the client and on the executors, needs that Spark change
and isn't part of this one.

### Other decisions

- **The crate's name**, `apache-spark-connect-async` (`spark_connect_async`), names what a Rust
  caller picks it for, as `tokio-postgres` beside `postgres` does, and doesn't collide with the
  core's `SparkConnectClient`. `-sql` would also hold ML and streaming, `-dataframe` is long, and
  `-client` is confusable with the core's client.
- **Tags belong to a handle.** `session.with_tag("etl")` returns a new handle of the same session
  whose operations carry the tag, and its DataFrames keep it, where the existing API's tags are
  shared mutable state of the session. `interrupt_all`, `interrupt_tag` and `interrupt_operation`
  return the ids of the operations they interrupted.
- **`Send` and `Sync`.** The session and the other handles are `Send + Sync`, the futures
  `Send + 'static`, and a result stream `Send`; tests assert it at compile time. A `Session` is a
  handle whose clones share the connection and the session on the server; `clone_session()` is
  what makes a new session on the server, with a copy of its state.
- **A DataFrame asks for its schema once**, and keeps it.
- **What the server keeps lives as long as its handles.** A checkpoint, a fitted model and a
  dataflow graph are removed from the server when their last handle is dropped, and a pending
  action keeps the plan it runs, so what the plan refers to outlives the call.
- **Structured streaming** has typed status and progress (read with `serde_json`, with the raw JSON
  kept), `await_termination(Option<Duration>) -> bool`, and `events()`, a `Stream` of the events of
  the session's queries instead of a listener registry and its thread. The server keeps one
  subscription per session, so a second `events()` fails while the first lives.
- **Spark ML** covers the operators that the existing API had when this design was made:
  `VectorAssembler`, `StandardScaler`, `MaxAbsScaler`, `StringIndexer`, `LogisticRegression`,
  `LinearSVC`, `LinearRegression`, three evaluators, and `Pipeline` and `CrossValidator`, which run
  on the client as PySpark's do. Fits and evaluations are futures, and model attributes are Rust
  values, with `Vector` and `Matrix`.
- **Spark Declarative Pipelines** are included: their datasets and flows, from DataFrames or from
  SQL text, need no Python. A run is a `Stream` of its events.

## Fit With the Design Principles

The principles in `docs/architecture.md`:

1. *Don't fork PySpark's semantics.* The async API keeps PySpark's semantics and its protobuf
   output: its plans equal the existing API's, which the golden tests check against PySpark's. It
   doesn't mirror PySpark's API: not mirroring it is its purpose. So the principle now reads:
   every front end matches the reference client's protobuf output, verified by golden-proto and
   plan-equality tests, and the PySpark-shaped API also mirrors PySpark's public API.
2. *One core, thin front-ends.* Kept, and extended: the core holds the client logic, every action
   included, and no front end adds client logic that the core lacks. The Python package still adds
   nothing to the PySpark-shaped API.
3. *Correctness is gated in CI.* Kept: the async crate adds plan-equality, request, decoding,
   cancellation and end-to-end tests, which CI runs.
4. *Version = Spark version.* Kept: both new crates take the workspace's version.

The page's diagrams and crate table show the new crates. Its opening still says "one Rust core,
two front-ends"; this note proposes that it say one core with two Rust front ends, the Python
package sitting on the PySpark-shaped one.

`dev/design/acceptance.md` stays the gate of the Python package, which this change leaves on the
existing crate: PySpark's parity suites run at the base and at the head of the change. The async
API's own acceptance is in its section of that page, and in the Testing section below. The
definition of done in `dev/design/architecture.md` holds: no item is a stub, and every public item
of the existing API is either mapped to an async equivalent or listed in the coverage table as
excluded, with its reason.

## Compatibility

The change is additive in 4.x:

- `apache-spark-connect-async` and `apache-spark-connect-blocking` are new crates, first released
  with the workspace's version, 4.4.0.
- `apache-spark-connect` keeps its public API and sends the same requests: its request snapshots,
  captured before any other change, are unchanged at every later commit. Rust UDFs get the new
  names, with the old ones kept as deprecated aliases, and `Column::isin_subquery` takes any
  `&impl AsSubquery`, which `DataFrame` implements, so existing calls compile unchanged.
- `pyspark-rs` changes one import, and the Python package doesn't change.
- `apache-spark-connect-core`, whose actions are now async, drops its blocking helpers:
  `runtime::get_runtime`, `runtime::block_on` and their crate-root re-exports (released in 4.2.0),
  and `runtime::block_on_abortable`, `runtime::calling_thread_id`, `runtime::MAX_CALLBACK_DEPTH`,
  `runtime::CallbackGuard` and `runtime::check_callback_depth` (released in 4.3.0). Its `runtime`
  module keeps the abort signal (`Watch`, `WaitWatch`, `ABORT_RETRIES`, `ABORT_ALL`, `until_abort`,
  `with_wait_watch`, `POLL_INTERVAL`), and synchronous code runs the core's actions with
  `Blocking`. The core's own `set_execute_plan_hook` no longer limits how deeply hooks nest; the
  existing API's keeps the limit.
- Inside a current-thread runtime, a call of the synchronous API now runs on the calling thread,
  with its callbacks, and polls that thread's watch, so it can be interrupted or aborted there as
  elsewhere.

At 5.0, the version where the project can make breaking changes, the async API could become the
default Rust API: for example, it could take the name `apache-spark-connect`, with the
PySpark-shaped API, which the drop-in needs, under another name. That is a decision for then; this
change doesn't depend on it.

## Migration Guide

The async API and the existing one can be used side by side: they share the core, and their
`Column`s convert into each other with `.into()`. The examples below show the existing API first,
as in its guide (`docs/quickstart.md` and the API docs), then the async API, as in
[The Async API](../../docs/async/index.md). The docs check compiles each of them but the Rust UDF
examples, which need the macro's build script and the `wasm32-unknown-unknown` target.
`crates/spark-connect-async/examples/side_by_side.rs` is one program that runs the same steps
with both APIs.

Add the crate, and Tokio for `#[tokio::main]` (from `docs/async/index.md`):

```toml
[dependencies]
apache-spark-connect-async = "4.4"
tokio = { version = "1", features = ["macros", "rt-multi-thread"] }
```

### Connecting

```rust
use spark_connect::SparkSession;

let spark = SparkSession::builder()
    .remote("sc://localhost:15002")
    .get_or_create()?;
```

From `docs/async/index.md`:

```{.rust .async}
use spark_connect_async::Session;

let session = Session::builder()
    .remote("sc://localhost:15002")
    .connect()
    .await?;
```

### Transformations and actions

Transformations stay as they are, without the `Result` of `range`; actions are awaited:

```rust
use spark_connect::{functions as f, lit};

let df = spark.range(100)?;
df.filter(f::col("id").gt(lit(50))).select([f::col("id")]).show(20)?;
println!("{}", df.count()?);
```

From `docs/async/index.md` and `docs/async/results.md`:

```{.rust .async}
use spark_connect_async::{col, lit};

let df = session.range(100);
df.filter(col("id").gt(lit(50))).select(["id"]).show().rows(20).await?;
println!("{}", df.count().await?);
```

### SQL with arguments

```rust
use std::collections::HashMap;
use spark_connect::lit;

let args = HashMap::from([("age".to_string(), lit(18).expression().clone())]);
let adults = spark.sql_with_args("SELECT name FROM people WHERE age >= :age", Vec::new(), args)?;
```

From `docs/async/dataframes.md`; an argument is a Rust value, never SQL text:

```{.rust .async}
let adults = session
    .sql("SELECT name FROM people WHERE age >= :age")
    .named_arg("age", 18)
    .await?;
```

### Reading rows

```rust
use spark_connect::row::Value;

for row in spark.table("people")?.collect()? {
    let name = row.get_by_name("name").and_then(Value::as_str);
    let age = row.get_by_name("age").and_then(Value::as_i64);
}
```

From `docs/async/results.md`:

```{.rust .async}
#[derive(serde::Deserialize)]
struct Person {
    name: String,
    age: Option<i32>,
}

let people: Vec<Person> = session.table("people").collect_as().await?;
```

### Errors

```rust
if let Err(error) = spark.table("no_such_table")?.count() {
    println!("{:?} {:?}", error.get_condition(), error.get_sql_state());
}
```

From `docs/async/errors.md`:

```{.rust .async}
use spark_connect_async::ErrorKind;

match session.table("no_such_table").count().await {
    Ok(count) => println!("{count} rows"),
    Err(error) if error.kind() == ErrorKind::Analysis => {
        println!("{:?} {:?}", error.error_class(), error.sql_state());
    }
    Err(error) => return Err(error.into()),
}
```

### Functions with literal arguments

```rust
use spark_connect::{functions as f, lit_string};

let full_name = f::concat_ws([lit_string(" "), f::col("first_name"), f::col("last_name")]);
```

From `docs/async/dataframes.md`:

```{.rust .async}
use spark_connect_async::functions::concat_ws;

let full_name = concat_ws(" ", ["first_name", "last_name"]);
```

### Optional arguments

```rust
let even = spark.range_full(0, 100, 2, Some(4))?;
```

From `docs/async/dataframes.md`:

```{.rust .async}
use spark_connect_async::options::RangeSpec;

let even = session.range(RangeSpec::new(0..100).step(2).partitions(4));
```

### Giving up a call

The existing API has no counterpart. From `docs/async/results.md`:

```{.rust .async}
use std::time::Duration;

let count = session.table("events").count();
match tokio::time::timeout(Duration::from_secs(30), count).await {
    Ok(count) => println!("{} events", count?),
    Err(_) => println!("gave up after 30 seconds"),
}
```

### Code that isn't async

With the `blocking` feature, from `docs/async/blocking.md`:

```{.rust .async}
use spark_connect_async::Session;

let session = Session::builder()
    .remote("sc://localhost:15002")
    .blocking()
    .connect()?;
let people = session.as_async().sql("SELECT name, age FROM people").run()?;
println!("{} people", people.count()?);
```

### Rust UDFs

These two need the macro's build script and the `wasm32-unknown-unknown` target, so the docs
check doesn't compile them:

```{.rust .no-run}
#[spark_udf]
mod udfs {
    pub fn add_one(x: i64) -> i64 { x + 1 }
}

spark.range(5)?.select([udf::add_one(col("id"))?]).show(20)?;
```

From `docs/async/udfs.md`:

```{.rust .no-run}
#[spark_udf(crate = spark_connect_async)]
mod udfs {
    pub fn add_one(x: i64) -> i64 { x + 1 }
}

session.range(5).select([udf::add_one("id")?.alias("plus_one")]).show().await?;
session.udf().register("add_one", &udf::add_one_udf()).await?;
```

### Names

| Existing API | Async API |
|---|---|
| `SparkSession::builder()...get_or_create()` | `Session::builder()...connect().await` |
| `range`, `range_full` | `range(impl Into<RangeSpec>)` |
| `sql`, `sql_with_args`, `sql_with_references` | `sql(query)` with `.arg`, `.named_arg`, `.reference` |
| `collect`, `collect_record_batches` | `collect_rows`, `collect`, `collect_as::<T>`, `stream`, `stream_as::<T>` |
| `show(n)`, `show_string` | `show().rows(n)`, `show().to_string()` |
| `explain`, `explain_mode`, `explain_string` | `explain(ExplainMode)`, which returns the text |
| `sample`, `sample_opt` | `sample(impl Into<Sample>)` |
| `cast`, `cast_str` | `cast(impl IntoDataType)` |
| `lit`, `lit_string`, `lit_double`, `lit_boolean` | `lit(impl IntoLiteral)` |
| `list_tables`, `list_tables_in_database`, `list_tables_with_pattern` | `list_tables()` with `.database`, `.pattern` |
| `add_tag`, `remove_tag`, `clear_tags` | `with_tag(tag)`, a handle of its own |
| `SparkError::get_condition`, `get_sql_state` | `Error::error_class`, `sql_state` |
| `#[spark_wasm_udf]` | `#[spark_udf(crate = spark_connect_async)]` |

The coverage table, `dev/parity/rust-api-coverage.csv`, has every public item of the existing API
with its async equivalent, or the reason it is excluded. `scripts/gen_rust_api_coverage.py`
generates it from the rustdoc JSON of the crates and the rules of `scripts/rust_api_coverage.tsv`,
and its `--check` fails when an item has no row, when a row names an item that the async crate
doesn't have, or when the table is stale. It has 5,164 items:

| Status | Items |
|---|---:|
| `mapped` | 1,457 |
| `excluded: added upstream after the design; follow-up` | 3,120 |
| `excluded: proto-level core builder` | 307 |
| `excluded: Python-only` | 102 |
| `excluded: binding helper` | 96 |
| `excluded: binding getter` | 57 |
| `excluded: PySpark-shaped variant` | 8 |
| `excluded: not in the async API yet; follow-up (own design)` | 8 |
| `excluded: client listener bus` | 7 |
| `excluded: the protocol takes only Python or Scala functions` | 2 |

## Testing

- **The existing API's requests.** Before anything moves, the first commit captures what every
  public function of the existing API sends or builds, byte for byte, in
  `tests/golden/rust_requests.jsonl`; no later commit changes it, and its test passes at each.
- **Plan equality.** For each method of the async API with a counterpart in the existing API, a
  test builds both with equal inputs and compares the plans or the recorded requests, every SQL
  function included.
- **The design's decisions**: request tests on an in-process server (tags, hooks, plan ids and
  operation ids), decoding across Spark's types with nulls and nested types, literals,
  cancellation at each drop point in both runtime flavors, the blocking API in every runtime
  context, and `Send`/`Sync` assertions.
- **End-to-end** against a Spark 4.3.0 Connect server in CI, with and without the `blocking`
  feature, and the Rust UDFs per batch and per row.
- **The docs**: the examples of the user guide and of this note compile in the docs check.

## Prior Art

- **Go** (`apache/spark-connect-go`): every action takes a `context.Context`, which carries its
  cancellation and deadline, and returns an `error`. In Rust the future plays that part: dropping
  it cancels the call, and `tokio::time::timeout` gives it a deadline.
- **Swift** (`apache/spark-connect-swift`): `DataFrame` is an actor whose actions are
  `async throws`, and `collect<T: Decodable>(as:)` reads rows into the caller's types, as
  `collect_as::<T: Deserialize>()` does here.
- **The earlier community crate**, `spark-connect-rs`, from which this repository's Rust client
  started: an async API whose `collect` returned an Arrow `RecordBatch`, with an error type of its
  own. SPARK-58960 replaced it with the synchronous API that the drop-in needed. The async crate
  returns to that shape, over the core that both APIs now share.
- **Rust crates with both forms**: `reqwest` and `reqwest::blocking`, and `tokio-postgres` and
  `postgres`, have an async API and a blocking one over the same implementation.

## Follow-ups

- Bind `pyspark-rs` to the core directly; it stays on `apache-spark-connect` here.
- The async API of the ML classes that `apache-spark-connect` gained after this design, whose
  commands the core already builds.
- The async API of the existing API's user context extensions,
  `add_threadlocal_user_context_extension`, `add_global_user_context_extension` and the six methods
  that list, remove, clear, copy and share them, which needs a design of its own: they keep
  thread-local and global state, and the async API keeps such state on handles, as it does tags.
