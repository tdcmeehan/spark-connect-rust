// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements. See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership. The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied. See the License for the
// specific language governing permissions and limitations
// under the License.

//! The same steps with the synchronous API of `apache-spark-connect` and with the async API, to
//! read side by side: connect, filter and count, SQL with an argument, read rows, catch an error
//! of the server, call a function with a literal argument, and stop. It runs against a Spark
//! Connect server at `sc://localhost:15002`, or at the URL in `SPARK_REMOTE`:
//!
//! ```text
//! cargo run -p apache-spark-connect-async --example side_by_side
//! ```

use std::collections::HashMap;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let remote =
        std::env::var("SPARK_REMOTE").unwrap_or_else(|_| "sc://localhost:15002".to_string());
    with_the_synchronous_api(&remote)?;
    tokio::runtime::Runtime::new()?.block_on(with_the_async_api(&remote))?;
    Ok(())
}

fn with_the_synchronous_api(remote: &str) -> spark_connect::Result<()> {
    use spark_connect::row::Value;
    use spark_connect::{functions as f, lit, lit_string, SparkSession};

    let spark = SparkSession::builder().remote(remote).get_or_create()?;

    let above_50 = spark.range(100)?.filter(f::col("id").gt(lit(50)));
    println!("{} ids above 50", above_50.count()?);
    above_50.select([f::col("id")]).show(5)?;

    let args = HashMap::from([("min".to_string(), lit(97).expression().clone())]);
    let top = spark.sql_with_args(
        "SELECT id FROM range(100) WHERE id >= :min",
        Vec::new(),
        args,
    )?;
    for row in top.collect()? {
        println!("id {:?}", row.get_by_name("id").and_then(Value::as_i64));
    }

    match spark.table("no_such_table").and_then(|df| df.count()) {
        Ok(count) => println!("{count} rows"),
        Err(error) => println!("{:?} {:?}", error.get_condition(), error.get_sql_state()),
    }

    let names = spark.sql("SELECT 'Ada' AS first, 'Lovelace' AS last")?;
    names
        .select([f::concat_ws([
            lit_string(" "),
            f::col("first"),
            f::col("last"),
        ])])
        .show(1)?;

    spark.stop()
}

async fn with_the_async_api(remote: &str) -> spark_connect_async::Result<()> {
    use spark_connect_async::functions::concat_ws;
    use spark_connect_async::{col, lit, ErrorKind, Session};

    let session = Session::builder().remote(remote).connect().await?;

    let above_50 = session.range(100).filter(col("id").gt(lit(50)));
    println!("{} ids above 50", above_50.count().await?);
    above_50.select(["id"]).show().rows(5).await?;

    let top = session
        .sql("SELECT id FROM range(100) WHERE id >= :min")
        .named_arg("min", 97)
        .await?;
    let ids: Vec<i64> = top.collect_as().await?;
    for id in ids {
        println!("id {id}");
    }

    match session.table("no_such_table").count().await {
        Ok(count) => println!("{count} rows"),
        Err(error) if error.kind() == ErrorKind::Analysis => {
            println!("{:?} {:?}", error.error_class(), error.sql_state());
        }
        Err(error) => return Err(error),
    }

    let names = session
        .sql("SELECT 'Ada' AS first, 'Lovelace' AS last")
        .await?;
    names
        .select([concat_ws(" ", ["first", "last"])])
        .show()
        .rows(1)
        .await?;

    session.stop().await
}
