//! Scratch review probe for #28907. Not for merging.

use std::sync::Arc;

use arrow::array::{Int32Array, RecordBatch};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use arrow::util::pretty::pretty_format_batches;
use datafusion::datasource::MemTable;
use datafusion::datasource::memory::MemorySourceConfig;
use datafusion::datasource::source::DataSource;
use datafusion::prelude::{SessionConfig, SessionContext, col};
use datafusion_common::Result;
use datafusion_expr::Operator;
use datafusion_physical_expr::expressions::{BinaryExpr, Column};
use datafusion_physical_expr::projection::{ProjectionExpr, ProjectionExprs};
use datafusion_physical_expr_common::physical_expr::PhysicalExpr;
use datafusion_physical_expr_common::sort_expr::{LexOrdering, PhysicalSortExpr};
use datafusion_physical_plan::displayable;

const NAMES: [&str; 5] = ["a", "b", "c", "d", "e"];

fn schema() -> SchemaRef {
    Arc::new(Schema::new(
        NAMES
            .iter()
            .map(|n| Field::new(*n, DataType::Int32, false))
            .collect::<Vec<_>>(),
    ))
}

/// Sorted by [a, b, c] and by [d, b, e], but NOT by [d, b, c]
fn rows() -> Vec<[i32; 5]> {
    vec![[0, 1, 5, 0, 0], [1, 1, 3, 0, 1]]
}

fn batch(rows: &[[i32; 5]]) -> RecordBatch {
    let columns = (0..5)
        .map(|c| Arc::new(Int32Array::from_iter_values(rows.iter().map(|r| r[c]))) as _)
        .collect();
    RecordBatch::try_new(schema(), columns).unwrap()
}

fn context() -> SessionContext {
    SessionContext::new_with_config(SessionConfig::new().with_target_partitions(1))
}

/// Runs `sql` and reports whether the output really is ordered by (d, b, c)
async fn check_sql(ctx: &SessionContext, label: &str, sql: &str) -> Result<bool> {
    let df = ctx.sql(sql).await?;
    let plan = df.clone().create_physical_plan().await?;
    println!(
        "== {label}: {sql}\n{}",
        displayable(plan.as_ref()).indent(false)
    );
    let batches = df.collect().await?;
    println!("{}", pretty_format_batches(&batches)?);
    let mut keys = vec![];
    for b in &batches {
        let column = |name: &str| {
            b.column_by_name(name)
                .unwrap()
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap()
                .clone()
        };
        let (d, bb, c) = (column("d"), column("b"), column("c"));
        for i in 0..b.num_rows() {
            keys.push((d.value(i), bb.value(i), c.value(i)));
        }
    }
    let ok = keys.is_sorted();
    println!(
        "RESULT {label}: {} {keys:?}",
        if ok { "correct" } else { "WRONG ORDER" }
    );
    Ok(ok)
}

fn mem_table() -> Result<SessionContext> {
    let ctx = context();
    let order = |names: [&str; 3]| {
        names
            .iter()
            .map(|n| col(*n).sort(true, false))
            .collect::<Vec<_>>()
    };
    let table = MemTable::try_new(schema(), vec![vec![batch(&rows())]])?
        .with_sort_order(vec![order(["a", "b", "c"]), order(["d", "b", "e"])]);
    ctx.register_table("t", Arc::new(table))?;
    Ok(ctx)
}

/// Unique names, plain column selection: no `ProjectionExec` above the scan
#[tokio::test]
async fn sql_mem_table_column_selection() -> Result<()> {
    let ctx = mem_table()?;
    let a = check_sql(&ctx, "mem-subset", "SELECT a, b, c, d FROM t ORDER BY d, b, c")
        .await?;
    let b = check_sql(&ctx, "mem-star", "SELECT * FROM t ORDER BY d, b, c").await?;
    assert!(a && b, "wrong query result");
    Ok(())
}

/// Same with an expression, which keeps a `ProjectionExec` above the scan
#[tokio::test]
async fn sql_mem_table_with_expression() -> Result<()> {
    let ctx = mem_table()?;
    assert!(
        check_sql(
            &ctx,
            "mem-expr",
            "SELECT a, b, c, d, a + 0 AS z FROM t ORDER BY d, b, c"
        )
        .await?,
        "wrong query result"
    );
    Ok(())
}

/// `FileScanConfig` with the same two declared orderings
#[tokio::test]
async fn sql_external_csv() -> Result<()> {
    let path = std::env::temp_dir().join("probe_review_28907.csv");
    let csv = rows()
        .iter()
        .map(|r| r.map(|v| v.to_string()).join(","))
        .collect::<Vec<_>>()
        .join("\n");
    std::fs::write(&path, csv + "\n")?;
    let ctx = context();
    ctx.sql(&format!(
        "CREATE EXTERNAL TABLE t (a INT, b INT, c INT, d INT, e INT) STORED AS CSV \
         WITH ORDER (a ASC, b ASC, c ASC) WITH ORDER (d ASC, b ASC, e ASC) \
         LOCATION '{}' OPTIONS ('format.has_header' 'false')",
        path.display()
    ))
    .await?
    .collect()
    .await?;
    assert!(
        check_sql(&ctx, "csv", "SELECT a, b, c, d FROM t ORDER BY d, b, c").await?,
        "wrong query result"
    );
    Ok(())
}

fn ordering(columns: &[usize]) -> LexOrdering {
    LexOrdering::new(columns.iter().map(|&i| {
        PhysicalSortExpr::new_default(Arc::new(Column::new(NAMES[i], i)))
    }))
    .unwrap()
}

fn holds(rows: &[Vec<i32>], columns: &[usize]) -> bool {
    rows.windows(2).all(|w| {
        let key = |r: &[i32]| columns.iter().map(|&c| r[c]).collect::<Vec<_>>();
        key(&w[0]) <= key(&w[1])
    })
}

/// Unique names only. Declares two orderings that hold on the data, projects,
/// and checks every ordering the source then reports against the same data.
#[test]
fn randomized_two_orderings_unique_names() -> Result<()> {
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    let mut below = move |n: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % n as u64) as usize
    };
    // every ordering of 1..=3 distinct columns
    let mut all: Vec<Vec<usize>> = vec![];
    for i in 0..5 {
        all.push(vec![i]);
        for j in (0..5).filter(|&j| j != i) {
            all.push(vec![i, j]);
            for k in (0..5).filter(|&k| k != i && k != j) {
                all.push(vec![i, j, k]);
            }
        }
    }
    let (mut cases, mut unsound) = (0, 0);
    let mut example = None;
    for _ in 0..20_000 {
        let mut data: Vec<Vec<i32>> = (0..3)
            .map(|_| (0..5).map(|_| below(3) as i32).collect())
            .collect();
        // sort by a random key so that longer orderings can hold
        let lead = all[below(all.len())].clone();
        data.sort_by_key(|r| lead.iter().map(|&c| r[c]).collect::<Vec<_>>());
        let valid: Vec<_> = all.iter().filter(|o| holds(&data, o)).collect();
        if valid.len() < 2 {
            continue;
        }
        let declared = vec![
            valid[below(valid.len())].clone(),
            valid[below(valid.len())].clone(),
        ];
        let mut keep: Vec<usize> = (0..5).collect();
        if below(2) == 0 {
            keep.remove(below(5));
        }
        let rows: Vec<[i32; 5]> = data
            .iter()
            .map(|r| [r[0], r[1], r[2], r[3], r[4]])
            .collect();
        let source = MemorySourceConfig::try_new(
            &[vec![batch(&rows)]],
            schema(),
            Some(keep.clone()),
        )?
        .try_with_sort_information(declared.iter().map(|o| ordering(o)).collect())?;
        cases += 1;
        for reported in source.sort_information() {
            let columns: Vec<usize> = reported
                .iter()
                .map(|s| keep[s.expr.downcast_ref::<Column>().unwrap().index()])
                .collect();
            if !holds(&data, &columns) {
                unsound += 1;
                example.get_or_insert_with(|| {
                    format!(
                        "data={data:?} declared={declared:?} keep={keep:?} reported-false={columns:?}"
                    )
                });
                break;
            }
        }
    }
    println!("RANDOM cases={cases} unsound={unsound}");
    println!("RANDOM first example: {example:?}");
    assert_eq!(unsound, 0);
    Ok(())
}

/// Observations only: what differs from `main` besides the fix
#[test]
fn behaviour_notes() -> Result<()> {
    let source = MemorySourceConfig::try_new(&[vec![]], schema(), None)?;
    let show = |label: &str, result: Result<Option<Arc<dyn DataSource>>>| match result {
        Ok(Some(s)) => println!(
            "NOTE {label}: Ok {:?}",
            s.downcast_ref::<MemorySourceConfig>()
                .unwrap()
                .sort_information()
                .iter()
                .map(|o| format!("[{o}]"))
                .collect::<Vec<_>>()
        ),
        Ok(None) => println!("NOTE {label}: Ok(None)"),
        Err(e) => println!("NOTE {label}: Err {e}"),
    };
    let renamed = ProjectionExprs::new([ProjectionExpr::new(
        Arc::new(Column::new("not_the_field_name", 0)),
        "x",
    )]);
    show(
        "stale column name, unsorted source",
        source.try_swapping_with_projection(&renamed),
    );
    let sorted = MemorySourceConfig::try_new(&[vec![]], schema(), None)?
        .try_with_sort_information(vec![ordering(&[0, 1])])?;
    show(
        "repeated selection [a, a, b]",
        sorted.try_swapping_with_projection(&ProjectionExprs::from_indices(
            &[0, 0, 1],
            &schema(),
        )),
    );
    let two = MemorySourceConfig::try_new(&[vec![]], schema(), None)?
        .try_with_sort_information(vec![ordering(&[0, 1, 2]), ordering(&[3, 1, 4])])?;
    show(
        "two orderings, keep [a, b, c, d]",
        two.try_swapping_with_projection(&ProjectionExprs::from_indices(
            &[0, 1, 2, 3],
            &schema(),
        )),
    );
    Ok(())
}

/// A sort key over source columns: one column, or the sum of two
#[derive(Clone, Copy, PartialEq, Debug)]
enum Key {
    Col(usize),
    Sum(usize, usize),
}

fn key_holds(rows: &[Vec<i32>], keys: &[Key]) -> bool {
    rows.windows(2).all(|w| {
        let eval = |r: &[i32]| {
            keys.iter()
                .map(|k| match *k {
                    Key::Col(i) => r[i],
                    Key::Sum(i, j) => r[i] + r[j],
                })
                .collect::<Vec<_>>()
        };
        eval(&w[0]) <= eval(&w[1])
    })
}

fn key_ordering(keys: &[Key], names: &[&str]) -> Option<LexOrdering> {
    let column = |i: usize| -> Arc<dyn PhysicalExpr> {
        Arc::new(Column::new(names[i], i))
    };
    LexOrdering::new(keys.iter().map(|k| {
        PhysicalSortExpr::new_default(match *k {
            Key::Col(i) => column(i),
            Key::Sum(i, j) => {
                Arc::new(BinaryExpr::new(column(i), Operator::Plus, column(j)))
            }
        })
    }))
}

/// The specification: each ordering on its own, cut at the first key using a
/// column that is not kept. A column selected twice maps to its first copy.
fn expected_keys(orderings: &[Vec<Key>], keep: &[usize]) -> Vec<Vec<Key>> {
    let position = |i: usize| keep.iter().position(|&k| k == i);
    orderings
        .iter()
        .filter_map(|keys| {
            let mut out: Vec<Key> = vec![];
            for key in keys {
                let mapped = match *key {
                    Key::Col(i) => position(i).map(Key::Col),
                    Key::Sum(i, j) => position(i)
                        .zip(position(j))
                        .map(|(i, j)| Key::Sum(i, j)),
                };
                let Some(mapped) = mapped else { break };
                out.push(mapped);
            }
            (!out.is_empty()).then_some(out)
        })
        .collect()
}

#[test]
fn randomized_exact_output_repeated_names() -> Result<()> {
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut below = move |n: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % n as u64) as usize
    };
    let (mut checks, mut mismatched, mut unsound) = (0, 0, 0);
    for case in 0..50_000 {
        let pool: &[&'static str] = if case % 2 == 0 {
            &["k", "v"]
        } else {
            &["a", "b", "c", "d"]
        };
        let names: Vec<&str> = if case % 2 == 0 {
            (0..4).map(|_| pool[below(2)]).collect()
        } else {
            pool.to_vec()
        };
        let schema: SchemaRef = Arc::new(Schema::new(
            names
                .iter()
                .map(|n| Field::new(*n, DataType::Int32, false))
                .collect::<Vec<_>>(),
        ));
        let mut data: Vec<Vec<i32>> = (0..4)
            .map(|_| (0..4).map(|_| below(3) as i32).collect())
            .collect();
        let mut random_keys = || {
            let len = 1 + below(3);
            let mut keys: Vec<Key> = vec![];
            for _ in 0..len {
                let i = below(4);
                let key = if below(4) == 0 {
                    Key::Sum(i, (i + 1 + below(3)) % 4)
                } else {
                    Key::Col(i)
                };
                if !keys.contains(&key) {
                    keys.push(key);
                }
            }
            keys
        };
        let first = random_keys();
        let others: Vec<_> = (0..6).map(|_| random_keys()).collect();
        data.sort_by_key(|r| {
            first
                .iter()
                .map(|k| match *k {
                    Key::Col(i) => r[i],
                    Key::Sum(i, j) => r[i] + r[j],
                })
                .collect::<Vec<_>>()
        });
        let mut declared = vec![first.clone()];
        declared.extend(others.into_iter().filter(|k| key_holds(&data, k)).take(2));

        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            (0..4)
                .map(|c| {
                    Arc::new(Int32Array::from_iter_values(data.iter().map(|r| r[c])))
                        as _
                })
                .collect(),
        )?;
        let keep: Vec<usize> = (0..1 + below(4)).map(|_| below(4)).collect();
        let next: Vec<usize> = (0..1 + below(4)).map(|_| below(keep.len())).collect();
        let orderings: Vec<LexOrdering> = declared
            .iter()
            .filter_map(|k| key_ordering(k, &names))
            .collect();

        let stage1 = expected_keys(&declared, &keep);
        let keep2: Vec<usize> = next.iter().map(|&i| keep[i]).collect();
        // Any copy of a column counts, so pushdown must equal projecting the
        // declared orderings onto the final columns directly
        let stage2 = expected_keys(&declared, &keep2);

        let source = MemorySourceConfig::try_new(
            &[vec![batch]],
            Arc::clone(&schema),
            Some(keep.clone()),
        )?
        .try_with_sort_information(orderings)?;
        let out_schema = Arc::new(schema.project(&keep)?);
        let pushed = source
            .try_swapping_with_projection(&ProjectionExprs::from_indices(
                &next,
                &out_schema,
            ))?
            .unwrap();
        let pushed = pushed.downcast_ref::<MemorySourceConfig>().unwrap();

        for (source, expected, kept) in
            [(&source, &stage1, &keep), (pushed, &stage2, &keep2)]
        {
            checks += 1;
            let out_names: Vec<&str> = kept.iter().map(|&i| names[i]).collect();
            let expected: Vec<LexOrdering> = expected
                .iter()
                .filter_map(|k| key_ordering(k, &out_names))
                .collect();
            if source.sort_information() != expected.as_slice() {
                mismatched += 1;
            }
            let out_rows: Vec<Vec<i32>> = data
                .iter()
                .map(|r| kept.iter().map(|&i| r[i]).collect())
                .collect();
            let index = |e: &Arc<dyn PhysicalExpr>| {
                e.downcast_ref::<Column>().unwrap().index()
            };
            let all_hold = source.sort_information().iter().all(|o| {
                let keys: Vec<Key> = o
                    .iter()
                    .map(|s| match s.expr.downcast_ref::<BinaryExpr>() {
                        Some(b) => Key::Sum(index(b.left()), index(b.right())),
                        None => Key::Col(index(&s.expr)),
                    })
                    .collect();
                key_holds(&out_rows, &keys)
            });
            if !all_hold {
                unsound += 1;
            }
        }
    }
    println!("EXACT checks={checks} mismatched={mismatched} unsound={unsound}");
    assert_eq!((mismatched, unsound), (0, 0));
    Ok(())
}

/// Does the name-based projection in `FileScanConfig` mislabel a renamed column?
#[tokio::test]
async fn note_file_scan_config_rename() -> Result<()> {
    let path = std::env::temp_dir().join("probe_review_28907_rename.csv");
    std::fs::write(&path, "0,9\n1,8\n")?;
    let ctx = context();
    ctx.sql(&format!(
        "CREATE EXTERNAL TABLE r (a INT, b INT) STORED AS CSV WITH ORDER (a ASC) \
         LOCATION '{}' OPTIONS ('format.has_header' 'false')",
        path.display()
    ))
    .await?
    .collect()
    .await?;
    for sql in [
        "SELECT b AS a, a AS b FROM r",
        "SELECT b AS a, a AS b FROM r ORDER BY a",
    ] {
        let df = ctx.sql(sql).await?;
        let plan = df.clone().create_physical_plan().await?;
        println!("NOTE {sql}\n{}", displayable(plan.as_ref()).indent(false));
        println!("{}", pretty_format_batches(&df.collect().await?)?);
    }
    Ok(())
}
