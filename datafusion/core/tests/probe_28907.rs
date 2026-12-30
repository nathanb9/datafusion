//! Scratch probe for https://github.com/apache/datafusion/issues/28907. Not for merging.

use std::cmp::Ordering;
use std::sync::Arc;

use arrow::array::{Int32Array, RecordBatch};
use arrow::compute::SortOptions;
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use arrow::util::pretty::pretty_format_batches;
use datafusion::datasource::MemTable;
use datafusion::datasource::memory::MemorySourceConfig;
use datafusion::datasource::source::{DataSource, DataSourceExec};
use datafusion::physical_planner::DefaultPhysicalPlanner;
use datafusion::prelude::{SessionConfig, SessionContext, col};
use datafusion_common::Result;
use datafusion_common::config::ConfigOptions;
use datafusion_expr::Operator;
use datafusion_physical_expr::equivalence::project_orderings;
use datafusion_physical_expr::expressions::{BinaryExpr, Column};
use datafusion_physical_expr::projection::ProjectionExprs;
use datafusion_physical_expr_common::physical_expr::PhysicalExpr;
use datafusion_physical_expr_common::sort_expr::{LexOrdering, PhysicalSortExpr};
use datafusion_physical_optimizer::PhysicalOptimizerRule;
use datafusion_physical_optimizer::projection_pushdown::ProjectionPushdown;
use datafusion_physical_plan::projection::ProjectionExec;
use datafusion_physical_plan::sorts::sort::SortExec;
use datafusion_physical_plan::sorts::sort_preserving_merge::SortPreservingMergeExec;
use datafusion_physical_plan::{ExecutionPlan, collect, displayable};

fn int_schema(names: &[&str]) -> SchemaRef {
    Arc::new(Schema::new(
        names
            .iter()
            .map(|n| Field::new(*n, DataType::Int32, false))
            .collect::<Vec<_>>(),
    ))
}

fn batch(schema: &SchemaRef, rows: &[Vec<i32>]) -> RecordBatch {
    let columns = (0..schema.fields().len())
        .map(|c| {
            Arc::new(Int32Array::from(
                rows.iter().map(|r| r[c]).collect::<Vec<_>>(),
            )) as _
        })
        .collect();
    RecordBatch::try_new(Arc::clone(schema), columns).unwrap()
}

fn asc(name: &str, index: usize) -> LexOrdering {
    LexOrdering::new([PhysicalSortExpr::new(
        Arc::new(Column::new(name, index)),
        SortOptions {
            descending: false,
            nulls_first: false,
        },
    )])
    .unwrap()
}

fn show(orderings: &[LexOrdering]) -> String {
    let parts: Vec<_> = orderings.iter().map(|o| format!("[{o}]")).collect();
    format!("{{{}}}", parts.join(", "))
}

/// The issue's schema. `k@0` is unsorted, `k@2` is sorted in every partition.
fn issue_schema() -> SchemaRef {
    int_schema(&["k", "v", "k", "w"])
}

fn issue_partition(offset: i32) -> Vec<RecordBatch> {
    let rows = [3, 1, 2, 0]
        .iter()
        .enumerate()
        .map(|(i, k0)| vec![*k0, 10 + i as i32, offset + 2 * i as i32, 20])
        .collect::<Vec<_>>();
    vec![batch(&issue_schema(), &rows)]
}

/// Optimizes with the default rules, runs the plan and checks `column` is sorted
async fn run_and_check(plan: Arc<dyn ExecutionPlan>, column: usize) -> Result<()> {
    let ctx =
        SessionContext::new_with_config(SessionConfig::new().with_target_partitions(1));
    println!("input plan:\n{}", displayable(plan.as_ref()).indent(false));
    let plan = DefaultPhysicalPlanner::default().optimize_physical_plan(
        plan,
        &ctx.state(),
        |_, _| {},
    )?;
    println!("optimized plan:\n{}", displayable(plan.as_ref()).indent(false));
    let batches = collect(plan, ctx.task_ctx()).await?;
    println!("{}", pretty_format_batches(&batches)?);
    let values = batches
        .iter()
        .flat_map(|b| {
            b.column(column)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap()
                .values()
                .to_vec()
        })
        .collect::<Vec<_>>();
    assert!(
        values.is_sorted(),
        "WRONG RESULT: column {column} should be sorted but is {values:?}"
    );
    Ok(())
}

/// Projection given to the source up front, sorted column not selected
#[tokio::test]
async fn e2e_projection_at_construction() -> Result<()> {
    let source = MemorySourceConfig::try_new(
        &[issue_partition(0)],
        issue_schema(),
        Some(vec![0, 3]),
    )?
    .try_with_sort_information(vec![asc("k", 2)])?;
    println!("claimed ordering: {}", show(source.sort_information()));
    let scan = DataSourceExec::from_data_source(source);
    run_and_check(Arc::new(SortExec::new(asc("k", 0), scan)), 0).await
}

fn issue_projection(partitions: &[Vec<RecordBatch>]) -> Result<Arc<dyn ExecutionPlan>> {
    let source = MemorySourceConfig::try_new(partitions, issue_schema(), None)?
        .try_with_sort_information(vec![asc("k", 2)])?;
    let scan = DataSourceExec::from_data_source(source);
    let exprs = ProjectionExprs::from_indices(&[0, 2, 3], &issue_schema());
    Ok(Arc::new(ProjectionExec::try_new(
        exprs.iter().cloned(),
        scan,
    )?))
}

/// The issue's symptom: a merge on `k@1`, which is validly sorted
#[tokio::test]
async fn e2e_issue_sanity_check() -> Result<()> {
    let projection = issue_projection(&[issue_partition(0), issue_partition(1)])?;
    let merge = Arc::new(SortPreservingMergeExec::new(asc("k", 1), projection));
    run_and_check(merge, 1).await
}

/// Same projection pushed down, then a sort on the unsorted `k@0`
#[tokio::test]
async fn e2e_pushed_down_projection() -> Result<()> {
    let projection = issue_projection(&[issue_partition(0)])?;
    let pushed = ProjectionPushdown::new().optimize(projection, &ConfigOptions::new())?;
    println!("after pushdown:\n{}", displayable(pushed.as_ref()).indent(false));
    run_and_check(Arc::new(SortExec::new(asc("k", 0), pushed)), 0).await
}

/// Can SQL or the DataFrame API get duplicate names into a `MemTable` at all?
#[tokio::test]
async fn reachability_from_sql() -> Result<()> {
    let schema = int_schema(&["k", "k"]);
    for sorted in [false, true] {
        let ctx = SessionContext::new();
        let mut table = MemTable::try_new(
            Arc::clone(&schema),
            vec![vec![batch(&schema, &[vec![1, 2]])]],
        )?;
        if sorted {
            table = table.with_sort_order(vec![vec![col("k").sort(true, false)]]);
        }
        ctx.register_table("t", Arc::new(table))?;
        let result = async {
            ctx.sql("SELECT * FROM t").await?.create_physical_plan().await
        }
        .await;
        match result {
            Ok(plan) => println!(
                "sorted={sorted}: PLANNED\n{}",
                displayable(plan.as_ref()).indent(false)
            ),
            Err(e) => println!("sorted={sorted}: rejected: {e}"),
        }
    }

    let ctx = SessionContext::new();
    let cached = async {
        ctx.sql("SELECT a.k, b.k FROM (VALUES (1)) a(k), (VALUES (1)) b(k)")
            .await?
            .cache()
            .await
    }
    .await;
    match cached {
        Ok(df) => println!("cache() of a join with two k: ok, {:?}", df.schema()),
        Err(e) => println!("cache() of a join with two k: rejected: {e}"),
    }
    Ok(())
}

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }
}

#[derive(Clone, Copy, Debug)]
enum Key {
    Col(usize),
    Sum(usize, usize),
}

#[derive(Clone, Copy, Debug)]
struct SortKey {
    key: Key,
    desc: bool,
}

fn compare(keys: &[SortKey], a: &[i32], b: &[i32]) -> Ordering {
    keys.iter().fold(Ordering::Equal, |acc, k| {
        acc.then_with(|| {
            let value = |r: &[i32]| match k.key {
                Key::Col(i) => r[i],
                Key::Sum(i, j) => r[i] + r[j],
            };
            let ordering = value(a).cmp(&value(b));
            if k.desc { ordering.reverse() } else { ordering }
        })
    })
}

fn holds(keys: &[SortKey], rows: &[Vec<i32>]) -> bool {
    rows.windows(2)
        .all(|w| compare(keys, &w[0], &w[1]) != Ordering::Greater)
}

fn to_physical(keys: &[SortKey], names: &[&str]) -> Option<LexOrdering> {
    let column =
        |i: usize| Arc::new(Column::new(names[i], i)) as Arc<dyn PhysicalExpr>;
    LexOrdering::new(keys.iter().map(|k| {
        let expr = match k.key {
            Key::Col(i) => column(i),
            Key::Sum(i, j) => Arc::new(BinaryExpr::new(column(i), Operator::Plus, column(j)))
                as Arc<dyn PhysicalExpr>,
        };
        let options = SortOptions {
            descending: k.desc,
            nulls_first: false,
        };
        PhysicalSortExpr::new(expr, options)
    }))
}

/// Reads an ordering reported by a source back into keys, checking column names
fn from_physical(ordering: &LexOrdering, names: &[&str]) -> Vec<SortKey> {
    let index = |e: &Arc<dyn PhysicalExpr>| {
        let c = e.downcast_ref::<Column>().expect("column");
        assert_eq!(c.name(), names[c.index()], "stale column name");
        c.index()
    };
    ordering
        .iter()
        .map(|s| {
            let key = match s.expr.downcast_ref::<BinaryExpr>() {
                Some(b) => Key::Sum(index(b.left()), index(b.right())),
                None => Key::Col(index(&s.expr)),
            };
            SortKey {
                key,
                desc: s.options.descending,
            }
        })
        .collect()
}

fn random_keys(rng: &mut Rng, width: usize, len: usize) -> Vec<SortKey> {
    (0..len)
        .map(|_| {
            let i = rng.below(width);
            let key = if rng.below(4) == 0 {
                Key::Sum(i, (i + 1 + rng.below(width - 1)) % width)
            } else {
                Key::Col(i)
            };
            SortKey {
                key,
                desc: rng.below(2) == 0,
            }
        })
        .collect()
}

#[derive(Default, Debug)]
struct Tally {
    checks: usize,
    unsound: usize,
    lost: usize,
}

/// `kept[out]` is the original column behind output column `out`
fn check(
    source: &MemorySourceConfig,
    kept: &[usize],
    names: &[&str],
    declared: &[Vec<SortKey>],
    rows: &[Vec<i32>],
    tally: &mut Tally,
) -> Result<()> {
    tally.checks += 1;
    let out_names: Vec<&str> = kept.iter().map(|&i| names[i]).collect();
    let out_rows: Vec<Vec<i32>> = rows
        .iter()
        .map(|r| kept.iter().map(|&i| r[i]).collect())
        .collect();

    // Soundness: every ordering the source reports holds on its output
    if source
        .sort_information()
        .iter()
        .any(|o| !holds(&from_physical(o, &out_names), &out_rows))
    {
        tally.unsound += 1;
    }

    // Completeness: the surviving prefix of each declared ordering is reported
    let position = |i: usize| kept.iter().position(|&k| k == i);
    for keys in declared {
        let prefix: Vec<SortKey> = keys
            .iter()
            .map_while(|k| {
                let key = match k.key {
                    Key::Col(i) => Key::Col(position(i)?),
                    Key::Sum(i, j) => Key::Sum(position(i)?, position(j)?),
                };
                Some(SortKey { key, desc: k.desc })
            })
            .collect();
        if let Some(expected) = to_physical(&prefix, &out_names)
            && !source.eq_properties().ordering_satisfy(expected.clone())?
        {
            if tally.lost < 2 {
                let declared: Vec<_> = declared
                    .iter()
                    .filter_map(|k| to_physical(k, names))
                    .collect();
                println!(
                    "LOST names={names:?} declared={} kept={kept:?} expected=[{expected}] reported={}",
                    show(&declared),
                    show(source.sort_information())
                );
            }
            tally.lost += 1;
            break;
        }
    }
    Ok(())
}

#[test]
fn randomized_soundness_and_completeness() -> Result<()> {
    let mut failures = vec![];
    for (mode, pool) in [
        ("unique", &["a", "b", "c", "d"][..]),
        ("repeated", &["a", "b"][..]),
    ] {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        let (mut built, mut pushed) = (Tally::default(), Tally::default());
        let (mut diff_exact, mut diff_first, mut diff_semantic) = (0, 0, 0);
        let mut examples = vec![];
        for case in 0..20_000 {
            let names: Vec<&str> = if mode == "unique" {
                pool.to_vec()
            } else {
                (0..4).map(|_| pool[rng.below(2)]).collect()
            };
            let schema = int_schema(&names);
            let mut rows: Vec<Vec<i32>> = (0..6)
                .map(|_| (0..4).map(|_| rng.below(3) as i32).collect())
                .collect();
            let len = 1 + rng.below(3);
            let mut declared = vec![random_keys(&mut rng, 4, len)];
            rows.sort_by(|a, b| compare(&declared[0], a, b));
            for _ in 0..3 {
                let len = 1 + rng.below(3);
                let other = random_keys(&mut rng, 4, len);
                if declared.len() < 3 && holds(&other, &rows) {
                    declared.push(other);
                }
            }
            let orderings: Vec<LexOrdering> = declared
                .iter()
                .filter_map(|k| to_physical(k, &names))
                .collect();

            let random_indices = |rng: &mut Rng, width: usize| -> Vec<usize> {
                let len = 1 + rng.below(4);
                (0..len).map(|_| rng.below(width)).collect()
            };
            let initial = (rng.below(2) == 0).then(|| random_indices(&mut rng, 4));
            let kept = initial.clone().unwrap_or_else(|| (0..4).collect());

            let source = MemorySourceConfig::try_new(
                &[vec![batch(&schema, &rows)]],
                Arc::clone(&schema),
                initial,
            )?
            .try_with_sort_information(orderings)?;
            check(&source, &kept, &names, &declared, &rows, &mut built)?;

            let next = random_indices(&mut rng, kept.len());
            let out_schema = Arc::new(schema.project(&kept)?);
            let projection = ProjectionExprs::from_indices(&next, &out_schema);
            let swapped = source.try_swapping_with_projection(&projection)?.unwrap();
            let swapped = swapped.downcast_ref::<MemorySourceConfig>().unwrap();
            let kept_next: Vec<usize> = next.iter().map(|&i| kept[i]).collect();
            check(swapped, &kept_next, &names, &declared, &rows, &mut pushed)?;

            // Difference from the name-based helper, meaningful for unique names
            let final_schema = Arc::new(schema.project(&kept_next)?);
            let by_name = project_orderings(source.sort_information(), &final_schema);
            let now = swapped.sort_information();
            if by_name.as_slice() != now {
                diff_exact += 1;
                if by_name.first() != now.first() {
                    diff_first += 1;
                    if examples.len() < 3 {
                        examples.push(format!(
                            "case {case}: kept={kept_next:?} by name={} now={}",
                            show(&by_name),
                            show(now)
                        ));
                    }
                }
                let other = datafusion_physical_expr::EquivalenceProperties::new_with_orderings(
                    Arc::clone(&final_schema),
                    by_name.clone(),
                );
                let ours = swapped.eq_properties();
                let mut same = true;
                for o in &by_name {
                    same &= ours.ordering_satisfy(o.clone())?;
                }
                for o in now {
                    same &= other.ordering_satisfy(o.clone())?;
                }
                if !same {
                    diff_semantic += 1;
                }
            }
        }
        println!("[{mode}] at construction: {built:?}");
        println!("[{mode}] after pushdown:  {pushed:?}");
        println!(
            "[{mode}] vs name-based: list differs={diff_exact}, first (shown in EXPLAIN) differs={diff_first}, meaning differs={diff_semantic}"
        );
        for example in &examples {
            println!("[{mode}]   {example}");
        }
        if built.unsound + built.lost + pushed.unsound + pushed.lost > 0 {
            failures.push(mode);
        }
    }
    assert!(failures.is_empty(), "failed for names: {failures:?}");
    Ok(())
}
