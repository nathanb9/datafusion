//! Scratch timing for https://github.com/apache/datafusion/issues/28907. Not for merging.

use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

use arrow::datatypes::{DataType, Field, Schema};
use datafusion_datasource::memory::MemorySourceConfig;
use datafusion_datasource::source::DataSource;
use datafusion_physical_expr::expressions::Column;
use datafusion_physical_expr::projection::ProjectionExprs;
use datafusion_physical_expr_common::sort_expr::{LexOrdering, PhysicalSortExpr};

#[test]
fn time_projection_pushdown() {
    for width in [10usize, 100, 1000] {
        let schema = Arc::new(Schema::new(
            (0..width)
                .map(|i| Field::new(format!("c{i}"), DataType::Int32, false))
                .collect::<Vec<_>>(),
        ));
        let ordering = LexOrdering::new((0..3).map(|i| {
            PhysicalSortExpr::new_default(Arc::new(Column::new(&format!("c{i}"), i)))
        }))
        .unwrap();
        let reversed: Vec<usize> = (0..width).rev().collect();
        let projection = ProjectionExprs::from_indices(&reversed, &schema);
        for sorted in [false, true] {
            let mut source =
                MemorySourceConfig::try_new(&[vec![]], Arc::clone(&schema), None)
                    .unwrap();
            if sorted {
                source = source
                    .try_with_sort_information(vec![ordering.clone()])
                    .unwrap();
            }
            let iterations = 2000;
            let mut best = f64::MAX;
            for _ in 0..5 {
                let start = Instant::now();
                for _ in 0..iterations {
                    black_box(
                        source
                            .try_swapping_with_projection(black_box(&projection))
                            .unwrap(),
                    );
                }
                best = best.min(start.elapsed().as_secs_f64() * 1e6 / iterations as f64);
            }
            println!("TIMING width={width} sorted={sorted}: {best:.2} us per pushdown");
        }
    }
}
