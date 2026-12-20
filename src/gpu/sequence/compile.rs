//! Only creation of independent pipelines is parallel. Descriptor sets,
//! mutable command buffers and the submission queue stay on the caller.
use super::*;
use rayon::prelude::*;
use std::collections::HashSet;

fn entries(ops: &[Op]) -> Vec<&'static str> {
    let mut seen = HashSet::new();
    ops.iter()
        .map(|o| o.kernel)
        .filter(|k| seen.insert(*k))
        .collect()
}

impl Sequence {
    pub(super) fn compile(&mut self, ops: &[Op]) -> Result<()> {
        let names = entries(ops);
        // The module set is immutable during compilation. Its Drop runs
        // after all workers finish, also on partial or failed builds.
        let modules = Modules::load(&self.ctx, &names, "Sequence")?;
        let start = Instant::now();
        let threads = crate::tuning::setting("ISKRA_COMPILE_THREADS")
            .map(|v| v.parse::<usize>())
            .transpose()
            .context("ISKRA_COMPILE_THREADS must be a number")?
            .unwrap_or(1);
        ensure!(
            (1..=8).contains(&threads),
            "ISKRA_COMPILE_THREADS must be 1..=8"
        );
        self.compile_threads = threads.min(names.len()).max(1);
        let max_width = self.ctx.max_width;
        let layout = self.layout;
        let build = |kernel: &'static str| -> Result<vk::Pipeline> {
            let width = if matches!(kernel, "main32" | "multi_mv32") {
                32
            } else {
                16
            };
            ensure!(width <= max_width, "Нет поддержки SIMD{width}");
            modules.pipeline(kernel, width, layout)
        };
        if self.compile_threads == 1 {
            for k in names {
                self.pipelines.insert(k, build(k)?);
            }
        } else {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(self.compile_threads)
                .build()?;
            let results: Vec<_> = pool.install(|| names.par_iter().copied().map(build).collect());
            // Register *all* successes before propagating a failure. Sequence
            // owns the Vulkan handles and frees them on every error path.
            let mut error = None;
            for (k, result) in names.into_iter().zip(results) {
                match result {
                    Ok(handle) => {
                        self.pipelines.insert(k, handle);
                    }
                    Err(e) if error.is_none() => error = Some(e),
                    Err(_) => {}
                }
            }
            if let Some(e) = error {
                return Err(e);
            }
        }
        self.compile_s = start.elapsed().as_secs_f64();
        Ok(())
    }
}

#[test]
fn stable_order_and_separate_subgroup_sizes() {
    let ops = ["main32", "gqa_merge", "main", "main32", "main", "gqa_merge"].map(|kernel| Op {
        kernel,
        groups: [1; 3],
        inputs: vec![],
        push: vec![],
    });
    assert_eq!(entries(&ops), ["main32", "gqa_merge", "main"]);
}
