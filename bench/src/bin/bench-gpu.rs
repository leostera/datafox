//! Warm-environment A/B benchmark comparing CPU `datafox` vs. `--features gpu` across
//! the full suite at a given size (default `l`), verifying exact answer counts and parity.

#[cfg(not(feature = "gpu"))]
fn main() {
    eprintln!("bench-gpu requires `--features gpu`");
    std::process::exit(2);
}

#[cfg(feature = "gpu")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::path::Path;
    use std::sync::Arc;
    use std::time::Instant;

    use datafox::{
        DatafoxEnvironment, FactColumn, GpuAccelerator, InMemoryStorage, PlanningCache,
        evaluate_in, parse_program,
    };
    use datafox_bench::data;
    use datafox_bench::workload::{Column, WORKLOADS};

    let mut runs = 3_usize;
    let mut size = "l".to_string();
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--runs" => {
                runs = args.next().ok_or("--runs needs a number")?.parse()?;
            }
            "--size" => {
                size = args.next().ok_or("--size needs s|m|l")?;
            }
            other => return Err(format!("unknown flag `{other}`").into()),
        }
    }

    let t0 = Instant::now();
    let gpu = Arc::new(GpuAccelerator::new()?);
    let init_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "GPU: {} (init={:.2} ms, runs={runs}, size={size})",
        gpu.device_name(),
        init_ms
    );

    let cpu_env = DatafoxEnvironment::builder()
        .with_planning_cache(PlanningCache::unbounded())
        .build();
    let gpu_env = DatafoxEnvironment::builder()
        .with_planning_cache(PlanningCache::unbounded())
        .with_gpu(Arc::clone(&gpu))
        .build();

    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let data_dir = manifest.join("data");

    println!(
        "{:<12} {:>10} {:>10} {:>10} {:>10} {:>10}",
        "workload", "load_ms", "cpu_ms", "gpu_ms", "speedup", "parity"
    );

    for workload in WORKLOADS {
        let Some((_, dataset)) = workload.sizes.iter().find(|(name, _)| *name == size) else {
            return Err(format!("unknown size `{size}` for {}", workload.name).into());
        };
        let (dir, _) = data::ensure(&data_dir, dataset)?;
        let source = std::fs::read_to_string(
            manifest
                .join("workloads")
                .join(workload.program.name)
                .join("program.dfx"),
        )?;
        let program = parse_program(&source)?;

        let tl = Instant::now();
        let mut storage = InMemoryStorage::new();
        for input in workload.program.inputs {
            let text = std::fs::read(dir.join(format!("{}.facts", input.name)))?;
            let columns: Vec<FactColumn> = input
                .columns
                .iter()
                .map(|c| match c {
                    Column::Number => FactColumn::Integer,
                    Column::Symbol => FactColumn::Symbol,
                })
                .collect();
            storage.load_facts(input.name, &columns, &text)?;
        }
        let load_ms = tl.elapsed().as_secs_f64() * 1000.0;

        let mut cpu_times = Vec::with_capacity(runs);
        let mut cpu_sizes = Vec::new();
        for i in 0..runs {
            let t = Instant::now();
            let derived = evaluate_in(&cpu_env, &program, &storage, None)?;
            cpu_times.push(t.elapsed().as_secs_f64() * 1000.0);
            if i == 0 {
                cpu_sizes = workload
                    .program
                    .outputs
                    .iter()
                    .map(|o| (o.name, derived.len(o.name)))
                    .collect();
            }
        }

        let mut gpu_times = Vec::with_capacity(runs);
        let mut gpu_sizes = Vec::new();
        for i in 0..runs {
            let t = Instant::now();
            let derived = evaluate_in(&gpu_env, &program, &storage, None)?;
            gpu_times.push(t.elapsed().as_secs_f64() * 1000.0);
            if i == 0 {
                gpu_sizes = workload
                    .program
                    .outputs
                    .iter()
                    .map(|o| (o.name, derived.len(o.name)))
                    .collect();
            }
        }

        cpu_times.sort_by(f64::total_cmp);
        gpu_times.sort_by(f64::total_cmp);
        let cpu_med = cpu_times[cpu_times.len() / 2];
        let gpu_med = gpu_times[gpu_times.len() / 2];
        let ratio = cpu_med / gpu_med;
        let parity = if cpu_sizes == gpu_sizes {
            "EXACT"
        } else {
            "MISMATCH"
        };
        println!(
            "{:<12} {:>10.2} {:>10.2} {:>10.2} {:>9.2}x {:>10}",
            workload.name, load_ms, cpu_med, gpu_med, ratio, parity
        );
        if cpu_sizes != gpu_sizes {
            return Err(format!(
                "size mismatch on {}: cpu={cpu_sizes:?} gpu={gpu_sizes:?}",
                workload.name
            )
            .into());
        }
    }
    Ok(())
}
