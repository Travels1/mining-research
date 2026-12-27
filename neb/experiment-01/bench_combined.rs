// Research benchmark: exactly two current mainnet slots, fixed work, sorted hits.
// Add as node/crates/neb-gpuminer/examples/bench_combined.rs (CUDA feature).
use neb_gpuminer::cuda::{Cuda2Scanner, CudaCombiner};
use neb_gpuminer::{CombinedScan, Scanner};
use neb_pow::shares::{load_datasets, Model};
use std::{path::Path, time::Instant};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    assert!(args.len() == 3 || args.len() == 4, "usage: bench_combined DATASET DEVICE [table|direct]");
    let device: usize = args[2].parse().expect("device");
    let mode = args.get(3).map(String::as_str).unwrap_or("table");
    assert!(mode == "table" || mode == "direct");
    let datasets = load_datasets(Path::new(&args[1]), None).expect("mainnet dataset");
    assert_eq!(datasets.len(), 2, "requires both model slots");
    const BATCH: u32 = 8192;
    const SCANS: u32 = 16;
    const REPS: usize = 5;
    let t = Instant::now();
    let mut scanners: Vec<Cuda2Scanner> = datasets.iter().enumerate().map(|(slot, ds)| {
        let model = Model::from_seed_arch(ds.arch(), &[5+slot as u8;32]);
        let f = if mode == "table" { Cuda2Scanner::open_table } else { Cuda2Scanner::open };
        f(device, &**ds, &model, BATCH, BATCH).expect("open scanner")
    }).collect();
    let init = t.elapsed().as_secs_f64();
    let mut combiner = CudaCombiner::open(device, 2, BATCH, BATCH).expect("combiner");
    // A separate second state; include rebuild-time measurement (not in kernel rate).
    let t=Instant::now();
    for (slot, (scanner, ds)) in scanners.iter_mut().zip(&datasets).enumerate() {
        let model = Model::from_seed_arch(ds.arch(), &[19+slot as u8;32]);
        scanner.set_weights(&model).expect("model");
    }
    let rebuild=t.elapsed().as_secs_f64();
    let mut scan = CombinedScan {
        scanners: scanners.iter_mut().enumerate().map(|(slot,s)| (slot, s as &mut dyn Scanner)).collect(),
        combiner: &mut combiner,
    };
    let mut header=[0u8;80];
    for (i,b) in header[..76].iter_mut().enumerate() { *b=(i as u8).wrapping_mul(37).wrapping_add(17); }
    let mut bound=[255u8;32]; bound[31]=3;
    let run = |scan: &mut CombinedScan<'_>| {
        let start=Instant::now();
        let mut all=Vec::new();
        for s in 0..SCANS {
            let hits=scan.scan(&header,s*BATCH,BATCH,&bound).expect("scan");
            all.extend(hits);
        }
        let elapsed=start.elapsed().as_secs_f64();
        all.sort_unstable();
        assert!(all.windows(2).all(|w|w[0]!=w[1]),"duplicate hit");
        assert!(all.iter().all(|&n|n < BATCH*SCANS),"out-of-range hit");
        let mut h=blake3::Hasher::new();
        for n in &all { h.update(&n.to_le_bytes()); }
        (BATCH as f64*SCANS as f64/elapsed,all.len(),h.finalize())
    };
    let (_,count,digest)=run(&mut scan);
    let mut rates=Vec::new();
    for _ in 0..REPS {
        let (rate,c,d)=run(&mut scan);
        assert_eq!((c,d),(count,digest),"nondeterministic hits");
        rates.push(rate);
    }
    rates.sort_by(|a,b|a.partial_cmp(b).unwrap());
    println!("mode={mode} device={device} attempts={} hits={count} sorted_hits_blake3={digest} median_hs={:.1} min_hs={:.1} max_hs={:.1} initial_s={init:.3} rebuild_s={rebuild:.3}",BATCH*SCANS,rates[REPS/2],rates[0],rates[REPS-1]);
}
