use clap::Parser;
use std::path::PathBuf;
use std::time::SystemTime;

use simulated_annealing_new::{SimulatedAnnealing, Objective};

#[derive(Parser, Debug)]
#[command(version = "1.0.0", author = "Stefan L. <stefan.lang@med.lu.se>")]
struct Opts {
    /// Input TSV table: first column is rowname, remaining columns are numeric
    #[arg(short, long)]
    infile: String,

    /// Column separator (default: tab). Use "\\t" for tab.
    #[arg(short, long, default_value = "\\t")]
    sep: String,

    /// Number of clusters (k)
    #[arg(short = 'k', long)]
    clusters: usize,

    /// Starting temperature
    #[arg(long, default_value_t = 2.0)]
    temp: f32,

    /// Cooling factor (multiply temperature by this each step)
    /// Typical: 0.99..0.999; smaller -> faster cooling
    #[arg(long, default_value_t = 0.995)]
    cool: f32,

    /// Maximum number of iterations
    #[arg(long, default_value_t = 50_000)]
    max_it: usize,

    /// RNG seed (for reproducibility)
    #[arg(long, default_value_t = 0)]
    seed: u64,

    /// Output directory
    #[arg(short, long, default_value = "/tmp/sim_an")]
    outpath: String,

    /// Print progress
    #[arg(long)]
    verbose: bool,

    /// Use z-score normalization instead of min–max scaling
    #[arg(long)]
    zscore: bool,

    /// How should we sum the data?
    #[arg(long, default_value= "PairwiseMean" )]
    objective:Objective


}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let now = SystemTime::now();
    let opts: Opts = Opts::parse();

    // parse separator
    let sep: char = if opts.sep == "\\t" { '\t' } else { opts.sep.chars().next().unwrap_or('\t') };

    // prepare output paths
    let outdir = PathBuf::from(&opts.outpath);
    std::fs::create_dir_all(&outdir)?;

    let clusters_tsv = outdir.join("clusters.tsv");
    let cluster_genes = outdir.join("cluster_genes.txt");

    // Construct SA object from TSV (Array2D-backed)
    let mut sim = SimulatedAnnealing::new_from_tsv(&opts.infile, opts.clusters, opts.temp, sep, opts.objective )
        .map_err(|e| format!("Failed to load infile: {e}"))?;

    // Paper preprocessing: 0..1 scale + all-vs-all distance matrix
    if opts.zscore {
        sim.zscore_and_build_dist();
    } else {
        sim.scale_01_and_build_dist();
    }

    // Non-empty init + cached pair sums
    // NOTE: these methods must exist in the refactored SimulatedAnnealing
    // If you named them slightly differently, rename here accordingly.
    {
        use rand::SeedableRng;
        use rand::rngs::StdRng;
        let mut rng = StdRng::seed_from_u64(opts.seed);
        sim.init_nonempty(&mut rng);
    }
    sim.init_pair_sums();

    println!("Initial compactness energy: {:.6}", sim.current_energy());

    // Run the FAST pairwise SA
    sim.sa_fast(opts.max_it, opts.cool, opts.seed, opts.verbose);

    println!("Final compactness energy: {:.6}", sim.current_energy());

    // Write outputs
    sim.write_clusters(clusters_tsv.to_str().unwrap(), '\t')?;
    sim.export_cluster_gene_lists(cluster_genes.to_str().unwrap())?;

    eprintln!("Wrote: {}", clusters_tsv.display());
    eprintln!("Wrote: {}", cluster_genes.display());

    let _ = sim.plot( &opts.outpath );


    // Timing
    if let Ok(elapsed) = now.elapsed() {
        let ms = elapsed.as_millis();
        let mil = ms % 1000;
        let s = (ms / 1000) % 60;
        let m = (ms / (1000 * 60)) % 60;
        let h = ms / (1000 * 60 * 60);
        eprintln!("finished in {h} h {m} min {s} sec {mil} ms");
    }

    Ok(())
}
