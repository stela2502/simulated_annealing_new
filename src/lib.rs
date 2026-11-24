// simulated_annealing_pairwise_fast.rs
//
// Fast simulated annealing clustering using
//   * pairwise mean Euclidean distance (paper objective)
//   * per-row min–max scaling to [0,1]
//   * O(|A| + |B|) delta updates per move
//
// Data layout:
//   - rows = genes (or items to cluster)
//   - columns = time points / features
//
// Dependencies (Cargo.toml):
//   array2d = "0.3"
//   rand    = "0.8"

use array2d::Array2D;
use rand::{Rng, SeedableRng};
use rand::rngs::StdRng;
use rand::prelude::SliceRandom;

use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

use plotters::backend::BitMapBackend;
use plotters::prelude::*;
use plotters::coord::Shift;

use clap::ValueEnum;

mod plot_content;

use crate::plot_content::*;

/// Main state for simulated annealing clustering.
///
/// The key idea is:
/// - keep a *fixed* all-vs-all distance matrix
/// - cache per-cluster pairwise distance sums
/// - update only affected clusters when a gene moves
pub struct SimulatedAnnealing {
    /// Normalized expression data (n_rows × n_time)
    pub data: Array2D<f32>,

    /// Row identifiers (gene names)
    pub rownames: Vec<String>,

    /// Cluster assignment per row
    pub clusters: Vec<usize>,

    /// Number of clusters
    pub k: usize,

    /// Current temperature
    pub temp: f32,

    /// Precomputed all-vs-all Euclidean distances
    pub dist: Array2D<f32>,

    /// How do we want to sum up the clusters?
    pub objective: Objective,

    // ---- cached state for fast updates ----

    /// members[c] = list of row indices currently in cluster c
    members: Vec<Vec<usize>>,

    /// sum[c][t] = Σ x_i[t] for rows i in cluster c
    sum: Vec<Vec<f32>>,

    /// pos_in_cluster[i] = position of row i inside members[clusters[i]]
    pos_in_cluster: Vec<usize>,

    /// Number of rows per cluster
    counts: Vec<usize>,

    /// Cached per-cluster scalar statistic used by the selected objective.
    ///
    /// - PairwiseMean: pair_sum[c] = Σ_{i<j in cluster c} dist(i,j)
    /// - Variance:     pair_sum[c] = Σ_{i in cluster c} ||xi||²
    pair_sum: Vec<f32>,

    /// Mean pairwise distance Ek per cluster
    ek: Vec<f32>,

    /// Global compactness energy (mean over clusters)
    e_compact: f32,


}


#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum Objective {
    /// Mean within-cluster pairwise distance:
    ///   Ek = (Σ_{i<j in c} d(i,j)) / C(nc,2)
    PairwiseMean,

    /// Variance around the cluster mean (k-means SSE / variance form):
    ///   Ek = (Σ ||xi||² - ||Σ xi||² / nc) / nc
    Variance,
}



struct Proposal {
    from: usize,
    to: usize,
    x: usize,

    cf: usize,
    ct: usize,

    // "pair_sum" after move for from/to (meaning depends on objective)
    pair_from_new: f32,
    pair_to_new: f32,

    // "ek" after move for from/to
    ekf_new: f32,
    ekt_new: f32,

    // only for Variance (None for PairwiseMean)
    sum_from_new: Option<Vec<f32>>,
    sum_to_new: Option<Vec<f32>>,

    // global energy after move
    e_new: f32,
}


/// Number of unordered pairs C(n,2).
///
/// Kept as a helper to make the Ek formula readable.
#[inline]
fn comb2(n: usize) -> f32 {
    if n < 2 {
        0.0
    } else {
        (n as f32) * ((n - 1) as f32) * 0.5
    }
}


#[inline]
fn ek_pairwise_mean(pair_sum: f32, n: usize) -> f32 {
    //if n < 2 { 1e9 } else { pair_sum / comb2(n) }
    if n < 2 { 1e9 } else { pair_sum }
}

#[inline]
fn ek_variance(n: usize, sum: &[f32], sumsq: f32) -> f32 {
    if n < 2 { return 1e9; }
    let mut norm_sum2 = 0.0f32;
    for &v in sum { norm_sum2 += v * v; }
    //(sumsq - norm_sum2 / (n as f32)) / (n as f32)
    sumsq - norm_sum2 / (n as f32) 
}


impl SimulatedAnnealing {
    /// Read a TSV file where:
    ///   - first column = row name
    ///   - remaining columns = numeric values
    ///
    /// Returns a SimulatedAnnealing object with data loaded,
    /// but without scaling, distances, or cluster assignments yet.
    pub fn new_from_tsv(
        file_path: &str,
        k: usize,
        temp: f32,
        sep: char,
        objective: Objective,
    ) -> Result<Self, String> {
        let (rownames, data) = Self::read_table_array2d(file_path, sep)?;
        let n = rownames.len();

        if k < 1 || k > n {
            return Err("k must be between 1 and number of rows".into());
        }

        Ok(Self {
            data,
            rownames,
            clusters: vec![0; n],
            k,
            temp,
            dist: Array2D::filled_with(0.0, n, n),
            members: vec![Vec::new(); k],
            pos_in_cluster: vec![0; n],
            counts: vec![0; k],
            pair_sum: vec![0.0; k],
            ek: vec![0.0; k],
            e_compact: 0.0,
            objective,
            sum: vec![vec![0.0f32; n]; k],
        })
    }

    fn apply_membership_move(&mut self, x: usize, from: usize, to: usize) {
        let pos = self.pos_in_cluster[x];
        let last = *self.members[from].last().unwrap();
        self.members[from].swap_remove(pos);
        if x != last {
            self.pos_in_cluster[last] = pos;
        }

        self.pos_in_cluster[x] = self.members[to].len();
        self.members[to].push(x);

        self.clusters[x] = to;
    }

    fn commit_move(&mut self, p: Proposal) {
        let from = p.from;
        let to = p.to;

        self.counts[from] = p.cf;
        self.counts[to]   = p.ct;

        self.pair_sum[from] = p.pair_from_new;
        self.pair_sum[to]   = p.pair_to_new;

        self.ek[from] = p.ekf_new;
        self.ek[to]   = p.ekt_new;

        if let Objective::Variance = self.objective {
            self.sum[from] = p.sum_from_new.unwrap();
            self.sum[to]   = p.sum_to_new.unwrap();
        }

        self.e_compact = p.e_new;
    }

    fn propose_move(&self, x: usize, from: usize, to: usize) -> Proposal {
        let cf = self.counts[from] - 1;
        let ct = self.counts[to] + 1;

        match self.objective {
            Objective::PairwiseMean => {
                // compute s_from / s_to using distance matrix
                let mut s_from = 0.0f32;
                for &i in &self.members[from] {
                    if i != x { s_from += self.dist[(x, i)]; }
                }

                let mut s_to = 0.0f32;
                for &i in &self.members[to] {
                    s_to += self.dist[(x, i)];
                }

                let pair_from_new = self.pair_sum[from] - s_from;
                let pair_to_new   = self.pair_sum[to]   + s_to;

                let ekf_new = ek_pairwise_mean(pair_from_new, cf);
                let ekt_new = ek_pairwise_mean(pair_to_new,   ct);

                let e_new = self.e_compact
                    + (ekf_new - self.ek[from]) / (self.k as f32)
                    + (ekt_new - self.ek[to])   / (self.k as f32);

                Proposal {
                    from, to, x, cf, ct,
                    pair_from_new, pair_to_new,
                    ekf_new, ekt_new,
                    sum_from_new: None,
                    sum_to_new: None,
                    e_new,
                }
            }

            Objective::Variance => {
                // pair_sum now means Σ ||xi||² in the cluster
                let t = self.data.num_columns();

                // ||x||²
                let mut x_norm2 = 0.0f32;
                for j in 0..t {
                    let v = self.data[(x, j)];
                    x_norm2 += v * v;
                }

                let pair_from_new = self.pair_sum[from] - x_norm2;
                let pair_to_new   = self.pair_sum[to]   + x_norm2;

                // update cluster sum vectors
                let mut sum_from_new = self.sum[from].clone();
                let mut sum_to_new   = self.sum[to].clone();
                for j in 0..t {
                    let v = self.data[(x, j)];
                    sum_from_new[j] -= v;
                    sum_to_new[j]   += v;
                }

                let ekf_new = ek_variance(cf, &sum_from_new, pair_from_new);
                let ekt_new = ek_variance(ct, &sum_to_new,   pair_to_new);

                let e_new = self.e_compact
                    + (ekf_new - self.ek[from]) // "the old way: do this, too" / (self.k as f32)
                    + (ekt_new - self.ek[to]); // "the old way: do this, too"  / (self.k as f32);

                Proposal {
                    from, to, x, cf, ct,
                    pair_from_new, pair_to_new,
                    ekf_new, ekt_new,
                    sum_from_new: Some(sum_from_new),
                    sum_to_new: Some(sum_to_new),
                    e_new,
                }
            }
        }
    }

    /// Read a table into an Array2D<f32>.
    ///
    /// This keeps file I/O isolated and makes the rest of the code
    /// independent of how the data was loaded.
    fn read_table_array2d(
        file_path: &str,
        sep: char,
    ) -> Result<(Vec<String>, Array2D<f32>), String> {
        let file = File::open(Path::new(file_path))
            .map_err(|e| e.to_string())?;
        let reader = BufReader::new(file);

        let mut names = Vec::new();
        let mut rows: Vec<Vec<f32>> = Vec::new();

        for line in reader.lines() {
            let line = line.map_err(|e| e.to_string())?;
            let mut parts = line.split(sep);

            let name = parts.next().unwrap().trim();
            if name.is_empty() {
                continue; // header or empty line
            }

            let values: Vec<f32> = parts
                .map(|x| x.parse::<f32>())
                .collect::<Result<_, _>>()
                .map_err(|_| "Failed to parse numeric value".to_string())?;

            if values.is_empty() {
                continue;
            }

            names.push(name.to_string());
            rows.push(values);
        }

        let n = rows.len();
        let m = rows[0].len();

        let mut flat = Vec::with_capacity(n * m);
        for r in rows {
            flat.extend(r);
        }

        let data = Array2D::from_row_major(&flat, n, m)
            .map_err(|_| "Failed to build Array2D".to_string())?;

        Ok((names, data))
    }

    /// Per-row z-score normalization (mean = 0, sd = 1),
    /// followed by building the all-vs-all distance matrix.
    ///
    /// This is the alternative preprocessing often used in gene-expression
    /// clustering when relative temporal shape (not absolute scale) matters.
    ///
    /// Rows with (near-)zero variance are left as zeros to avoid NaNs.
    pub fn zscore_and_build_dist(&mut self) {
        let n = self.data.num_rows();
        let t = self.data.num_columns();

        // z-score each row independently
        for r in 0..n {
            let mut sum = 0.0f32;
            let mut sumsq = 0.0f32;

            for c in 0..t {
                let v = *self.data.get(r, c).unwrap();
                sum += v;
                sumsq += v * v;
            }

            let mean = sum / (t as f32);
            let var = (sumsq / (t as f32)) - mean * mean;
            let sd = var.max(0.0).sqrt();

            // guard against zero or near-zero variance
            if sd < 1e-8 {
                // flat row → set to zero
                for c in 0..t {
                    self.data.set(r, c, 0.0).unwrap();
                }
            } else {
                for c in 0..t {
                    let v = *self.data.get(r, c).unwrap();
                    self.data.set(r, c, (v - mean) / sd).unwrap();
                }
            }
        }

        // compute Euclidean distances
        for i in 0..n {
            for j in (i + 1)..n {
                let mut s = 0.0f32;
                for c in 0..t {
                    let d = self.data[(i, c)] - self.data[(j, c)];
                    s += d * d;
                }
                let dist = s.sqrt();
                self.dist[(i, j)] = dist;
                self.dist[(j, i)] = dist;
            }
        }
    }

    /// Per-row min–max scaling to [0,1],
    /// followed by building the all-vs-all distance matrix.
    ///
    /// This matches the preprocessing described in the paper/tutorial.
    pub fn scale_01_and_build_dist(&mut self) {
        let n = self.data.num_rows();
        let t = self.data.num_columns();

        // scale each row independently
        for r in 0..n {
            let mut minv = f32::INFINITY;
            let mut maxv = f32::NEG_INFINITY;

            for c in 0..t {
                let v = *self.data.get(r, c).unwrap();
                minv = minv.min(v);
                maxv = maxv.max(v);
            }

            let denom = (maxv - minv).max(1e-12);
            for c in 0..t {
                let v = *self.data.get(r, c).unwrap();
                self.data.set(r, c, (v - minv) / denom).unwrap();
            }
        }

        // compute Euclidean distances
        for i in 0..n {
            for j in (i + 1)..n {
                let mut s = 0.0;
                for c in 0..t {
                    let d = self.data[(i, c)] - self.data[(j, c)];
                    s += d * d;
                }
                let dist = s.sqrt();
                self.dist[(i, j)] = dist;
                self.dist[(j, i)] = dist;
            }
        }
    }

     pub fn init_pair_sums(&mut self) {
        match self.objective {
            Objective::PairwiseMean => self.init_pairwise_caches(),
            Objective::Variance => self.init_variance_caches(),
        }
    }
       
    fn init_pairwise_caches(&mut self) {
        self.pair_sum = vec![0.0; self.k];
        self.ek = vec![0.0; self.k];

        for c in 0..self.k {
            let m = &self.members[c];
            let mut s = 0.0f32;
            for a in 0..m.len() {
                for b in (a + 1)..m.len() {
                    s += self.dist[(m[a], m[b])];
                }
            }
            self.pair_sum[c] = s;
            self.ek[c] = ek_pairwise_mean(s, self.counts[c]);
        }

        self.e_compact = self.ek.iter().sum::<f32>();// store variance: / (self.k as f32);
    }

    fn init_variance_caches(&mut self) {
        let t = self.data.num_columns();

        self.sum = vec![vec![0.0; t]; self.k];
        self.pair_sum = vec![0.0; self.k]; // now: Σ ||xi||²
        self.ek = vec![0.0; self.k];

        for c in 0..self.k {
            let mut sumsq = 0.0f32;
            for &i in &self.members[c] {
                let mut norm2 = 0.0f32;
                for j in 0..t {
                    let v = self.data[(i, j)];
                    self.sum[c][j] += v;
                    norm2 += v * v;
                }
                sumsq += norm2;
            }
            self.pair_sum[c] = sumsq;
            self.ek[c] = ek_variance(self.counts[c], &self.sum[c], self.pair_sum[c]);
        }

        self.e_compact = self.ek.iter().sum::<f32>() / (self.k as f32);
    }

    /// Initialize cluster assignments such that no cluster is empty.
    ///
    /// This avoids a major failure mode of naive SA where
    /// empty clusters have zero energy and get rewarded.
    pub fn init_nonempty(&mut self, rng: &mut StdRng) {
        let n = self.rownames.len();

        let mut order: Vec<usize> = (0..n).collect();
        order.shuffle(rng);

        for c in 0..self.k {
            self.clusters[order[c]] = c;
        }
        for &i in &order[self.k..] {
            self.clusters[i] = rng.gen_range(0..self.k);
        }

        self.members = vec![Vec::new(); self.k];
        for (i, &c) in self.clusters.iter().enumerate() {
            self.pos_in_cluster[i] = self.members[c].len();
            self.members[c].push(i);
        }

        self.counts = self.members.iter().map(|v| v.len()).collect();
    }


    /// Run simulated annealing with fast delta updates.
    ///
    /// Each proposed move:
    ///   - picks one row
    ///   - moves it between two clusters
    ///   - updates only affected pair sums
    ///
    /// This keeps each step O(|A| + |B|) instead of O(n²).
    pub fn sa_fast(&mut self, iters: usize, cool: f32, seed: u64, verbose: bool) {
        let n = self.rownames.len();
        let mut rng = StdRng::seed_from_u64(seed);

        for step in 0..iters {
            let x = rng.gen_range(0..n);
            let from = self.clusters[x];

            if self.counts[from] <= 1 {
                self.temp *= cool;
                continue;
            }

            let mut to = rng.gen_range(0..self.k);
            while to == from {
                to = rng.gen_range(0..self.k);
            }

            // objective-specific proposal (ΔE + cache updates)
            let prop = self.propose_move(x, from, to);
            let de = prop.e_new - self.e_compact;

            let accept = de <= 0.0 || rng.gen_range(0.0..1.0) < (-de / self.temp).exp();

            if accept {
                self.apply_membership_move(x, from, to);
                self.commit_move(prop);
            }

            self.temp *= cool;

            if verbose && step % 5000 == 0 {
                println!(
                    "[SA fast {:?}] step={} T={:.4e} E={:.6}",
                    self.objective, step, self.temp, self.e_compact
                );
            }

            if self.temp < 1e-12 {
                break;
            }
        }
    }


    /// Write a simple TSV with rowname → cluster assignment.
    pub fn write_clusters(&self, path: &str, sep: char) -> std::io::Result<()> {
        let mut w = BufWriter::new(File::create(path)?);
        writeln!(w, "Row{}Cluster", sep)?;
        for (name, &c) in self.rownames.iter().zip(self.clusters.iter()) {
            writeln!(w, "{}{}{}", name, sep, c + 1)?;
        }
        Ok(())
    }

    pub fn current_energy(&self) -> f32 { self.e_compact }

    pub fn export_cluster_gene_lists(&self, path: &str) -> std::io::Result<()> {
        let mut w = BufWriter::new(File::create(path)?);
        for cluster_id in 0..self.k {
            write!(w, "{}:", cluster_id + 1)?;
            for &i in &self.members[cluster_id] {
                write!(w, " {}", self.rownames[i])?;
            }
            writeln!(w)?;
        }
        Ok(())
    }
}


// plotting interface

impl SimulatedAnnealing {
    /// Row i as Vec<f32> (for plotting convenience).
    pub fn row_as_vec(&self, i: usize) -> Vec<f32> {
        let t = self.data.num_columns();
        let mut v = Vec::with_capacity(t);
        for c in 0..t {
            v.push(self.data[(i, c)]);
        }
        v
    }

    /// All row indices in a cluster (works whether you store `members` or only `clusters`).
    pub fn cluster_rows(&self, cluster_id: usize) -> Vec<usize> {
        // If you have `members`, prefer returning that clone:
        // self.members[cluster_id].clone()

        // Otherwise derive from clusters:
        let mut ids = Vec::new();
        for (i, &c) in self.clusters.iter().enumerate() {
            if c == cluster_id {
                ids.push(i);
            }
        }
        ids
    }

    /// Cluster data as Vec<Vec<f32>> (each inner vec is a time course).
    pub fn cluster_rows_data_vec(&self, cluster_id: usize) -> Vec<Vec<f32>> {
        self.cluster_rows(cluster_id)
            .into_iter()
            .map(|i| self.row_as_vec(i))
            .collect()
    }

    /// Mean time-course of cluster data (Vec<Vec<f32>>).
    pub fn mean_timecourse(rows: &[Vec<f32>], n_time: usize) -> Vec<f32> {
        let mut mean = vec![0.0f32; n_time];
        if rows.is_empty() {
            return mean;
        }
        for row in rows {
            for (t, &y) in row.iter().enumerate() {
                mean[t] += y;
            }
        }
        let denom = rows.len() as f32;
        for v in &mut mean {
            *v /= denom;
        }
        mean
    }

    fn draw_cluster_panel<DB: DrawingBackend>(
        area: &DrawingArea<DB, Shift>,
        cluster_label: &str,
        rows: &[Vec<f32>],
        ctx: &PlotContext,
        style: &PlotStyle,
        show_axis_labels: bool,
    ) -> Result<(), Box<dyn std::error::Error>>
    where
        DB::ErrorType: 'static,
    {
        area.fill(&WHITE)?;

        if rows.is_empty() {
            area.draw(&Text::new(
                format!("{} (empty)", cluster_label),
                (10, 20),
                style.title_font.into_font(),
            ))?;
            return Ok(());
        }

        let mean = Self::mean_timecourse(rows, ctx.n_time);

        let mut chart = ChartBuilder::on(area)
            .margin(10)
            .caption(
                format!("{} (n={})", cluster_label, rows.len()),
                style.title_font.into_font(),
            )
            .x_label_area_size(if show_axis_labels { 18 } else { 8 })
            .y_label_area_size(if show_axis_labels { 28 } else { 10 })
            .build_cartesian_2d(0..(ctx.n_time - 1), ctx.y_min..ctx.y_max)?;

        let mut mesh = chart.configure_mesh();
        mesh.disable_mesh()
            .label_style(style.label_font.into_font())
            .axis_style(BLACK.stroke_width(1));

        if show_axis_labels {
            mesh.x_desc("Time").y_desc("Value");
        }
        mesh.draw()?;


        // light horizontal guides
        let guide_lines = 4;
        for i in 1..guide_lines {
            let y = ctx.y_min + (ctx.y_max - ctx.y_min) * (i as f32) / (guide_lines as f32);
            chart.draw_series(std::iter::once(PathElement::new(
                vec![(0, y), (ctx.n_time - 1, y)],
                style.grid_col.stroke_width(style.grid_w),
            )))?;
        }

        // spaghetti
        for row in rows {
            chart.draw_series(std::iter::once(PathElement::new(
                row.iter()
                    .enumerate()
                    .map(|(t, &y)| (t, y))
                    .collect::<Vec<_>>(),
                style.spaghetti.stroke_width(style.spaghetti_w),
            )))?;
        }

        // mean
        chart.draw_series(std::iter::once(PathElement::new(
            mean.iter()
                .enumerate()
                .map(|(t, &y)| (t, y))
                .collect::<Vec<_>>(),
            style.mean_col.stroke_width(style.mean_w),
        )))?;

        Ok(())
    }

    /// Write BOTH: a summary grid PNG and one PNG per cluster.
    ///
    /// `prefix` is a file prefix (e.g. "/tmp/sim_an/run1").
    /// Output:
    ///   "{prefix}_summary.png"
    ///   "{prefix}_cluster_1.png" ... "{prefix}_cluster_k.png"
    pub fn plot(&self, prefix: &str) -> Result<(), Box<dyn std::error::Error>> {
        let style = PlotStyle::default();
        let ctx = PlotContext::new(&self, &style)?;

        let summary_name = format!("{}_summary.png", prefix);

        // summary grid
        {
            let width = style.panel_w * (ctx.ncols as u32);
            let height = style.panel_h * (ctx.nrows as u32);

            let root = BitMapBackend::new(&summary_name, (width, height)).into_drawing_area();
            root.fill(&WHITE)?;
            let areas = root.split_evenly((ctx.nrows, ctx.ncols));

            for cluster_id in 0..ctx.k {
                let rows = self.cluster_rows_data_vec(cluster_id);
                Self::draw_cluster_panel(
                    &areas[cluster_id],
                    &format!("C{}", cluster_id + 1),
                    &rows,
                    &ctx,
                    &style,
                    false,
                )?;
            }

            for area in areas.iter().skip(ctx.k) {
                area.fill(&WHITE)?;
            }

            root.present()?;
            println!("Saved summary grid: {}", summary_name);
        }

        // per-cluster images
        for cluster_id in 0..ctx.k {
            let rows = self.cluster_rows_data_vec(cluster_id);
            let filename = format!("{}_cluster_{}.png", prefix, cluster_id + 1);

            let root = BitMapBackend::new(&filename, (style.single_w, style.single_h)).into_drawing_area();
            Self::draw_cluster_panel(
                &root,
                &format!("Cluster {}", cluster_id + 1),
                &rows,
                &ctx,
                &style,
                true,
            )?;
            root.present()?;
            println!("Saved: {}", filename);
        }

        Ok(())
    }
}
