[![Rust](https://github.com/stela2502/simulated_annealing_new/actions/workflows/rust.yml/badge.svg)](https://github.com/stela2502/simulated_annealing_new/actions/workflows/rust.yml)


# simulated_annealing_new

Simulated annealing (Metropolis–Hastings) clustering for gene expression time-series data in Rust.

This tool clusters rows (genes) of a numeric matrix by **minimizing within-cluster Euclidean distances** using a simulated annealing heuristic. It is an alternative to K-means that can escape local minima by occasionally accepting worse moves early on.

---

## Quick start

### Install (from GitHub)

If you have Rust installed (via `rustup`), you can install directly from this repository:

```bash
cargo install --git https://github.com/stela2502/simulated_annealing_new
```

This will place the binary in your Cargo bin directory (usually `~/.cargo/bin`).

### Or: build locally

```bash
git clone https://github.com/stela2502/simulated_annealing_new.git
cd simulated_annealing_new
cargo build --release
```

Run the binary from the repo:

```bash
./target/release/simulated_annealing_new --help
```

---

## Usage (with included test data)

The repository contains the Spellman yeast cell-cycle dataset:

```
tests/data/Spellman_Yeast_Cell_Cycle.tsv
```

Run an example clustering:

```bash
./target/release/simulated_annealing_new   --file tests/data/Spellman_Yeast_Cell_Cycle.tsv   --clusters 8   --temp 1000   --cool 0.001   --max-it 1000000   --outfile yeast
```

This produces:

- `yeast` (TSV with row → cluster assignment)
- `yeast_cluster_1.png`, `yeast_cluster_2.png`, … (one plot per cluster)

> Note: `--outfile` is used both as the assignment output file and as the prefix for plot filenames.

---

## CLI options

```text
-f, --file <FILE>          Input table (first column = row name, remaining columns = numeric values)
    --sep <SEP>            Column separator (default: \t)
-c, --clusters <CLUSTERS>  Number of clusters K
-t, --temp <TEMP>          Initial temperature (default: 1000)
    --cool <COOL>          Cooling factor (default: 0.001)
-m, --max-it <MAX_IT>      Max iterations (default: 1000000)
-o, --outfile <OUTFILE>    Output file / prefix
```

---

## Input format

A plain text table where:

- Column 1: row name (e.g., gene id)
- Columns 2..: numeric values (e.g., expression over time)

Example:

```text
Gene\tT1\tT2\tT3
YAL001C\t0.12\t0.15\t0.20
YAL002W\t0.05\t0.07\t0.06
```

---

## Output

### Cluster assignments

A TSV-like output file:

```text
Rowname\tCluster
YAL001C\t3
YAL002W\t1
...
```

Clusters are written as **1..K** (human-friendly).

### Cluster plots

PNG files:

```text
<outfile>_cluster_1.png
<outfile>_cluster_2.png
...
```

Each plot shows all time-series curves assigned to that cluster.

---

## What the algorithm optimizes

### Normalization

Before distances are computed, each row is rescaled to \([0,1]\):

\[
g'^i_t = \frac{g^i_t - \min_t(g^i_t)}{\max_t(g^i_t) - \min_t(g^i_t)}
\]

### Distance

Euclidean distance between two rows \(i\) and \(j\):

\[
d_{ij} = \sqrt{\sum_{t=1}^{T} (g'^i_t - g'^j_t)^2}
\]

### Cluster energy

Mean pairwise distance inside cluster \(C_k\) of size \(n\):

\[
E_k = \frac{1}{\binom{n}{2}} \sum_{i<j,\; i,j\in C_k} d_{ij}
\]

### Total energy

\[
E = \frac{1}{K} \sum_{k=1}^{K} E_k
\]

Simulated annealing searches for assignments with low \(E\).

---

## Development

### Run tests

```bash
cargo test
```

The test suite validates:

- parsing of `tests/data/Spellman_Yeast_Cell_Cycle.tsv`
- row-wise scaling to \([0,1]\)
- distance matrix correctness
- cluster energy calculation

---

## Notes / known limitations

- Current move proposal can produce empty clusters unless prevented (depends on initialization and move policy).
- Plot Y-range is currently hard-coded to `-1..1` (fine after scaling to \([0,1]\), but you may want to adjust).

---

## License

Add a license file (e.g., MIT) if you intend others to reuse the code.

---

## Contact

Stefan Lang (Lund University)  
stefan.lang@med.lu.se
