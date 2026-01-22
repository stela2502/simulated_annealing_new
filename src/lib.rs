use std::fs::File;
use std::io::{self, BufRead};
use std::path::Path;
use rand::Rng;
use std::fmt;
use std::error::Error;
use std::io::Write;
use rand_distr::{Normal, Distribution};
use plotters::prelude::*;

pub struct SimulatedAnnealing {
    /// the normalized expression data
    pub data: Vec<Vec<f32>>,
    /// the names for each row
    rownames: Vec<String>,
    /// the cluster ids for each row of data
    clusters: Vec<usize>,
    /// expected clusters k
    k: usize,
    /// the actual temerature
    temp:f32,
    /// the temp storage for the distances
    store: Vec<Vec<f32>>,

}

impl fmt::Display for SimulatedAnnealing {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut sum = 0.0_f32;
        for i in 0..self.k {
            sum += self.calc_ek( i );
        }
        sum /= self.k as f32;
        write!(f, "SimulatedAnnealing (temperature: {:.2} and total energy {:.2} for {} clusters):\n", self.temp, sum , self.k )
  }
}

impl SimulatedAnnealing {
    pub fn new( file_path:&str, k:usize, temp:f32, split:char ) -> Self{

        let (rownames, data) = Self::read_table_with_names( file_path, split ).unwrap();

        let clusters: Vec<usize> = rownames.iter().map(|_| rand::rng().random_range(0..k)).collect();

        let store = vec![vec![0.0; data.len()];data.len()];

        Self{
            data,
            rownames,
            clusters,
            k,
            temp,
            store,
        }
    }

    fn read_table_with_names(file_path: &str, split: char ) -> Result<( Vec<String>, Vec<Vec<f32>>), String> {
        let path = Path::new(file_path);
        let file = File::open(path).map_err(|e| format!("Failed to open file: {}", e))?;
        let reader = io::BufReader::new(file);

        let mut data = Vec::new();
        let mut rownames= Vec::new();

        for (line_num, line) in reader.lines().enumerate() {
            let line = line.map_err(|e| format!("Error reading line {}: {}", line_num + 1, e))?;
            let mut parts = line.split( split );

            let row_name = parts.next().ok_or_else(|| format!("Missing row name at line {}", line_num + 1))?;
            if row_name == "" {
                // ignore column names
                continue;
            }
            rownames.push( row_name.to_string() );

            let values: Result<Vec<f32>, String> = parts
                .map(|num| num.parse::<f32>().map_err(|_| format!("Invalid number '{}' at line {}", num, line_num + 1)))
                .collect();

            let values = values.unwrap(); // will die on error
            data.push( values );
        }

        Ok((rownames,data))
    }


    pub fn scale_01( &mut self){
        for row in &mut self.data {
            let (min, max) = row.into_iter().fold(
                (f32::INFINITY, f32::NEG_INFINITY),
                |(min, max), x| (min.min(*x), max.max(*x)),
            );
            // Now apply the scaling using the min/max in place
            for entry in row {
                *entry = (*entry - min) / (max - min);  // In-place scaling
            }
        }
        for i in 0..self.data.len() {
            for j in i + 1..self.data.len() {
                let dist = self.euclidean_distance( i, j );
                self.store[i][j] = dist;
                self.store[j][i] = dist; // Since the matrix is symmetric
            }
        }
    }

    // Function to compute the Euclidean distance between two vectors
    fn euclidean_distance(&self, i: usize, j: usize ) -> f32 {
        let v1 = &self.data[i];
        let v2 = &self.data[j];
        let mut sum:f32 = 0.0;
        for i in 0..v1.len(){
            sum += (v1[i] - v2[i]).powi(2);
        }
        sum.sqrt()
    }

    fn cluster_rows( &self, cluster:usize) -> Vec<usize> {
        let mut ret = Vec::<usize>::with_capacity( self.rownames.len() );
        for i in 0..self.data.len(){
            if self.clusters[i] == cluster {
                ret.push(i);
            }
        }
        ret
    }

    fn calc_ek(&self, clus: usize) -> f32 {
        let ids = self.cluster_rows( clus );
        //println!("I found these cluster gene ids: {:?}",ids);
        let n = ids.len();
        if n < 2 {
            return 0.0;
        }
        let mut sum = 0.0;
        for i in 0..ids.len() {
            for j in i+1..ids.len() {
                //println!("adding {} ([{}][{}]) to the sum",self.store[ ids[i] ][ ids[j] ], ids[i], ids[j] );
                sum += self.store[ ids[i] ][ ids[j] ];
            }
        }
        //println!("I found ek {sum}");
        // mean over unordered pairs: C(n,2) = n*(n-1)/2
        let denom = (n as f32) * ((n - 1) as f32) * 0.5;
        sum /denom
    }


    pub fn sa_ok(&mut self, iter: usize, cool: f32) {
        if self.k < 2 { return; }

        // energies per cluster
        let mut e_new = vec![0.0_f32; self.k];
        let mut e_old = vec![0.0_f32; self.k];

        for k in 0..self.k {
            let ek = self.calc_ek(k);   // ideally normalized mean-pairwise
            e_new[k] = ek;
            e_old[k] = ek;
        }

        // total (or average) energy - choose one and be consistent
        let mut es_old = e_old.iter().sum::<f32>() / (self.k as f32);

        let mut rng = rand::rng();

        for _ in 0..iter {
            // Optional but recommended: prevent empty clusters
            // You need a cluster size array for this; shown conceptually:
            // let sizes = self.cluster_sizes();
            // pick row_id such that sizes[from_c] > 1

            let row_id = rng.random_range(0..self.data.len());
            let from_c = self.clusters[row_id];

            let mut to_c = rng.random_range(0..self.k);
            while to_c == from_c {
                to_c = rng.random_range(0..self.k);
            }

            // propose
            self.clusters[row_id] = to_c;

            // only recompute affected clusters
            e_new[from_c] = self.calc_ek(from_c);
            e_new[to_c]   = self.calc_ek(to_c);

            let es_new = e_new.iter().sum::<f32>() / (self.k as f32);

            let de = es_new - es_old;
            let accept = de <= 0.0
                || (-(de / self.temp)).exp() > rng.random_range(0.0..1.0);

            if accept {
                e_old[from_c] = e_new[from_c];
                e_old[to_c]   = e_new[to_c];
                es_old = es_new;
            } else {
                // revert
                e_new[from_c] = e_old[from_c];
                e_new[to_c]   = e_old[to_c];
                self.clusters[row_id] = from_c;
            }

            self.temp *= cool;
            if self.temp <= 1e-12 { break; }
        }
    }

    pub fn write_clusters(&self, ofile: &str, sep: char) -> Result<(), Box<dyn Error>> {
        // Open the file in write mode
        let mut file = File::create(ofile)?;

        // Write the header (optional)
        writeln!(file, "Rowname{}Cluster", sep)?;

        // Iterate over the rownames and clusters, writing them to the file
        for (rowname, cluster) in self.rownames.iter().zip(self.clusters.iter()) {
            writeln!(file, "{}{}{}", rowname, sep, cluster+1)?;
        }

        Ok(())
    }

    pub fn len(&self) -> usize {
        self.rownames.len()
    }

    pub fn plot(&self, prefix:&str )-> Result<(), Box<dyn std::error::Error>> {
        let output_dir = Path::new(prefix).parent().unwrap_or_else(|| Path::new("."));
        std::fs::create_dir_all(output_dir)?;

        for cluster_id in 0..self.k {
            let filename = format!("{}_cluster_{}.png", prefix, cluster_id +1 );
            let root = BitMapBackend::new(&filename, (800, 600)).into_drawing_area();
            root.fill(&WHITE)?;

            let mut chart = ChartBuilder::on(&root)
                .caption(format!("Cluster {}", cluster_id), ("sans-serif", 20))
                .margin(20)
                .x_label_area_size(40)
                .y_label_area_size(40)
                .build_cartesian_2d(0..self.data[0].len(), -1.0f32..1.0)?; // Adjust Y range if needed

            chart.configure_mesh().draw()?;

            // Collect all rows belonging to this cluster
            let cluster_data: Vec<&Vec<f32>> = self.data.iter()
                .zip(&self.clusters)
                .filter(|&(_, &c)| c == cluster_id)
                .map(|(row, _)| row)
                .collect();

            // Draw each row as a line plot
            for row in cluster_data {
                chart.draw_series(LineSeries::new(
                    row.iter().enumerate().map(|(x, &y)| (x, y)),
                    &BLUE,
                ))?;
            }

            root.present()?;
            println!("Saved: {}", filename);
        }

        Ok(())
    }
}


#[cfg(test)]
mod tests {
    use super::*; // Import everything from the parent module

    #[test]
    fn test_read_data() {
        match SimulatedAnnealing::read_table_with_names( "tests/data/Spellman_Yeast_Cell_Cycle.tsv", '\t' ){
            Ok((rownames, data)) => {
                assert_eq!(data.len(), 256, "we have 256 rows");
                assert_eq!(data[0].len(), 16, "we have 16 cols");
                assert_eq!(rownames.len(), data.len(), "rownames and data have the same dimension (isch)")
            }Err(e) =>{
                panic!("Could not read the tsv file! : {e}");
            }
        }
    }

    #[test]
    fn test_euclidean_distance(){
        let mut obj = SimulatedAnnealing::new( "tests/data/Spellman_Yeast_Cell_Cycle.tsv", 8, 1000.0, '\t' );
        obj.scale_01();

        let (min, max) = &obj.data[0].clone().into_iter().fold(
                (f32::INFINITY, f32::NEG_INFINITY),
                |(min, max), x| (min.min(x), max.max(x)),
            );
        assert_eq!( *min, 0.0, "min value");
        assert_eq!( *max, 1.0, "min value");

        assert_eq!( obj.store[0][1], 2.0071256, "distance between {} and {}", obj.rownames[0], obj.rownames[1]);

        obj.clusters = (0..8).cycle().take(obj.len()).collect();

        assert_eq!( obj.calc_ek(0), 1.524806, "the distance in cluster 0" );

    }

    #[test]
    fn tes_scale01(){
        let mut obj = SimulatedAnnealing::new( "tests/data/Spellman_Yeast_Cell_Cycle.tsv", 8, 1000.0, '\t' );
        obj.scale_01();
        let exp5:Vec<f32> = vec![0.6989,0.0000,0.0968,0.3333,0.4301,1.0000,0.7419,0.7419,0.6022,0.7634,0.1720,0.4301,0.5161,0.7634,0.6989,0.6559];
        let exp7:Vec<f32> = vec![0.0803,0.0000,0.2867,0.5849,0.9679,1.0000,0.7775,0.7156,0.5505,0.5459,0.4518,0.6193,0.8440,0.8532,0.9335,0.7752];
        let mut dist: f32 = 0.0;
        for i in 0..exp5.len() {
            assert!(
                (obj.data[5][i] - exp5[i]).abs() < 1e-4,
                "Mismatch in gene 5 at index {}: got {}, expected {}",
                i, obj.data[5][i], exp5[i]
            );
            assert!(
                (obj.data[7][i] - exp7[i]).abs() < 1e-4,
                "Mismatch in gene 7 at index {}: got {}, expected {}",
                i, obj.data[7][i], exp7[i]
            );
            dist += (obj.data[7][i]-obj.data[5][i]).powi(2);
        }
        dist = dist.sqrt();
        assert_eq!( obj.store[5][7], dist, "the distance between gene 5 and 7" );
        obj.clusters[5] = 8;
        obj.clusters[7] = 8;
        obj.k =9;
        assert_eq!( obj.calc_ek(8), dist, "the distance in cluster 8 (genes 5 and 7)" );
    }

}