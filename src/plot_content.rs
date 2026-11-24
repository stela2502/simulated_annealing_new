//plot_content.rs
use plotters::prelude::*;
use std::path::Path;
use crate::SimulatedAnnealing;
use array2d::Array2D;

#[derive(Clone, Debug)]
pub struct PlotStyle {
    pub panel_w: u32,
    pub panel_h: u32,
    pub single_w: u32,
    pub single_h: u32,

    pub pad_frac: f32,

    pub spaghetti: RGBAColor,
    pub mean_col: RGBAColor,
    pub grid_col: RGBAColor,

    pub spaghetti_w: u32,
    pub mean_w: u32,
    pub grid_w: u32,

    pub title_font: (&'static str, i32),
    pub label_font: (&'static str, i32),
    pub caption_font: (&'static str, i32),
}

impl Default for PlotStyle {
    fn default() -> Self {
        Self {
            panel_w: 280,
            panel_h: 220,
            single_w: 900,
            single_h: 650,

            pad_frac: 0.05,

            // alpha is 0.0..1.0
            spaghetti: RGBAColor(0, 0, 0, 0.15),
            mean_col: RGBAColor(220, 20, 60, 0.95),
            grid_col: RGBAColor(220, 220, 220, 0.60),

            spaghetti_w: 1,
            mean_w: 1,
            grid_w: 1,

            title_font: ("sans-serif", 16),
            label_font: ("sans-serif", 10),
            caption_font: ("sans-serif", 24),
        }
    }
}

#[derive(Clone, Debug)]
pub struct PlotContext {
    pub k: usize,
    pub n_time: usize,
    pub y_min: f32,
    pub y_max: f32,
    pub nrows: usize,
    pub ncols: usize,
}

impl PlotContext {
    /// Create plot context from the model (global y-range, grid layout, etc.)
    pub fn new(sa: &SimulatedAnnealing, style: &PlotStyle) -> Result<Self, Box<dyn std::error::Error>> {
        let k = (sa.k as usize).max(1);
        let n_time = sa.data.num_columns();
        if n_time == 0 {
            return Err("plot(): self.data has 0 columns".into());
        }

        let (y_min, y_max) = Self::global_yrange(&sa.data, style.pad_frac);
        let (nrows, ncols) = Self::grid_layout(k);

        Ok(Self { k, n_time, y_min, y_max, nrows, ncols })
    }

    /// Near-square grid layout for k panels
    pub fn grid_layout(k: usize) -> (usize, usize) {
        let ncols = (k as f64).sqrt().ceil() as usize;
        let nrows = (k + ncols - 1) / ncols;
        (nrows.max(1), ncols.max(1))
    }

    /// Global y-range (shared across all panels), with padding
    pub fn global_yrange(data: &Array2D<f32>, pad_frac: f32) -> (f32, f32) {
        let mut y_min = f32::INFINITY;
        let mut y_max = f32::NEG_INFINITY;

        for r in 0..data.num_rows() {
            for c in 0..data.num_columns() {
                let y = data[(r, c)];
                y_min = y_min.min(y);
                y_max = y_max.max(y);
            }
        }

        if !y_min.is_finite() || !y_max.is_finite() || (y_max - y_min).abs() < 1e-12 {
            return (-1.0, 1.0);
        }

        let pad = pad_frac * (y_max - y_min);
        (y_min - pad, y_max + pad)
    }


}
