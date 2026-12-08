//! Plotting tools to visualize training and models (PNG output).
//!
//! This crate is useful to plot losses,decision boundary and all what you want to do cool graph
//!
//! # How to use it
//!
//! you need to add :
//! ```toml
//! micrograd-rs = { ..., features = ["viz"] }
//! ```
//! or depend directly on `mg-viz`.
//!
//! # Functions
//!
//! - [`plot_loss`]: draw loss over training step
//! - [`plot_decision_boundary`]: draw decision boundary
//! - [`plot_weights`]: draw the weight in red if weight is positive else blue
//! - [`make_grid`] : builds a 2D grid ...
//! - [`moving_average`]: computes the average of the x last losses
//! - [`plot_image_grid`]: takes a list of images under Tensor format (N, H, W]) and draw them.
//! - [`ColorMap`]: the different way to color an image
//!
//! The output path must end with `.png`. All functions return a `Result`.

use std::collections::HashSet;

use mg_autograd::Var;
use mg_nn::Module;
use mg_tensor::Tensor;
use plotters::prelude::*;

#[derive(Debug, Clone, Copy)]
pub enum ColorMap {
    Gray,
    Diverging,
}

pub fn plot_loss(losses: &[f32], path: &str) -> Result<(), Box<dyn std::error::Error>> {
    let root = BitMapBackend::new(path, (800, 600)).into_drawing_area();
    root.fill(&WHITE)?;

    let min = losses.iter().cloned().fold(f32::INFINITY, f32::min);
    let max = losses.iter().cloned().fold(f32::NEG_INFINITY, f32::max);

    let mut chart = ChartBuilder::on(&root)
        .caption("Training loss", ("sans-serif", 30))
        .margin(10)
        .x_label_area_size(40)
        .y_label_area_size(60)
        .build_cartesian_2d(0..losses.len(), (min..max).log_scale())?;

    chart
        .configure_mesh()
        .x_desc("step")
        .y_desc("loss")
        .draw()?;

    chart.draw_series(LineSeries::new(
        losses.iter().enumerate().map(|(i, &l)| (i, l)),
        &BLUE.mix(0.3),
    ))?;
    let means = moving_average(losses, 150);

    chart.draw_series(LineSeries::new(
        means.iter().enumerate().map(|(i, &l)| (i, l)),
        &RED,
    ))?;

    root.present()?;
    Ok(())
}

pub fn moving_average(values: &[f32], window: usize) -> Vec<f32> {
    assert!(window > 0, "Value error, window : 0 ");
    let mut means = Vec::new();
    for i in 0..values.len() {
        let start = i.saturating_sub(window - 1);
        let slice = &values[start..=i];
        let mean = slice.iter().sum::<f32>() / (slice.len() as f32);
        means.push(mean);
    }
    means
}

pub fn make_grid(x_min: f32, x_max: f32, y_min: f32, y_max: f32, res: usize) -> Tensor {
    let step_x = (x_max - x_min) / res as f32;
    let step_y = (y_max - y_min) / res as f32;
    let mut points = Vec::new();
    for i in 0..res {
        for j in 0..res {
            let x = x_min + (i as f32) * step_x;
            let y = y_min + (j as f32) * step_y;
            points.push(x);
            points.push(y);
        }
    }
    Tensor::from_vec(points, vec![res * res, 2])
}

pub fn plot_decision_boundary(
    model: &dyn Module,
    points: &Tensor,
    labels: &[usize],
    path: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    assert_eq!(points.cols(), 2);

    let root = BitMapBackend::new(path, (800, 600)).into_drawing_area();
    root.fill(&WHITE)?;

    let x_min = points
        .data()
        .iter()
        .step_by(2)
        .cloned()
        .fold(f32::INFINITY, f32::min)
        - 0.5;
    let x_max = points
        .data()
        .iter()
        .step_by(2)
        .cloned()
        .fold(f32::NEG_INFINITY, f32::max)
        + 0.5;

    let y_min = points
        .data()
        .iter()
        .skip(1)
        .step_by(2)
        .cloned()
        .fold(f32::INFINITY, f32::min)
        - 0.5;
    let y_max = points
        .data()
        .iter()
        .skip(1)
        .step_by(2)
        .cloned()
        .fold(f32::NEG_INFINITY, f32::max)
        + 0.5;

    let res = 200;

    let step_x = (x_max - x_min) / res as f32;
    let step_y = (y_max - y_min) / res as f32;

    let grid = make_grid(x_min, x_max, y_min, y_max, res);
    let output = model.forward(&Var::new(grid));
    let classes = output.data().argmax_rows();

    let mut chart = ChartBuilder::on(&root)
        .caption("Decision boundary", ("sans-serif", 30))
        .margin(10)
        .x_label_area_size(40)
        .y_label_area_size(60)
        .build_cartesian_2d(x_min..x_max, y_min..y_max)?;

    chart.configure_mesh().x_desc("x").y_desc("y").draw()?;

    chart.draw_series((0..res * res).map(|k| {
        let i = k / res;
        let j = k % res;
        let corner1 = (x_min + (i as f32) * step_x, y_min + (j as f32) * step_y);
        let corner2 = (
            x_min + ((i + 1) as f32) * step_x,
            y_min + ((j + 1) as f32) * step_y,
        );
        Rectangle::new(
            [corner1, corner2],
            Palette99::pick(classes[k]).mix(0.3).filled(),
        )
    }))?;

    chart.draw_series((0..points.rows()).map(|r| {
        Circle::new(
            (points.get(vec![r, 0]), points.get(vec![r, 1])),
            4,
            Palette99::pick(labels[r]).filled(),
        )
    }))?;

    root.present()?;

    Ok(())
}

pub fn plot_weights(
    w: &Tensor,
    image_shape: (usize, usize),
    path: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let (img_h, img_w) = image_shape;
    if w.ndim() != 2 {
        return Err("weights arent 2D".into());
    }
    if w.rows() != img_h * img_w {
        return Err(format!(
            "there is not exactly one weight for one pixel : width:{:?},height:{:?}",
            img_w, img_h
        )
        .into());
    }
    let images = w.transpose().reshape(vec![w.cols(), img_h, img_w]);
    plot_image_grid(&images, ColorMap::Diverging, path)
}

pub fn plot_image_grid(
    images: &Tensor,
    colormap: ColorMap,
    path: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let shape = images.shape();
    let [n, h, w] = shape[..] else {
        return Err(format!("expected [N, H, W], got {:?}", shape).into());
    };
    if n == 0 {
        return Err("expected N!=0 , got N==0 no images to plot".into());
    }
    let mut image_vec = Vec::with_capacity(n * h * w);
    for img in images.data().chunks(h * w) {
        let max = img.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let min = img.iter().cloned().fold(f32::INFINITY, f32::min);
        let max_abs = img.iter().map(|v| v.abs()).fold(0.0, f32::max);
        for &v in img {
            image_vec.push(match colormap {
                ColorMap::Diverging => {
                    if max_abs == 0.0 {
                        0.0
                    } else {
                        v / max_abs
                    }
                }
                ColorMap::Gray => {
                    if max - min == 0.0 {
                        0.0
                    } else {
                        (v - min) / (max - min)
                    }
                }
            });
        }
    }
    let images_tensor = Tensor::from_vec(image_vec, images.shape());
    plot_heatmap(&images_tensor, colormap, path)
}

pub fn plot_heatmap(
    images: &Tensor,
    colormap: ColorMap,
    path: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    draw_grid(images, path, |v| match colormap {
        ColorMap::Diverging => {
            if v >= 0.0 {
                let x = (255.0 * (1.0 - v)) as u8;
                RGBColor(255, x, x)
            } else {
                let x = (255.0 * (1.0 + v)) as u8;
                RGBColor(x, x, 255)
            }
        }
        ColorMap::Gray => {
            let g = (255.0 * v) as u8;
            RGBColor(g, g, g)
        }
    })
}
fn draw_grid(
    images: &Tensor,
    path: &str,
    color_f: impl Fn(f32) -> RGBColor,
) -> Result<(), Box<dyn std::error::Error>> {
    let gap = 4;
    let shape = images.shape();
    let [n, h, w] = shape[..] else {
        return Err(format!("expected [N, H, W], got {:?}", shape).into());
    };
    let scale = (384 / h.max(w)).max(4);
    if n == 0 {
        return Err("expected N!=0 , got N==0 no images to plot".into());
    }
    let cols = (n as f32).sqrt().ceil() as usize;
    let rows = n.div_ceil(cols);

    let cell_w = w * scale + gap;
    let cell_h = h * scale + gap;

    let canvas_size = (cols * cell_w, rows * cell_h);

    let root =
        BitMapBackend::new(path, (canvas_size.0 as u32, canvas_size.1 as u32)).into_drawing_area();
    root.fill(&WHITE)?;

    for (k, img) in images.data().chunks(h * w).enumerate() {
        let x0 = (k % cols) * cell_w;
        let y0 = (k / cols) * cell_h;
        for r in 0..h {
            for c in 0..w {
                let v = img[r * w + c];
                let color = color_f(v);
                let corner1 = ((x0 + c * scale) as i32, (y0 + r * scale) as i32);
                let corner2 = ((x0 + (c + 1) * scale) as i32, (y0 + (r + 1) * scale) as i32);
                root.draw(&Rectangle::new([corner1, corner2], color.filled()))?;
            }
        }
    }

    root.present()?;
    Ok(())
}

pub fn plot_overlay(
    image: &Tensor,
    heatmap: &Tensor,
    size: usize,
    stride: usize,
    alpha: f64,
    path: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    if image.ndim() != 2 || heatmap.ndim() != 2 {
        return Err("plot_overlay: can only plot 2D".into());
    }
    let rows = heatmap.rows();
    let cols = heatmap.cols();
    let h = image.rows();
    let w = image.cols();
    if h < size {
        return Err(format!("plot_overlay: h:{h} should be >=  size {size}").into());
    }
    if w < size {
        return Err(format!("plot_overlay: w:{w} should be >=  size {size}").into());
    }
    if stride == 0 {
        return Err("plot_overlay:stride should be n".into());
    }
    if rows != (h - size) / stride + 1 {
        return Err(format!(
            "plot_overlay: wrong row size between heatmap and image {h},{size},{stride}"
        )
        .into());
    }
    if cols != (w - size) / stride + 1 {
        return Err(format!(
            "plot_overlay: wrong cols size between heatmap and image {w},{size},{stride}"
        )
        .into());
    }

    let root = BitMapBackend::new(path, (w as u32, h as u32)).into_drawing_area();
    root.fill(&WHITE)?;
    for r in 0..h {
        for c in 0..w {
            let v = image.data()[r * w + c];
            let g = (255.0 * v) as u8;
            let color = RGBColor(g, g, g);
            root.draw_pixel((c as i32, r as i32), &color)?;
        }
    }
    let offset = (size - stride) / 2;
    for i in 0..rows {
        for j in 0..cols {
            let p = heatmap.data()[i * cols + j] as f64;
            let x = (j * stride + offset) as i32;
            let y = (i * stride + offset) as i32;
            let corner1 = (x, y);
            let corner2 = (x + stride as i32, y + stride as i32);
            let color = RED.mix(alpha * p);
            root.draw(&Rectangle::new([corner1, corner2], color.filled()))?;
        }
    }
    root.present()?;
    Ok(())
}

pub fn to_dot(output: &Var) -> String {
    let mut visited = HashSet::new();
    let mut stack = Vec::new();
    let mut graph = "digraph {\nrankdir=LR\n".to_string();
    stack.push(output.clone());
    while let Some(var) = stack.pop() {
        if !visited.insert(var.id()) {
            continue;
        }
        let id = var.id();
        let name = var.op().map(|op| op.name()).unwrap_or("leaf");
        graph.push_str(&format!(
            "n{id} [label=\"{name}\n{:?}\"];",
            var.data().shape()
        ));
        for child in var.children().iter() {
            graph.push_str(&format!("n{} -> n{};\n", child.id(), id));
            stack.push(child.clone());
        }
    }
    graph.push_str("}\n");
    graph
}
