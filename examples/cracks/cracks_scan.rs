use mg_nn::{data::images::load_gray_resize, vision::scan};
use mg_viz::{ColorMap, plot_heatmap, plot_overlay};
use micrograd_rs::prelude::*;

fn main() {
    let start = std::time::Instant::now();
    let (width, height) = image::image_dimensions("data/cracks_better_res/rgb/001.jpg").unwrap();
    let width = (width as f32 * (32_f32 / 227_f32)) as u32;
    let height = (height as f32 * (32_f32 / 227_f32)) as u32;
    let test_images =
        load_gray_resize("data/cracks_better_res/rgb/001.jpg", width, height).unwrap();
    let model = Sequential::new(vec![
        Box::new(Conv2d::new(1, 8, 3)),
        Box::new(Relu),
        Box::new(MaxPool2d::new(2)),
        Box::new(Conv2d::new(8, 16, 3).stride(1)),
        Box::new(Relu),
        Box::new(MaxPool2d::new(2)),
        Box::new(Flatten),
        Box::new(Linear::new(16 * 6 * 6, 2)),
    ]);
    let height = height as usize;
    let width = width as usize;
    model.load("models/cracks.safetensors").unwrap();
    let image = Tensor::from_vec(test_images, [height, width]);
    let output = scan(
        &model,
        &image.clone().reshape([1, 1, height, width]),
        32,
        4,
        1,
    );
    let rows = output.shape()[0];
    let cols = output.shape()[1];
    plot_heatmap(
        &output.clone().reshape([1, rows, cols]),
        ColorMap::Diverging,
        "plot_results/heatmap_cracks.png",
    )
    .unwrap();
    plot_overlay(
        &image,
        &output,
        32,
        4,
        0.4,
        "plot_results/heatmap_cracks_overlay.png",
    )
    .unwrap();
    println!("{:?}", start.elapsed());
}
