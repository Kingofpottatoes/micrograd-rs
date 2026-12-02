use mg_viz::{ColorMap, plot_image_grid};
use micrograd_rs::data::mnist::{load_images, load_labels};

fn main() {
    let images = load_images("data/mnist/train-images-idx3-ubyte");
    let labels = load_labels("data/mnist/train-labels-idx1-ubyte");

    let indices: Vec<usize> = (0..16).collect();
    let first = images.select_rows(&indices);

    let first = first.reshape(vec![16, 28, 28]);

    std::fs::create_dir_all("plot_results").unwrap();
    plot_image_grid(&first, ColorMap::Gray, "plot_results/digits.png").unwrap();

    println!("labels: {:?}", &labels[0..16]);
}
