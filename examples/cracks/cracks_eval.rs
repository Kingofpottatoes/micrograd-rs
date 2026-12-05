use mg_tensor::{manual_seed, with_rng};
use micrograd_rs::data::images::load_folder;
use micrograd_rs::nn::metrics::predict_with_threshold;
use micrograd_rs::prelude::*;
use micrograd_rs::visualizer::plot_weights;
use rand::seq::SliceRandom;

fn main() {
    manual_seed(0);
    std::fs::create_dir_all("plot_results").unwrap();
    std::fs::create_dir_all("models").unwrap();
    let start = std::time::Instant::now();
    let (images, labels, class_names) = load_folder("data/cracks", 32).unwrap();
    let n = labels.len();
    let mut indices: Vec<usize> = (0..n).collect();
    with_rng(|rng| indices.shuffle(rng));
    let (_, test_idx) = indices.split_at(n * 8 / 10);
    let test_images = images.select_rows(test_idx);
    let test_labels = test_idx.iter().map(|&i| labels[i]).collect::<Vec<usize>>();
    println!("classes: {:?}", class_names);
    println!("test: {:?}", test_images.shape());
    let thresholds = vec![0.5, 0.4, 0.3, 0.2, 0.1];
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
    model.load("models/cracks.safetensors").unwrap();
    for threshold in thresholds {
        let n_test = test_images.shape()[0];
        let mut pred = Vec::new();
        for start in (0..n_test).step_by(1000) {
            let end = (start + 1000).min(n_test);
            let batch_idx: Vec<usize> = (start..end).collect();
            let batch = test_images
                .select_rows(&batch_idx)
                .reshape([end - start, 1, 32, 32]);
            let output = no_grad(|| model.forward(&Var::new(batch)));
            pred.extend(predict_with_threshold(
                &output.data().softmax_rows(),
                1,
                threshold,
            ));
        }
        let truth = test_labels.clone();
        let corrects = pred
            .iter()
            .zip(truth.iter())
            .filter(|(a, b)| a == b)
            .count();
        let accuracy = corrects as f32 / (truth.len()) as f32;
        println!("global acuracy : {accuracy}");
        let mut matrix = [[0, 0], [0, 0]];
        for (&p, &t) in pred.iter().zip(truth.iter()) {
            matrix[t][p] += 1;
        }
        let rappel = matrix[1][1] as f32 / (matrix[1][1] + matrix[1][0]) as f32;
        let precision = matrix[1][1] as f32 / (matrix[1][1] + matrix[0][1]) as f32;
        println!("rappel: {rappel} precision: {precision}");
    }
    println!("{:?}", start.elapsed());

    plot_weights(
        &model.parameters()[0].data(),
        (3, 3),
        "plot_results/conv_filters.png",
    )
    .unwrap();
}
