use mg_nn::data::augment::{brightness, flip_horizontal, flip_vertical, noise};
use mg_nn::metrics::{confusion_matrix, recall};
use mg_tensor::{manual_seed, with_rng};
use micrograd_rs::data::DataLoader;
use micrograd_rs::data::images::load_folder;
use micrograd_rs::nn::metrics::precision;
use micrograd_rs::prelude::*;
use micrograd_rs::visualizer::{plot_loss, plot_weights};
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
    let (train_idx, test_idx) = indices.split_at(n * 8 / 10);
    let train_images = images.select_rows(train_idx);
    let train_labels = train_idx.iter().map(|&i| labels[i]).collect::<Vec<usize>>();
    let test_images = images.select_rows(test_idx);
    let test_labels = test_idx.iter().map(|&i| labels[i]).collect::<Vec<usize>>();
    println!("classes: {:?}", class_names);
    println!(
        "train: {:?}, test: {:?}",
        train_images.shape(),
        test_images.shape()
    );
    let dataloader = DataLoader::new(train_images, train_labels, 2, 64);
    let n_epochs: i32 = 1; //how many time model see all the data
    let mut losses = Vec::new();
    let model = Sequential::new(vec![
        Box::new(Conv2d::new(1, 8, 3)),
        Box::new(BatchNorm2d::new(8)),
        Box::new(LeakyRelu::new(0.01)),
        Box::new(MaxPool2d::new(2)),
        Box::new(Conv2d::new(8, 16, 3).stride(1)),
        Box::new(BatchNorm2d::new(16)),
        Box::new(LeakyRelu::new(0.01)),
        Box::new(MaxPool2d::new(2)),
        Box::new(Flatten),
        Box::new(Dropout::new(0.3)),
        Box::new(Linear::new(16 * 6 * 6, 2)),
    ]);
    let lr = 0.001;
    let mut adam = Adam::new(model.parameters(), lr);
    for epoch in 0..n_epochs {
        let indices = dataloader.shuffled_indices();
        for (i, chunk) in indices.chunks(dataloader.batch_size()).enumerate() {
            let (x, y) = dataloader.batch(chunk);
            let n_batch = x.shape()[0];
            let x = x.reshape([n_batch, 1, 32, 32]);
            let x = flip_horizontal(&x, 0.5);
            let x = flip_vertical(&x, 0.5);
            let x = brightness(&x, 0.3);
            let x = noise(&x, 0.03);
            let output = model.forward(&Var::new(x));
            let loss = cross_entropy_loss(&output, &Var::new(y));
            losses.push(loss.data().get(vec![0, 0]));
            adam.zero_grad();
            loss.backward();
            adam.step();
            if i % 100 == 0 {
                println!(
                    "epoch {epoch}, batch {i}: loss {}",
                    loss.data().get(vec![0, 0])
                );
            }
        }
    }
    model.save("models/cracks.safetensors").unwrap();
    println!("{:?}", start.elapsed());
    model.eval();
    let n_test = test_images.shape()[0];
    let mut pred = Vec::new();
    for start in (0..n_test).step_by(1000) {
        let end = (start + 1000).min(n_test);
        let batch_idx: Vec<usize> = (start..end).collect();
        let batch = test_images
            .select_rows(&batch_idx)
            .reshape([end - start, 1, 32, 32]);
        let output = no_grad(|| model.forward(&Var::new(batch)));
        pred.extend(output.data().argmax_rows());
    }
    let truth = test_labels;
    let corrects = pred
        .iter()
        .zip(truth.iter())
        .filter(|(a, b)| a == b)
        .count();
    let accuracy = corrects as f32 / (truth.len()) as f32;
    println!("global acuracy : {accuracy}");
    let matrix = confusion_matrix(&pred, &truth, 2);
    let recall = recall(&matrix, 1);
    let precision = precision(&matrix, 1);
    println!("recall: {recall} precision: {precision}");
    plot_loss(&losses, "plot_results/losses_cracks.png").unwrap();
    plot_weights(
        &model.parameters()[0].data(),
        (3, 3),
        "plot_results/conv_filters.png",
    )
    .unwrap();
}
