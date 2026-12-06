use micrograd_rs::data::{
    DataLoader,
    mnist::{load_images, load_labels},
};
use micrograd_rs::prelude::*;
use micrograd_rs::visualizer::{plot_loss, plot_weights};

fn main() {
    std::fs::create_dir_all("plot_results").unwrap();
    std::fs::create_dir_all("models").unwrap();
    let start = std::time::Instant::now();
    let train_images = load_images("data/mnist/train-images-idx3-ubyte");
    let train_labels = load_labels("data/mnist/train-labels-idx1-ubyte");
    let test_images = load_images("data/mnist/t10k-images-idx3-ubyte");
    let test_labels = load_labels("data/mnist/t10k-labels-idx1-ubyte");
    let dataloader = DataLoader::new(train_images, train_labels, 10, 64);
    let n_epochs: i32 = 3; //how many time model see all the data
    let mut losses = Vec::new();
    let model = Sequential::new(vec![
        Box::new(Conv2d::new(1, 8, 3).stride(1)),
        Box::new(LeakyRelu::new(1e-2)),
        Box::new(AvgPool2d::new(2)),
        Box::new(Flatten),
        Box::new(Linear::new(8 * 13 * 13, 10)),
    ]);
    let lr = 0.001;
    let mut adam = Adam::new(model.parameters(), lr);
    for epoch in 0..n_epochs {
        let indices = dataloader.shuffled_indices();
        for (i, chunk) in indices.chunks(dataloader.batch_size()).enumerate() {
            let (x, y) = dataloader.batch(chunk);
            let n = x.shape()[0];
            let x = x.reshape([n, 1, 28, 28]);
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
    model.save("models/mnist.safetensors").unwrap();
    println!("{:?}", start.elapsed());
    let mut pred = Vec::new();
    for start in (0..10000).step_by(1000) {
        let end = (start + 1000).min(10000);
        let indices: Vec<usize> = (start..end).collect();
        let batch = test_images
            .select_rows(&indices)
            .reshape([end - start, 1, 28, 28]);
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
    println!("accuracy: {accuracy}");
    plot_loss(&losses, "plot_results/losses_mnst.png").unwrap();
    plot_weights(
        &model.parameters()[0].data(),
        (3, 3),
        "plot_results/conv_filters.png",
    )
    .unwrap();
}
