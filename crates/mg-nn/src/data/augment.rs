use mg_tensor::{Tensor, with_rng};
use rand::RngExt;
pub fn flip_horizontal(batch: &Tensor, p: f32) -> Tensor {
    let [n, c, h, w] = batch.shape()[..] else {
        panic!(
            "flip horizontal: expected [N, C, H, W], got {:?}",
            batch.shape()
        );
    };
    let mut flipped_images = Vec::with_capacity(n * c * h * w);
    for img in 0..n {
        let flip = with_rng(|rng| rng.random_bool(p as f64));
        for channel in 0..c {
            for row in 0..h {
                for col in 0..w {
                    flipped_images.push(if flip {
                        batch.data()[((img * c + channel) * h + row) * w + (w - 1 - col)]
                    } else {
                        batch.data()[((img * c + channel) * h + row) * w + col]
                    });
                }
            }
        }
    }
    Tensor::from_vec(flipped_images, [n, c, h, w])
}

pub fn flip_vertical(batch: &Tensor, p: f32) -> Tensor {
    let [n, c, h, w] = batch.shape()[..] else {
        panic!(
            "flip vertical: expected [N, C, H, W], got {:?}",
            batch.shape()
        );
    };
    let mut flipped_images = Vec::with_capacity(n * c * h * w);
    for img in 0..n {
        let flip = with_rng(|rng| rng.random_bool(p as f64));
        for channel in 0..c {
            for row in 0..h {
                for col in 0..w {
                    flipped_images.push(if flip {
                        batch.data()[((img * c + channel) * h + (h - 1 - row)) * w + col]
                    } else {
                        batch.data()[((img * c + channel) * h + row) * w + col]
                    });
                }
            }
        }
    }
    Tensor::from_vec(flipped_images, [n, c, h, w])
}

pub fn brightness(batch: &Tensor, max_delta: f32) -> Tensor {
    let [n, c, h, w] = batch.shape()[..] else {
        panic!("brightness: expected [N, C, H, W], got {:?}", batch.shape());
    };
    if max_delta <= 0.0 {
        return batch.clone();
    }
    let mut news_images = Vec::with_capacity(n * c * h * w);
    for img in batch.data().chunks(c * h * w) {
        let delta = with_rng(|rng| rng.random_range(-max_delta..max_delta));
        for &pixel in img {
            news_images.push((pixel + delta).clamp(0.0, 1.0));
        }
    }
    Tensor::from_vec(news_images, [n, c, h, w])
}
pub fn noise(batch: &Tensor, max_delta: f32) -> Tensor {
    let [n, c, h, w] = batch.shape()[..] else {
        panic!("noise: expected [N, C, H, W], got {:?}", batch.shape());
    };
    if max_delta <= 0.0 {
        return batch.clone();
    }
    let mut news_images = Vec::with_capacity(n * c * h * w);
    with_rng(|rng| {
        for &pixel in batch.data().iter() {
            let delta = rng.random_range(-max_delta..max_delta);
            news_images.push((pixel + delta).clamp(0.0, 1.0));
        }
    });
    Tensor::from_vec(news_images, [n, c, h, w])
}
