use mg_tensor::{Tensor,with_rng};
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
                        batch.data()[((img * c + channel) * h + (h-1-row)) * w + col]
                    } else {
                        batch.data()[((img * c + channel) * h + row) * w +col]
                    });
                }
            }
        }
    }
    Tensor::from_vec(flipped_images, [n, c, h, w])
}
