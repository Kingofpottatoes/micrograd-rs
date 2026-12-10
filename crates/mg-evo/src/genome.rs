use mg_tensor::with_rng;
use rand::RngExt;

#[derive(Debug, Clone)]
pub struct Genome {
    layers: Vec<usize>,
    weights: Vec<f32>,
}

impl Genome {
    pub fn rand(layers: &[usize]) -> Genome {
        let layers = layers.to_vec();
        let n_weights = param_count(&layers);
        let weights = with_rng(|rng| {
            let mut data = Vec::new();
            for _ in 0..n_weights {
                data.push(rng.random_range(-1.0..1.0));
            }
            data
        });
        Genome { layers, weights }
    }
    pub fn from_weights(layers: &[usize], weights: Vec<f32>) -> Genome {
        let layers = layers.to_vec();
        Genome { layers, weights }
    }
    pub fn forward(&self, activations: &[f32]) -> Vec<f32> {
        assert_eq!(
            activations.len(),
            self.layers[0],
            "inputs dosnt have the right size"
        );
        let mut activations = activations.to_vec();
        let mut offset = 0;
        for paire in self.layers.windows(2) {
            let mut outputs = Vec::new();
            let a = paire[0];
            let b = paire[1];
            for j in 0..b {
                let mut sum = self.weights[offset + a * b + j];
                for (i, activation) in activations.iter().enumerate() {
                    sum += activation * self.weights[offset + i * b + j];
                }
                outputs.push(sum.tanh());
            }
            offset += a * b + b;
            activations = outputs
        }
        activations
    }
    pub fn mutate(&self, rate: f32, strength: f32) -> Genome {
        assert!(
            (0.0..=1.0).contains(&rate),
            "rate should be a probability between 0 and 1"
        );
        let mut weights = self.weights.clone();
        with_rng(|rng| {
            for w in weights.iter_mut() {
                if rng.random_bool(rate as f64) {
                    *w += rng.random_range(-strength..=strength);
                }
            }
        });
        Genome {
            layers: self.layers.clone(),
            weights,
        }
    }
}
pub fn param_count(layers: &[usize]) -> usize {
    let mut weight_size = 0;
    for paire in layers.windows(2) {
        let a = paire[0];
        let b = paire[1];
        weight_size += (a * b) + b;
    }
    weight_size
}
