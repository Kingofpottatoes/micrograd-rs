use mg_tensor::{randn, with_rng};
use rand::RngExt;

#[derive(Debug, Clone)]
pub struct Genome {
    layers: Vec<usize>,
    weights: Vec<f32>,
    sigma: f32,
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
        Genome {
            layers,
            weights,
            sigma: 0.5,
        }
    }
    pub fn from_weights(layers: &[usize], weights: Vec<f32>) -> Genome {
        assert_eq!(
            weights.len(),
            param_count(layers),
            "the number of weight isnt matching architechture :  weights {:?} , layers: {:?}",
            weights,
            layers
        );
        let layers = layers.to_vec();
        Genome {
            layers,
            weights,
            sigma: 0.5,
        }
    }
    pub fn sigma(&self) -> f32 {
        self.sigma
    }
    pub fn weights(&self) -> Vec<f32> {
        self.weights.clone()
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
    pub fn mutate(&self, rate: f32) -> Genome {
        assert!(
            (0.0..=1.0).contains(&rate),
            "rate should be a probability between 0 and 1"
        );
        let mut weights = self.weights.clone();
        let n = weights.len();
        let sigma = with_rng(|rng| {
            let z = randn(rng);
            let sigma = (self.sigma * (z / (n as f32).sqrt()).exp()).max(1e-4);
            for w in weights.iter_mut() {
                if rng.random_bool(rate as f64) {
                    let z = randn(rng);
                    *w += sigma * z;
                }
            }
            sigma
        });
        Genome {
            layers: self.layers.clone(),
            weights,
            sigma,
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
