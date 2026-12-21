use mg_tensor::{randn, with_rng};

use crate::ga::genome::Genome;

pub struct OpenAiEs {
    layers: Vec<usize>,
    theta: Vec<f32>,
    sigma: f32,
    lr: f32,
    n_pairs: usize,
    noise: Vec<Vec<f32>>,
}

impl OpenAiEs {
    pub fn new(layers: &[usize], n_pairs: usize, sigma: f32, lr: f32) -> OpenAiEs {
        let layers = layers.to_vec();
        let theta = Genome::rand(&layers).weights().to_vec();
        OpenAiEs {
            layers,
            theta,
            sigma,
            lr,
            n_pairs,
            noise: Vec::new(),
        }
    }
    pub fn center(&self) -> Genome {
        Genome::from_weights(&self.layers, self.theta.clone())
    }
    ///return in +- eps order, candidates[2i] is +, candidate[2i+1] is -
    pub fn ask(&mut self) -> Vec<Genome> {
        self.noise.clear();
        with_rng(|rng| {
            for _ in 0..self.n_pairs {
                let mut new_noises = Vec::with_capacity(self.theta.len());
                for _ in 0..self.theta.len() {
                    new_noises.push(randn(rng));
                }
                self.noise.push(new_noises);
            }
        });
        let mut candidates = Vec::with_capacity(2 * self.n_pairs);
        for noises in &self.noise {
            let plus_weights = self
                .theta
                .iter()
                .zip(noises.iter())
                .map(|(w, n)| w + self.sigma * n)
                .collect();
            let minus_weights = self
                .theta
                .iter()
                .zip(noises.iter())
                .map(|(w, n)| w - self.sigma * n)
                .collect();
            candidates.push(Genome::from_weights(&self.layers, plus_weights));
            candidates.push(Genome::from_weights(&self.layers, minus_weights));
        }
        candidates
    }
    pub fn tell(&mut self, fitness: &[f32]) {
        assert_eq!(
            fitness.len(),
            2 * self.n_pairs,
            "you should have a fitness for every member of the population"
        );
        let s = centered_ranks(fitness);
        let mut grad = vec![0.0; self.theta.len()];
        for k in 0..grad.len() {
            for i in 0..self.noise.len() {
                grad[k] += (s[2 * i] - s[2 * i + 1]) * self.noise[i][k];
            }
            grad[k] /= 2.0 * self.n_pairs as f32 * self.sigma;
            self.theta[k] += self.lr * grad[k];
        }
    }
}

pub fn centered_ranks(fitness: &[f32]) -> Vec<f32> {
    let n = fitness.len();
    assert!(
        n >= 2,
        "centered ranks need at least 2 fitness value, got {n}"
    );
    let mut indices: Vec<usize> = (0..n).collect();
    indices.sort_by(|&a, &b| fitness[a].partial_cmp(&fitness[b]).unwrap());
    let mut results = vec![0.0; n];
    for r in 0..n {
        results[indices[r]] = (r as f32) / (n as f32 - 1.0) - 0.5;
    }
    results
}
