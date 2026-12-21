use mg_autograd::{Var, no_grad};
use mg_nn::optimizer::{Adam, Optimizer};
use mg_tensor::Tensor;
use std::collections::HashMap;

use crate::neat::genome::{
    Activation::{self},
    NeatGenome, NodeKind,
};

pub struct TrainableNeat {
    pub(crate) genome: NeatGenome,
    pub(crate) weights: Vec<Var>,
}

impl TrainableNeat {
    pub fn forward(&self, inputs: &[Var]) -> Vec<Var> {
        let batch = inputs[0].data().shape()[0];
        let mut edges = Vec::new();
        for (conn, weight) in self
            .genome
            .connections()
            .iter()
            .filter(|&c| c.enabled)
            .zip(self.weights.iter())
        {
            edges.push((conn.from, conn.to, weight));
        }
        let order = self.genome.topological_order();
        let mut values_by_id: HashMap<usize, Var> = HashMap::new();
        let mut kinds_by_id = HashMap::new();
        let mut activations_by_id = HashMap::new();
        for node in self.genome.nodes().iter() {
            kinds_by_id.insert(node.id, node.kind);
            activations_by_id.insert(node.id, node.activation);
        }
        let bias = Var::new(Tensor::fill([batch, 1], 1.0));
        for id in order {
            let value = match kinds_by_id[&id] {
                NodeKind::Input => inputs[id].clone(),
                NodeKind::Bias => bias.clone(),
                NodeKind::Hidden | NodeKind::Output => {
                    let mut sum = Var::new(Tensor::fill([batch, 1], 0.0));
                    for &(from, to, w) in edges.iter() {
                        if to == id {
                            let term = values_by_id[&from].mul_elem(w);
                            sum = sum.add(&term)
                        }
                    }
                    match activations_by_id[&id] {
                        Activation::Identity => sum,
                        Activation::Tanh => sum.tanh(),
                        Activation::Sin => sum.sin(),
                        Activation::Relu => sum.relu(),
                        Activation::Sigmoid => sum.sigmoid(),
                    }
                }
            };
            values_by_id.insert(id, value);
        }
        let mut outputs = Vec::new();
        for node in self.genome.nodes().iter() {
            if node.kind != NodeKind::Output {
                continue;
            }
            outputs.push(values_by_id[&node.id].clone());
        }
        outputs
    }
    pub fn parameters(&self) -> Vec<Var> {
        self.weights.clone()
    }
    pub fn write_back(&self) -> NeatGenome {
        let mut genome = self.genome.clone();
        for (conn, w) in genome
            .connections
            .iter_mut()
            .filter(|c| c.enabled)
            .zip(self.weights.iter())
        {
            conn.weight = w.data().get([0, 0]);
        }
        genome
    }
}

pub fn fine_tune(
    genome: &NeatGenome,
    inputs: &[Var],
    loss_fn: impl Fn(&[Var]) -> Var,
    steps: usize,
    lr: f32,
) -> NeatGenome {
    let trained = genome.to_trainable();
    let mut adam = Adam::new(trained.parameters(), lr);
    let mut best_loss = f32::INFINITY;
    let mut best_genome = trained.write_back();
    for _ in 0..steps {
        let output = trained.forward(inputs);
        let loss = loss_fn(&output);
        adam.zero_grad();
        loss.backward();
        let loss_value = loss.data().get([0, 0]);
        if loss_value < best_loss {
            best_loss = loss_value;
            best_genome = trained.write_back();
        }
        adam.step();
    }
    let final_loss = no_grad(|| {
        let output = trained.forward(inputs);
        loss_fn(&output)
    });
    let loss_value = final_loss.data().get([0, 0]);
    if loss_value < best_loss {
        best_genome = trained.write_back();
    }
    best_genome
}
