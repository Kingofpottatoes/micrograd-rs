use serde::{Deserialize, Serialize};
use std::{
    cell::{Cell, RefCell},
    collections::{HashMap, HashSet, VecDeque},
};

use crate::neat::trainable::TrainableNeat;
use mg_autograd::Var;
use mg_tensor::{Tensor, randn, with_rng};
use rand::{RngExt, seq::SliceRandom};
use std::fs::read_to_string;

thread_local! {
    static GLOBAL_COUNTER: Cell<usize> =  const { Cell::new(0) };
    static GLOBAL_GIVEN_NUMBERS:RefCell<HashMap<(usize,usize),usize>>=RefCell::new(HashMap::new());
    static GLOBAL_ID_NODES:Cell<usize> =  const { Cell::new(0) };
    static GLOBAL_INNOVATION_NUMBERS_TO_NODE_ID:RefCell<HashMap<usize,usize>>=RefCell::new(HashMap::new());
}
#[derive(Debug, Clone, PartialEq, Copy, Serialize, Deserialize)]
pub enum NodeKind {
    Input,
    Output,
    Hidden,
    Bias,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NodeGene {
    pub(crate) id: usize,
    pub(crate) kind: NodeKind,
    pub(crate) activation: Activation,
}
impl NodeGene {
    pub fn id(&self) -> usize {
        self.id
    }
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConnGene {
    pub(crate) from: usize,
    pub(crate) to: usize,
    pub(crate) weight: f32,
    pub(crate) enabled: bool,
    pub(crate) innovation: usize,
}
impl ConnGene {
    pub fn innovation(&self) -> usize {
        self.innovation
    }
    pub fn enabled(&self) -> bool {
        self.enabled
    }
    pub fn weight(&self) -> f32 {
        self.weight
    }
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NeatGenome {
    pub(crate) nodes: Vec<NodeGene>,
    pub(crate) connections: Vec<ConnGene>,
}

#[derive(Debug, Clone, PartialEq, Copy, Serialize, Deserialize)]
pub enum Activation {
    Identity,
    Tanh,
    Sigmoid,
    Relu,
    Sin,
}

impl Activation {
    const ALL: [Activation; 5] = [
        Activation::Identity,
        Activation::Relu,
        Activation::Sigmoid,
        Activation::Sin,
        Activation::Tanh,
    ];
    pub fn apply(&self, x: f32) -> f32 {
        match self {
            Activation::Identity => x,
            Activation::Relu => x.max(0.0),
            Activation::Sigmoid => 1.0 / (1.0 + (-x).exp()),
            Activation::Sin => x.sin(),
            Activation::Tanh => x.tanh(),
        }
    }
}
impl NeatGenome {
    pub fn new(n_inputs: usize, n_outputs: usize) -> NeatGenome {
        let mut nodes = Vec::new();
        let mut connections = Vec::new();
        for id in 0..n_inputs {
            nodes.push(NodeGene {
                id,
                kind: NodeKind::Input,
                activation: Activation::Identity,
            });
        }
        nodes.push(NodeGene {
            id: n_inputs,
            kind: NodeKind::Bias,
            activation: Activation::Identity,
        });
        for k in 0..n_outputs {
            nodes.push(NodeGene {
                id: k + n_inputs + 1,
                kind: NodeKind::Output,
                activation: Activation::Tanh,
            });
        }
        with_rng(|rng| {
            for from in 0..=n_inputs {
                for to in (n_inputs + 1)..=n_outputs + n_inputs {
                    connections.push(ConnGene {
                        from,
                        to,
                        weight: rng.random_range(-1.0..1.0),
                        enabled: true,
                        innovation: innovation_number(from, to),
                    });
                }
            }
        });

        NeatGenome { nodes, connections }
    }
    pub fn set_weights(&mut self, innovation: usize, weight: f32) {
        for connection in self.connections.iter_mut() {
            if connection.innovation() == innovation {
                connection.weight = weight;
                return;
            }
        }
        panic!("no connection with innovation {innovation}");
    }
    pub fn nodes(&self) -> &[NodeGene] {
        &self.nodes
    }
    pub fn connections(&self) -> &[ConnGene] {
        &self.connections
    }
    pub fn topological_order(&self) -> Vec<usize> {
        let mut topo = Vec::new();
        let mut queue: VecDeque<usize> = VecDeque::new();
        let mut entries: HashMap<usize, usize> = HashMap::new();
        for node in self.nodes.iter() {
            entries.insert(node.id, 0);
        }
        for connection in self.connections.iter() {
            if !connection.enabled {
                continue;
            }
            *entries.get_mut(&connection.to).unwrap() += 1;
        }
        for node in self.nodes.iter() {
            if entries[&node.id] == 0 {
                queue.push_back(node.id);
            }
        }
        while let Some(id) = queue.pop_front() {
            topo.push(id);
            for connection in self.connections.iter() {
                if connection.enabled && connection.from == id {
                    *entries.get_mut(&connection.to).unwrap() -= 1;
                    if entries[&connection.to] == 0 {
                        queue.push_back(connection.to);
                    }
                }
            }
        }
        topo
    }
    pub fn forward(&self, inputs: &[f32]) -> Vec<f32> {
        let n = self
            .nodes
            .iter()
            .filter(|value| value.kind == NodeKind::Input)
            .count();
        assert_eq!(inputs.len(), n, "forward expected {} inputs nodes", n);
        let order = self.topological_order();
        let mut values_by_id = HashMap::new();
        let mut kinds_by_id = HashMap::new();
        let mut activations_by_id = HashMap::new();
        for node in self.nodes.iter() {
            kinds_by_id.insert(node.id, node.kind);
            activations_by_id.insert(node.id, node.activation);
        }
        for id in order {
            let value = match kinds_by_id[&id] {
                NodeKind::Input => inputs[id],
                NodeKind::Bias => 1.0,
                NodeKind::Hidden | NodeKind::Output => {
                    let mut sum: f32 = 0.0;
                    for connection in self.connections.iter() {
                        if connection.enabled && connection.to == id {
                            sum += connection.weight * values_by_id[&connection.from];
                        }
                    }
                    activations_by_id[&id].apply(sum)
                }
            };
            values_by_id.insert(id, value);
        }
        let mut output = Vec::new();
        for node in self.nodes.iter() {
            if node.kind != NodeKind::Output {
                continue;
            }
            output.push(values_by_id[&node.id]);
        }
        output
    }
    pub fn add_node_mutation(&mut self) {
        let indices: Vec<usize> = self
            .connections
            .iter()
            .enumerate()
            .filter(|(_, a)| a.enabled)
            .map(|(i, _)| i)
            .collect();
        if indices.is_empty() {
            return;
        }
        let i = indices[with_rng(|rng| rng.random_range(0..indices.len()))];
        let from = self.connections[i].from;
        let to = self.connections[i].to;
        let weight = self.connections[i].weight;
        let id = node_id_for_split(
            self.connections[i].innovation,
            self.nodes.iter().map(|a| a.id).max().unwrap() + 1,
        );
        if self.nodes.iter().any(|node| node.id == id) {
            return;
        }
        self.connections[i].enabled = false;
        self.nodes.push(NodeGene {
            id,
            kind: NodeKind::Hidden,
            activation: Activation::Identity,
        });
        self.connections.push(ConnGene {
            from,
            to: id,
            weight: 1.0,
            enabled: true,
            innovation: innovation_number(from, id),
        });
        self.connections.push(ConnGene {
            from: id,
            to,
            weight,
            enabled: true,
            innovation: innovation_number(id, to),
        });
    }
    pub fn add_connection_mutation(&mut self) {
        let mut candidates: Vec<(usize, usize)> = Vec::new();
        for a in self.nodes.iter() {
            for b in self.nodes.iter() {
                if a.id == b.id
                    || self
                        .connections
                        .iter()
                        .any(|conn| conn.from == a.id && conn.to == b.id)
                    || b.kind == NodeKind::Bias
                    || b.kind == NodeKind::Input
                    || a.kind == NodeKind::Output
                {
                    continue;
                }
                candidates.push((a.id, b.id));
            }
        }
        if candidates.is_empty() {
            return;
        }
        with_rng(|rng| candidates.shuffle(rng));
        for (a, b) in candidates {
            self.connections.push(ConnGene {
                from: a,
                to: b,
                weight: with_rng(|rng| rng.random_range(-1.0..1.0)),
                enabled: true,
                innovation: innovation_number(a, b),
            });
            if self.topological_order().len() < self.nodes.len() {
                self.connections.pop();
                continue;
            }
            return;
        }
    }
    pub fn mutate_activation(&mut self, rate: f32) {
        assert!(
            (0.0..=1.0).contains(&rate),
            "rate should be between 0 and 1"
        );
        with_rng(|rng| {
            for node in self.nodes.iter_mut() {
                if node.kind == NodeKind::Hidden && rng.random_bool(rate as f64) {
                    node.activation = Activation::ALL[rng.random_range(0..Activation::ALL.len())]
                }
            }
        });
    }
    pub fn mutate_weights(&mut self, rate: f32, sigma: f32) {
        assert!(
            (0.0..=1.0).contains(&rate),
            "rate should be between 0 and 1"
        );
        with_rng(|rng| {
            for conn in self.connections.iter_mut() {
                if rng.random_bool(rate as f64) {
                    if rng.random_bool(0.1) {
                        conn.weight = rng.random_range(-1.0..1.0);
                    } else {
                        conn.weight += sigma * randn(rng);
                    }
                }
            }
        });
    }
    pub fn to_trainable(&self) -> TrainableNeat {
        let genome = self.clone();
        let mut weights = Vec::new();
        for conn in self.connections.iter() {
            if !conn.enabled {
                continue;
            }
            weights.push(Var::new(Tensor::fill([1, 1], conn.weight)));
        }
        TrainableNeat { genome, weights }
    }
    pub fn to_dot(&self) -> String {
        let mut graph = "digraph {\nrankdir=LR\n".to_string();
        for node in self.nodes.iter() {
            let id = node.id;
            if node.kind == NodeKind::Bias
                && !self
                    .connections
                    .iter()
                    .any(|conn| conn.enabled && conn.from == id)
            {
                continue;
            }
            let shape = match node.kind {
                NodeKind::Bias => "diamond",
                NodeKind::Hidden => "circle",
                NodeKind::Input => "box",
                NodeKind::Output => "doublecircle",
            };
            let label = if node.activation != Activation::Identity {
                format!("{id}: {:?}\\n{:?}", node.kind, node.activation)
            } else {
                format!("{id}: {:?}", node.kind)
            };
            graph.push_str(&format!("n{id} [label=\"{}\", shape={}];\n", label, shape));
        }
        for conn in self.connections.iter() {
            if !conn.enabled {
                continue;
            }
            let color = if conn.weight >= 0.0 { "blue" } else { "red" };
            let penwidth = (1.0 + conn.weight.abs()).min(5.0);
            let from = conn.from;
            let to = conn.to;
            let w = conn.weight;
            graph.push_str(&format!(
                "n{from} -> n{to} [label=\"w : {w:.2}\", color={color}, penwidth={penwidth:.2}];\n"
            ));
        }
        graph.push_str("}\n");
        graph
    }
    pub fn reachable_from_input(&self) -> HashSet<usize> {
        let mut visited = HashSet::new();
        let mut queue = VecDeque::new();
        for node in self.nodes.iter() {
            if node.kind == NodeKind::Input || node.kind == NodeKind::Bias {
                visited.insert(node.id);
                queue.push_back(node.id);
            }
        }
        while let Some(id) = queue.pop_front() {
            for conn in self.connections.iter() {
                if !conn.enabled || conn.from != id {
                    continue;
                }
                if visited.insert(conn.to) {
                    queue.push_back(conn.to);
                }
            }
        }
        visited
    }
    pub fn reaching_outputs(&self) -> HashSet<usize> {
        let mut visited = HashSet::new();
        let mut queue = VecDeque::new();
        for node in self.nodes.iter() {
            if node.kind == NodeKind::Output {
                visited.insert(node.id);
                queue.push_back(node.id);
            }
        }
        while let Some(id) = queue.pop_front() {
            for conn in self.connections.iter() {
                if !conn.enabled || conn.to != id {
                    continue;
                }
                if visited.insert(conn.from) {
                    queue.push_back(conn.from);
                }
            }
        }
        visited
    }
    pub fn pruned(&self) -> NeatGenome {
        let from_inputs = self.reachable_from_input();
        let from_outputs = self.reaching_outputs();
        let nodes = self
            .nodes
            .iter()
            .filter(|&node| {
                node.kind == NodeKind::Input
                    || node.kind == NodeKind::Bias
                    || node.kind == NodeKind::Output
                    || (from_inputs.contains(&node.id) && from_outputs.contains(&node.id))
            })
            .cloned()
            .collect::<Vec<NodeGene>>();
        let kept = nodes.iter().map(|n| n.id).collect::<HashSet<usize>>();
        let mut connections = Vec::new();
        for conn in self.connections.iter() {
            if kept.contains(&conn.from) && kept.contains(&conn.to) && conn.enabled {
                connections.push(conn.clone());
            }
        }
        NeatGenome { nodes, connections }
    }
    pub fn save(&self, path: &str) -> Result<(), Box<dyn std::error::Error>> {
        let json = serde_json::to_string_pretty(self)?;
        std::fs::write(path, json)?;
        Ok(())
    }
    pub fn load(path: &str) -> Result<NeatGenome, Box<dyn std::error::Error>> {
        let text = read_to_string(path)?;
        let genome: NeatGenome = serde_json::from_str(&text)?;
        if let Some(max_innovation) = genome.connections().iter().map(|a| a.innovation()).max() {
            ensure_innovation_is_above(max_innovation);
        }
        Ok(genome)
    }
}
pub fn innovation_number(from: usize, to: usize) -> usize {
    GLOBAL_GIVEN_NUMBERS.with(|table| {
        let mut table = table.borrow_mut();
        let r = table.entry((from, to));
        *r.or_insert_with(|| {
            GLOBAL_COUNTER.with(|c| {
                let count = c.get();
                c.set(count + 1);
                count
            })
        })
    })
}
pub fn ensure_innovation_is_above(n: usize) {
    if GLOBAL_COUNTER.get() < n + 1 {
        GLOBAL_COUNTER.set(n + 1);
    }
}
pub fn reset_innovations() {
    GLOBAL_GIVEN_NUMBERS.with(|table| {
        let mut table = table.borrow_mut();
        table.clear();
    })
}

pub fn crossover(fitter: &NeatGenome, other: &NeatGenome) -> NeatGenome {
    let mut innovation_table = HashMap::new();
    for conn in other.connections.iter() {
        innovation_table.insert(conn.innovation, conn);
    }
    let mut connections = Vec::new();
    with_rng(|rng| {
        for conn in fitter.connections.iter() {
            if let Some(&o) = innovation_table.get(&conn.innovation) {
                let mut chosen = conn;
                if rng.random_bool(0.5) {
                    chosen = o;
                }
                let mut child = chosen.clone();
                if !conn.enabled || !o.enabled {
                    child.enabled = rng.random_bool(0.25);
                }
                connections.push(child);
            } else {
                connections.push(conn.clone());
            }
        }
    });
    let nodes = fitter.nodes.clone();
    let mut child = NeatGenome { nodes, connections };
    if child.topological_order().len() < child.nodes.len() {
        for (child_conn, fitter_conn) in child.connections.iter_mut().zip(fitter.connections.iter())
        {
            child_conn.enabled = fitter_conn.enabled;
        }
    }
    child
}

pub fn node_id_for_split(split_innovation: usize, min_id: usize) -> usize {
    GLOBAL_INNOVATION_NUMBERS_TO_NODE_ID.with(|map| {
        *map.borrow_mut().entry(split_innovation).or_insert_with(|| {
            GLOBAL_ID_NODES.with(|c| {
                let id = c.get().max(min_id);
                c.set(id + 1);
                id
            })
        })
    })
}
