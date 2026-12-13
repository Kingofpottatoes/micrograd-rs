use std::{
    cell::{Cell, RefCell},
    collections::HashMap,
};

use mg_tensor::with_rng;
use rand::RngExt;

thread_local! {
    static GLOBAL_COUNTER: Cell<usize> =  Cell::new(0);
    static GLOBAL_GIVEN_NUMBERS:RefCell<HashMap<(usize,usize),usize>>=RefCell::new(HashMap::new());
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum NodeKind {
    Input,
    Output,
    Hidden,
    Bias,
}

#[derive(Debug, Clone)]
pub struct NodeGene {
    id: usize,
    kind: NodeKind,
}
#[derive(Debug, Clone)]
pub struct ConnGene {
    from: usize,
    to: usize,
    weight: f32,
    enabled: bool,
    innovation: usize,
}
impl ConnGene{
    pub fn innovation(&self)->usize{
        self.innovation
    }
}
#[derive(Debug, Clone)]
pub struct NeatGenome {
    nodes: Vec<NodeGene>,
    connections: Vec<ConnGene>,
}

impl NeatGenome {
    pub fn new(n_inputs: usize, n_outputs: usize) -> NeatGenome {
        let mut nodes = Vec::new();
        let mut connections = Vec::new();
        for id in 0..n_inputs {
            nodes.push(NodeGene {
                id,
                kind: NodeKind::Input,
            });
        }
        nodes.push(NodeGene {
            id: n_inputs,
            kind: NodeKind::Bias,
        });
        for k in 0..n_outputs {
            nodes.push(NodeGene {
                id: k + n_inputs + 1,
                kind: NodeKind::Output,
            });
        }
        with_rng(|rng| {
            for from in 0..=n_inputs {
                for to in (n_inputs+1)..=n_outputs+n_inputs {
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
    pub fn nodes(&self)->&[NodeGene]{
        &self.nodes
    }
    pub fn connections(&self)->&[ConnGene]{
        &self.connections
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

pub fn reset_innovations() {
    GLOBAL_GIVEN_NUMBERS.with(|table| {
        let mut table = table.borrow_mut();
        table.clear();
    })
}
