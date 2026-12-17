use crate::neat::genome::NeatGenome;
use std::collections::HashMap;

pub fn compatibility_distance(a: &NeatGenome, b: &NeatGenome, c1: f32, c2: f32, c3: f32) -> f32 {
    let mut innovation_table_a = HashMap::new();
    let mut innovation_table_b = HashMap::new();
    for conn in a.connections().iter() {
        innovation_table_a.insert(conn.innovation(), conn);
    }
    for conn in b.connections().iter() {
        innovation_table_b.insert(conn.innovation(), conn);
    }
    let a_max_innovation = a
        .connections()
        .iter()
        .map(|a| a.innovation())
        .max()
        .unwrap();
    let b_max_innovation = b
        .connections()
        .iter()
        .map(|a| a.innovation())
        .max()
        .unwrap();
    let mut excess = 0;
    let mut disjoint = 0;
    let mut matching = 0;
    let mut weight_diff_sum = 0.0;
    for conn in a.connections() {
        if let Some(&cb) = innovation_table_b.get(&conn.innovation()) {
            matching += 1;
            weight_diff_sum += (conn.weight() - cb.weight()).abs();
        } else if conn.innovation() > b_max_innovation {
            excess += 1;
        } else {
            disjoint += 1;
        }
    }
    for conn in b.connections() {
        if !innovation_table_a.contains_key(&conn.innovation()) {
            if conn.innovation() > a_max_innovation {
                excess += 1;
            } else {
                disjoint += 1;
            }
        }
    }
    let n = a.connections().len().max(b.connections().len()) as f32;
    let w = if matching != 0 {
        weight_diff_sum / matching as f32
    } else {
        0.0
    };
    (c1 * excess as f32) / n + (c2 * disjoint as f32) / n + c3 * w
}
