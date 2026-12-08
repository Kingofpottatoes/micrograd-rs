pub struct Genome {
    layers: Vec<usize>,
    weights: Vec<usize>,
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
