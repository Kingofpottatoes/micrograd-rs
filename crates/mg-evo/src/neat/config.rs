#[derive(Debug, Clone)]
pub struct NeatConfig {
    pub target_species: usize,
    pub c1: f32,
    pub c2: f32,
    pub c3: f32,
    pub threshold_init: f32,
    pub threshold_step: f32,
    pub threshold_min: f32,
    pub survival_ratio: f32,
    pub crossover_prob: f32,
    pub weight_mutation_rate: f32,
    pub weight_sigma: f32,
    pub add_node_prob: f32,
    pub add_connection_prob: f32,
    pub activation_mutation_rate: f32,
}
impl Default for NeatConfig {
    fn default() -> Self {
        NeatConfig {
            target_species: 10,
            c1: 1.0,
            c2: 1.0,
            c3: 0.4,
            threshold_init: 3.0,
            threshold_min: 0.3,
            threshold_step: 0.3,
            survival_ratio: 0.5,
            crossover_prob: 0.75,
            weight_mutation_rate: 0.8,
            weight_sigma: 0.5,
            add_node_prob: 0.03,
            add_connection_prob: 0.05,
            activation_mutation_rate: 0.1,
        }
    }
}
