# micrograd-rs
 
![CI](https://github.com/Kingofpottatoes/micrograd-rs/actions/workflows/ci.yaml/badge.svg)
 
My own small AI library, written from scratch in Rust.
 
I wanted to build some projects involving AI, and I learned many things about the subject, which made me want to learn more and experiment, so I created this to play around.
 
## Features
 
- **Tensor**: N-D (`f32`, row-major), non-contiguous views
- **Var**: reverse-mode automatic differentiation on tensors.
  You can implement your own custom operations.
- **Layers**: Linear, ReLU, Tanh, Sigmoid, Sequential, Conv2d, MaxPool2d, Flatten, Dropout etc.
- **Optimizers**: SGD, Adam/AdamW
- **Losses**: MSE, BCE, cross-entropy
- **Save/Load**: save/load models to/from the safetensors format
- **Data**: `DataLoader` (batching), `one_hot`, load folder
- **Metrics**: confusion matrix, precision, recall, threshold prediction
- **Transformer**: multi-head attention with causal mask, LayerNorm, embedding and block pre-norm
- **Tokenizers**: char tokenizer and BPE (train, save and load)
- **Plots**: loss curve, decision boundary, weights, heatmap (with overlay) and computation graph plot.
- **Tests**: a lot of tests, which I *maybe* regret writing so many of
- **Scalar engine**: the original micrograd-style `Value` engine, kept for learning and experimenting with different 
architectures.
- **Neuroevolution**: `neat`, `ga`, OpenAI-ES, gradient fine tuning, JSON save and load, parallel evaluation 


## Cool stats
 
- 97% accuracy on MNIST with an MLP 784 → 128 → 10, 3 epochs, from scratch

<p align="center">
  <img src="showcase/losses_mnst.png" width="45%">
  <img src="showcase/weights.png" width="45%">
</p>

- Crack detection : recall: 0.99 precision: 0.98 with a small CNN (2 conv blocks, 32×32 grayscale).
 
 <p align="center">
  <img src="showcase/heatmap_cracks_overlay.png" width="45%">
</p>
 <p align="center">
    <img src="showcase/graph.svg" width="100%">
</p>

- NEAT xor : NEAT discovered that a sin neuron with well-chosen weights recreates XOR almost perfectly

(loss: 0.0000000036475662)

 <p align="center">
    <img src="showcase/graph_neat.svg" width="100%">
</p>

- A small GPT (attention, BPE tokenizer) trained on Shakespeare on a laptop CPU, in about 15 minutes:

(i still talk English better than him)

| Parameter | Value |
|---|---|
| Dataset | Tiny Shakespeare (~1.1M characters) |
| Tokenizer | BPE, 500 merges (vocabulary of 565 tokens) |
| Context length | 32 tokens |
| Embedding size | 64 |
| Heads / layers | 4 / 4 |
| Dropout | 0.2 |
| Parameters | ~240k |
| Optimizer | AdamW (lr 0.003, weight decay 0.1) |
| Batch size | 32 |
| Steps | 5000 |
| Training time | ~15 min on a Ryzen 5 4650U (CPU only) |
| Validation loss | 3.82 (≈ 1.68 per character) |

example of generated text:

```text
 base that teared of my meet you,
Or sweet the monly pretty from our kine;
She come this grace you marry and go
Prepution marched his crown of my face?

HENRY BOLINGBROKE:
How it is not not go to the word.

HENRY BOLINGBROKE:
How farewell?

MENENIUS:
Nay, night.

QUEEN MARGARET:
How, and Bolingbrokes of this law
That thou no despity of man me.

KING RICHARD III:
By him to power, nor bear may country
Compair: I must know not both no more need, and as majest
Put and and where not come to turning: where is a good and discousin England
Of them, and what we shall no more long
To take the follows: what's a fell and dukes
To do you to say.
```
it sounds like Shakespeare, but it makes no sense (yet).

## How to use it
 
Add this to your `Cargo.toml`:
 
```toml
micrograd-rs = { git = "https://github.com/Kingofpottatoes/micrograd-rs" }
```
 
with `features = ["viz"]` as an option.
 
## Examples
 
```rust
use micrograd_rs::prelude::*;
 
fn main() {
    let n_step = 3000;
    let lr = 2.0;
    //training set
    let xor_vec = vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    let target_vec = vec![0.0, 1.0, 1.0, 0.0];
    let xor = Var::new(Tensor::from_vec(xor_vec, vec![4, 2]));
    let target = Var::new(Tensor::from_vec(target_vec, vec![4, 1]));
    //2 layers
    let model = Sequential::new(vec![
        Box::new(Linear::with_init(2, 4, Init::Xavier)),
        Box::new(Tanh),
        Box::new(Linear::with_init(4, 1, Init::Xavier)),
        Box::new(Sigmoid),
    ]);
    let mut sgd = Sgd::new(model.parameters(), lr);
    //training loop
    for i in 0..n_step {
        let output = model.forward(&xor);
        let loss = bce_loss(&output, &target);
        //reset grad
        sgd.zero_grad();
        //backward
        loss.backward();
        sgd.step();
        if i % 300 == 0 {
            println!("{i}: loss:{}", loss.data().get(vec![0, 0]));
        }
    }
    let output = model.forward(&xor);
    let loss = bce_loss(&output, &target);
    println!("loss:{}", loss.data().get(vec![0, 0]));
    for i in 0..4 {
        println!("{}", output.data().get(vec![i, 0]))
    }
}
```
 
All examples are in `examples/`. Maybe I will add links to other projects I made using this library later.
 
To run them:
 
```bash
cargo run --release --example xor
cargo run --release --example three_class --features viz
cargo run --release --example mnist_train --features viz
cargo run --release --example mnist_train_cnn --features viz
cargo run --release --example mnist_view --features viz
cargo run --release --example mnist_test
cargo run --release --example cracks_train --features viz
cargo run --release --example cracks_eval --features viz
cargo run --release --example cracks_scan --features viz
cargo run --release --example graph --features viz
dot -Tsvg plot_results/graph.dot -o plot_results/graph.svg #you need Graphviz
cargo run --release --example evo_xor
cargo run --release --example evo_xor_es
cargo run --release --example neat_xor
cargo run --release --example neat_xor_lamark
dot -Tsvg plot_results/graph_neat.dot -o plot_results/graph_neat.svg #you need Graphviz
cargo run --release --example gpt_train
cargo run --release --example gpt_generate "Your prompt" #ROMEO: by default
```
 
The MNIST examples need the data in `data/mnist`.
Download these files from https://ossci-datasets.s3.amazonaws.com/mnist/:
 
- `train-images-idx3-ubyte.gz`
- `train-labels-idx1-ubyte.gz`
- `t10k-images-idx3-ubyte.gz`
- `t10k-labels-idx1-ubyte.gz`

Then run `gunzip data/mnist/*.gz`.
 
You need to run `mnist_train` before `mnist_test`, otherwise there is no model to load.

The cracks examples need the data in `data/cracks`.
Download the data set from : https://data.mendeley.com/datasets/5y9wdsg2zt/2

(thanks to them for the data set)

to train minigpt you need Shakespeare data, run :

```bash
mkdir -p data/shakespeare
curl -L -o data/shakespeare/input.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
```
 
## Organisation
 
| Module | Crate | Contents |
|---|---|---|
| `tensor` | `mg-tensor` | N-dimensional `f32` tensors |
| `autograd`, `ops` | `mg-autograd` | `Var`, the `Op` trait, gradients |
| `nn`, `loss`, `optimizer`, `data`, `io`, `metrics`, `vision`, `attention` | `mg-nn` | layers, losses, SGD/Adam(W), data loading, save/load, tokenizers, |
| `evo`| `mg-evo` | NEAT (with gradient fine-tuning), GA, OpenAI-ES |
| `visualizer` | `mg-viz` | plots (feature `viz`) computation graph |
 
## Tests
 
I wrote a big bunch of tests so that it would be easier to debug. Surprisingly, I quite enjoyed writing the tests for all the mathematical functions, especially the property checks.
 
## Goals
 
The main goal of this library is for all kinds of people to use it, and to be as free and usable as possible.
The only condition is that your project must also be open source, as the license requires.
 
Also, since I will probably be the only one using it, it's meant to be upgraded along with my needs and ideas, but if anyone wants to contribute, you're welcome!
 
