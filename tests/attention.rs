use mg_autograd::Var;
use mg_nn::{
    Module,
    attention::{Block, Head, MultiHead},
};
use mg_tensor::Tensor;

#[test]
fn head_forward_size_check() {
    let t = Var::new(Tensor::rand([2, 5, 8]));
    let head = Head::new(8, 4);
    let result = head.forward(&t);
    assert_eq!(result.data().shape(), [2, 5, 4])
}
#[test]
fn causality_check() {
    let t = Tensor::rand([1, 5, 8]);
    let head = Head::new(8, 4);
    let mut t2 = t.clone();
    for k in 0..8 {
        t2.set([0, 4, k], 100.0);
    }
    let x = Var::new(t);
    let x2 = Var::new(t2);
    let r1 = head.forward(&x);
    let r2 = head.forward(&x2);
    for i in 0..4 {
        for k in 0..4 {
            assert!((r1.data().get([0, i, k]) - r2.data().get([0, i, k])).abs() < 1e-4);
        }
    }
}
#[test]
fn multi_head_forward_size_check() {
    let t = Var::new(Tensor::rand([2, 5, 32]));
    let head = MultiHead::new(32, 4);
    let result = head.forward(&t);
    assert_eq!(result.data().shape(), [2, 5, 32])
}
#[test]
fn block_froward_size_check() {
    let t = Var::new(Tensor::rand([2, 5, 32]));
    let head = Block::new(32, 4, 0.0);
    let result = head.forward(&t);
    assert_eq!(result.data().shape(), [2, 5, 32])
}
