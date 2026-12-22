use crate::ops::Op;
use crate::ops::activation::{LeakyRelu, Relu, Sigmoid, Sin, Softmax, Tanh};
use crate::ops::elementwise::{Add, Dropout, Log, MulElem, Pow, Scale, Sub};
use crate::ops::loss::CrossEntropy;
use crate::ops::mat::{
    AvgPool2d, Concat, Embedding, Im2Col, MatMul, MaxPool2d, Pad2d, Permute, Reshape,
};
use crate::ops::reduce::{Mean, Sum, SumAxis};
use mg_tensor::Tensor;
use std::cell::Cell;
use std::cell::{Ref, RefCell};
use std::collections::HashSet;
use std::rc::Rc;

thread_local! {
    static GRAD_ENABLED: Cell<bool> = const { Cell::new(true) };
}

pub struct VarData {
    data: Tensor,
    grad: Tensor,
    children: Vec<Var>,
    op: Option<Rc<dyn Op>>,
}

#[derive(Clone)]
pub struct Var(Rc<RefCell<VarData>>);

impl Var {
    pub fn data(&self) -> Ref<'_, Tensor> {
        Ref::map(self.0.borrow(), |d| &d.data)
    }
    pub fn grad(&self) -> Ref<'_, Tensor> {
        Ref::map(self.0.borrow(), |d| &d.grad)
    }
    pub fn children(&self) -> Ref<'_, Vec<Var>> {
        Ref::map(self.0.borrow(), |d| &d.children)
    }
    pub fn op(&self) -> Option<Rc<dyn Op>> {
        self.0.borrow().op.clone()
    }
    pub fn id(&self) -> usize {
        Rc::as_ptr(&self.0) as usize
    }
    pub fn from_op(data: Tensor, children: Vec<Var>, op: Option<Rc<dyn Op>>) -> Var {
        let grad = Tensor::fill(data.shape(), 0.0);
        Var(Rc::new(RefCell::new(VarData {
            data,
            grad,
            children,
            op,
        })))
    }
    pub fn new(data: Tensor) -> Var {
        Var::from_op(data, vec![], None)
    }
    pub fn detach(&self) -> Var {
        Var::new(self.data().clone())
    }
    pub fn matmul(&self, other: &Var) -> Var {
        Var::apply(Rc::new(MatMul), &[self, other])
    }
    pub fn tanh(&self) -> Var {
        Var::apply(Rc::new(Tanh), &[self])
    }
    pub fn sin(&self) -> Var {
        Var::apply(Rc::new(Sin), &[self])
    }
    pub fn sum(&self) -> Var {
        Var::apply(Rc::new(Sum), &[self])
    }
    pub fn add(&self, other: &Var) -> Var {
        Var::apply(Rc::new(Add), &[self, other])
    }
    pub fn sub(&self, other: &Var) -> Var {
        Var::apply(Rc::new(Sub), &[self, other])
    }
    pub fn scale(&self, scale: f32) -> Var {
        Var::apply(Rc::new(Scale(scale)), &[self])
    }
    pub fn sigmoid(&self) -> Var {
        Var::apply(Rc::new(Sigmoid), &[self])
    }
    pub fn mul_elem(&self, other: &Var) -> Var {
        Var::apply(Rc::new(MulElem), &[self, other])
    }
    pub fn reshape(&self, shape: &[usize]) -> Var {
        let shape = shape.to_vec();
        Var::apply(Rc::new(Reshape { shape }), &[self])
    }
    pub fn relu(&self) -> Var {
        Var::apply(Rc::new(Relu), &[self])
    }
    pub fn log(&self) -> Var {
        Var::apply(Rc::new(Log), &[self])
    }
    pub fn softmax_rows(&self) -> Var {
        Var::apply(Rc::new(Softmax), &[self])
    }
    pub fn pow(&self, e: f32) -> Var {
        Var::apply(Rc::new(Pow { exponent: e }), &[self])
    }
    pub fn mean(&self) -> Var {
        Var::apply(Rc::new(Mean), &[self])
    }
    pub fn sum_axis(&self, axis: usize) -> Var {
        Var::apply(Rc::new(SumAxis { axis }), &[self])
    }
    pub fn mean_axis(&self, axis: usize) -> Var {
        let size = self.data().shape()[axis];
        self.sum_axis(axis).scale(1.0 / size as f32)
    }
    pub fn im2col(&self, k: usize, stride: usize) -> Var {
        Var::apply(Rc::new(Im2Col { k, stride }), &[self])
    }
    pub fn permute(&self, axis: &[usize]) -> Var {
        let axis = axis.to_vec();
        Var::apply(Rc::new(Permute { axis }), &[self])
    }
    pub fn max_pool2d(&self, p: usize) -> Var {
        Var::apply(Rc::new(MaxPool2d { p }), &[self])
    }
    pub fn avg_pool2d(&self, p: usize) -> Var {
        Var::apply(Rc::new(AvgPool2d { p }), &[self])
    }
    pub fn pad2d(&self, p: usize) -> Var {
        Var::apply(Rc::new(Pad2d { p }), &[self])
    }
    pub fn leaky_relu(&self, slope: f32) -> Var {
        Var::apply(Rc::new(LeakyRelu { slope }), &[self])
    }
    pub fn dropout(&self, p: f32) -> Var {
        let mask = Tensor::rand(self.data().shape()).map(|v| {
            let u = (v + 1.0) / 2.0;
            if u > p { 1.0 / (1.0 - p) } else { 0.0 }
        });
        Var::apply(Rc::new(Dropout { mask }), &[self])
    }
    pub fn concat(vars: &[&Var]) -> Var {
        Var::apply(Rc::new(Concat), vars)
    }
    pub fn embedding(&self, ids: &[usize]) -> Var {
        Var::apply(Rc::new(Embedding { ids: ids.to_vec() }), &[self])
    }
    pub fn apply(op: Rc<dyn Op>, inputs: &[&Var]) -> Var {
        let output = {
            let inputs_ref: Vec<Ref<Tensor>> = inputs.iter().map(|v| v.data()).collect();
            let inputs_value: Vec<&Tensor> = inputs_ref.iter().map(|r| &**r).collect();
            op.forward(&inputs_value)
        };
        if !GRAD_ENABLED.get() {
            return Var::new(output);
        }
        let children = inputs.iter().map(|v| (*v).clone()).collect();
        Var::from_op(output, children, Some(op))
    }
    pub fn cross_entropy(&self, target: &Var) -> Var {
        Var::apply(Rc::new(CrossEntropy), &[self, target])
    }
    fn accumulate_grad(&self, g: &Tensor) {
        let mut d = self.0.borrow_mut();
        d.grad = d.grad.add(g);
    }
    fn local_backward(&self) {
        let me = self.0.borrow();
        let op = &me.op;
        let data = &me.data;
        let grad = &me.grad;
        let children = &me.children;
        if let Some(op) = op {
            let grads = {
                let children_ref: Vec<Ref<Tensor>> = children.iter().map(|c| c.data()).collect();
                let children_value: Vec<&Tensor> = children_ref.iter().map(|r| &**r).collect();
                op.backward(&children_value, grad, data)
            };
            assert_eq!(grads.len(), children.len());
            for (child, g) in children.iter().zip(grads.iter()) {
                child.accumulate_grad(g);
            }
        }
    }
    pub fn backward(&self) {
        let shape = self.data().shape().to_vec();
        assert_eq!(shape, [1, 1]);
        let mut visited = HashSet::new();
        let mut topo = Vec::new();
        build_topo(self, &mut visited, &mut topo);
        self.0.borrow_mut().grad = Tensor::fill(shape, 1.0);
        for var in topo.iter().rev() {
            var.local_backward();
        }
    }
    pub fn set_grad(&self, value: f32) {
        let mut g = self.0.borrow_mut();
        g.grad = Tensor::fill(g.data.shape(), value);
    }
    pub fn apply_delta(&self, delta: &Tensor) {
        let mut d = self.0.borrow_mut();
        d.data = d.data.add(&delta.scale(-1.0));
    }
    pub fn set_data(&self, data: Tensor) {
        let mut d = self.0.borrow_mut();
        assert_eq!(
            d.data.shape(),
            data.shape(),
            "set_data: shape mismatch {:?} vs {:?}",
            d.data.shape(),
            data.shape()
        );
        d.data = data;
    }
}

fn build_topo(node: &Var, visited: &mut HashSet<*const RefCell<VarData>>, topo: &mut Vec<Var>) {
    let id = Rc::as_ptr(&node.0);
    if !visited.insert(id) {
        return;
    }
    let children = node.0.borrow().children.clone();
    for child in children {
        build_topo(&child, visited, topo);
    }
    topo.push(node.clone());
}

pub fn no_grad<R>(f: impl FnOnce() -> R) -> R {
    let start_value = GRAD_ENABLED.get();
    GRAD_ENABLED.set(false);
    let result = f();
    GRAD_ENABLED.set(start_value);
    result
}
