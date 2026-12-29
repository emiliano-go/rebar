//! BERT encoder with gradients. Parameter names are the Hugging Face ones, so a checkpoint loads
//! as it is. Layer norm is written out: candle's fused one has no backward pass.
use crate::params::Params;
use candle_core::{DType, Result, Tensor, D};

pub const DROPOUT: f32 = 0.1;
const EPS: f64 = 1e-12;

pub fn drop(x: Tensor, train: bool) -> Result<Tensor> {
    if train { candle_nn::ops::dropout(&x, DROPOUT) } else { Ok(x) }
}

fn norm(p: &Params, name: &str, x: &Tensor) -> Result<Tensor> {
    let mean = x.mean_keepdim(D::Minus1)?;
    let x = x.broadcast_sub(&mean)?;
    let var = x.sqr()?.mean_keepdim(D::Minus1)?;
    let x = x.broadcast_div(&(var + EPS)?.sqrt()?)?;
    x.broadcast_mul(&p.get(&format!("{name}.weight"))?)?
        .broadcast_add(&p.get(&format!("{name}.bias"))?)
}

/// x @ weight^T + bias over the last dimension.
pub fn linear(p: &Params, name: &str, x: &Tensor) -> Result<Tensor> {
    let w = p.get(&format!("{name}.weight"))?;
    let mut shape = x.dims().to_vec();
    let inner = shape.pop().unwrap_or(0);
    let rows: usize = shape.iter().product();
    shape.push(w.dim(0)?);
    let y = x.contiguous()?.reshape((rows, inner))?.matmul(&w.t()?.contiguous()?)?;
    y.broadcast_add(&p.get(&format!("{name}.bias"))?)?.reshape(shape)
}

/// `blocked` is (batch, 1, 1, len): 0 where a token is read, a very low number where it is padding.
pub fn layer(p: &Params, i: usize, heads: usize, x: &Tensor, blocked: &Tensor, train: bool) -> Result<Tensor> {
    let base = format!("encoder.encoder.layer.{i}");
    let (batch, len, width) = x.dims3()?;
    let size = width / heads;
    let split = |name: &str| -> Result<Tensor> {
        linear(p, &format!("{base}.attention.self.{name}"), x)?
            .reshape((batch, len, heads, size))?
            .transpose(1, 2)?
            .contiguous()
    };
    let (q, k, v) = (split("query")?, split("key")?, split("value")?);
    let scores = (q.matmul(&k.transpose(2, 3)?.contiguous()?)? / (size as f64).sqrt())?;
    let weights = candle_nn::ops::softmax(&scores.broadcast_add(blocked)?, D::Minus1)?;
    let mixed = drop(weights, train)?.matmul(&v)?.transpose(1, 2)?.contiguous()?.reshape((batch, len, width))?;
    let out = drop(linear(p, &format!("{base}.attention.output.dense"), &mixed)?, train)?;
    let x = norm(p, &format!("{base}.attention.output.LayerNorm"), &(x + out)?)?;
    let mid = linear(p, &format!("{base}.intermediate.dense"), &x)?.gelu_erf()?;
    let out = drop(linear(p, &format!("{base}.output.dense"), &mid)?, train)?;
    norm(p, &format!("{base}.output.LayerNorm"), &(x + out)?)
}

/// ids, types and mask are (batch, len).
pub fn embed(p: &Params, ids: &Tensor, types: &Tensor, train: bool) -> Result<Tensor> {
    let (batch, len) = ids.dims2()?;
    let base = "encoder.embeddings";
    let look = |name: &str, at: &Tensor| -> Result<Tensor> {
        let table = p.get(&format!("{base}.{name}.weight"))?;
        let width = table.dim(1)?;
        table.index_select(&at.flatten_all()?, 0)?.reshape((batch, len, width))
    };
    let words = look("word_embeddings", ids)?;
    let kinds = look("token_type_embeddings", types)?;
    let places = p.get(&format!("{base}.position_embeddings.weight"))?.narrow(0, 0, len)?;
    let sum = (words + kinds)?.broadcast_add(&places.unsqueeze(0)?)?;
    drop(norm(p, &format!("{base}.LayerNorm"), &sum)?, train)
}

pub fn blocked(mask: &Tensor) -> Result<Tensor> {
    let (batch, len) = mask.dims2()?;
    let off = (1.0 - mask.to_dtype(DType::F32)?)?;
    (off * -1e30)?.reshape((batch, 1, 1, len))
}
