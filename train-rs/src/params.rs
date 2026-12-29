//! Named trainable tensors.
use candle_core::{safetensors, Device, Error, Result, Tensor, Var};
use std::collections::BTreeMap;
use std::path::Path;

pub struct Params(pub BTreeMap<String, Var>);

impl Params {
    pub fn get(&self, name: &str) -> Result<Tensor> {
        self.0.get(name).map(|v| v.as_tensor().clone()).ok_or_else(|| Error::Msg(format!("no parameter {name}")))
    }

    pub fn load(path: &Path, device: &Device) -> Result<Self> {
        let mut out = BTreeMap::new();
        for (name, tensor) in safetensors::load(path, device)? {
            out.insert(name, Var::from_tensor(&tensor)?);
        }
        Ok(Self(out))
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        let map: std::collections::HashMap<_, _> =
            self.0.iter().map(|(k, v)| (k.clone(), v.as_tensor().clone())).collect();
        safetensors::save(&map, path)
    }
}
