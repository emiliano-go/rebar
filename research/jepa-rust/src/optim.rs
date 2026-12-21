//! Adam, gradient clipping, and EMA target updates.

pub struct Adam {
    pub lr: f32,
    pub b1: f32,
    pub b2: f32,
    pub eps: f32,
    pub t: u32,
    m: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
}

impl Adam {
    pub fn new(lr: f32) -> Self {
        Adam {
            lr,
            b1: 0.9,
            b2: 0.999,
            eps: 1e-8,
            t: 0,
            m: Vec::new(),
            v: Vec::new(),
        }
    }

    pub fn step(&mut self, params: &mut [&mut [f32]], grads: &mut [&mut [f32]]) {
        if self.m.is_empty() {
            for g in grads.iter() {
                self.m.push(vec![0.0; g.len()]);
                self.v.push(vec![0.0; g.len()]);
            }
        }
        self.t += 1;
        let bc1 = 1.0 - self.b1.powi(self.t as i32);
        let bc2 = 1.0 - self.b2.powi(self.t as i32);
        for (i, (p, g)) in params.iter_mut().zip(grads.iter()).enumerate() {
            for j in 0..p.len() {
                let gj = g[j];
                self.m[i][j] = self.b1 * self.m[i][j] + (1.0 - self.b1) * gj;
                self.v[i][j] = self.b2 * self.v[i][j] + (1.0 - self.b2) * gj * gj;
                let mh = self.m[i][j] / bc1;
                let vh = self.v[i][j] / bc2;
                p[j] -= self.lr * mh / (vh.sqrt() + self.eps);
            }
        }
    }
}

pub fn grad_norm(grads: &[&mut [f32]]) -> f32 {
    let mut sq = 0.0f32;
    for g in grads.iter() {
        for v in g.iter() {
            sq += v * v;
        }
    }
    sq.sqrt()
}

pub fn clip_grads(grads: &mut [&mut [f32]], max_norm: f32) -> f32 {
    let n = grad_norm(grads);
    if n > max_norm && n > 0.0 {
        let s = max_norm / n;
        for g in grads.iter_mut() {
            for v in g.iter_mut() {
                *v *= s;
            }
        }
    }
    n
}

pub fn ema_update(target: &mut [&mut [f32]], source: &[&[f32]], momentum: f32) {
    for (t, s) in target.iter_mut().zip(source.iter()) {
        for j in 0..t.len() {
            t[j] = momentum * t[j] + (1.0 - momentum) * s[j];
        }
    }
}
