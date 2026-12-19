// Fixture: a struct, an impl and a main.
pub struct Acc {
    total: i64,
}

impl Acc {
    pub fn add(&mut self, v: i64) -> i64 {
        self.total += v;
        self.total
    }
}

fn main() {
    let mut a = Acc { total: 0 };
    println!("{}", a.add(41) + 1);
}
