/// A tiny key=value parser used by the fixtures.
pub struct Parser {
    text: String,
    pos: usize,
}

impl Parser {
    pub fn new(text: &str) -> Self {
        Parser { text: text.to_string(), pos: 0 }
    }

    /// Read the next "key=value" pair, or None at the end.
    pub fn next_pair(&mut self) -> Option<(String, String)> {
        if self.pos >= self.text.len() {
            return None;
        }
        let rest = &self.text[self.pos..];
        let line = rest.lines().next().unwrap_or("");
        self.pos += line.len() + 1;
        let (key, value) = line.split_once('=')?;
        Some((key.trim().to_string(), value.trim().to_string()))
    }
}
