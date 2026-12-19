//! Code navigation index: symbols, references, imports and call sites.
//!
//! The organ's document index answers "which document mentions X"; a code
//! repository needs a different shape: a definition table (file, line span,
//! kind, container), an occurrence table (every identifier use with the
//! enclosing definition), an import graph and a call graph. This module builds
//! that sidecar from a source tree, persists it in a compact binary form and
//! answers definition / reference / caller / search / context queries with
//! line-accurate citations.
//!
//! Indexing is incremental: a file whose (mtime, size, FNV hash) is unchanged
//! is carried over from the previous index, so re-indexing a large tree after
//! one edit only reparses the edited file.
//!
//! Languages are parsed by a small hand-written scanner (std only, no
//! dependencies): Python, Rust, JS/TS/JSX, JSON, TOML, YAML and Markdown. The
//! scanner is lexical - it knows comments and string literals per language, so
//! a name inside a comment or a string is never a reference - and the
//! definition extraction is structural (indentation for Python, braces for
//! Rust/JS, key lines for the config formats). Every emitted fact carries the
//! line it was read from.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};

// ---------------------------------------------------------------- language

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Lang {
    Python,
    Rust,
    Js,
    Ts,
    Json,
    Toml,
    Yaml,
    Markdown,
    Other,
}

impl Lang {
    pub fn from_path(path: &str) -> Lang {
        let ext = path.rsplit('.').next().unwrap_or("").to_ascii_lowercase();
        match ext.as_str() {
            "py" | "pyi" => Lang::Python,
            "rs" => Lang::Rust,
            "js" | "mjs" | "cjs" | "jsx" => Lang::Js,
            "ts" | "tsx" | "mts" | "cts" => Lang::Ts,
            "json" => Lang::Json,
            "toml" => Lang::Toml,
            "yml" | "yaml" => Lang::Yaml,
            "md" | "markdown" | "mdx" => Lang::Markdown,
            _ => Lang::Other,
        }
    }

    fn id(self) -> u8 {
        match self {
            Lang::Python => 0,
            Lang::Rust => 1,
            Lang::Js => 2,
            Lang::Ts => 3,
            Lang::Json => 4,
            Lang::Toml => 5,
            Lang::Yaml => 6,
            Lang::Markdown => 7,
            Lang::Other => 8,
        }
    }

    fn from_id(id: u8) -> Lang {
        match id {
            0 => Lang::Python,
            1 => Lang::Rust,
            2 => Lang::Js,
            3 => Lang::Ts,
            4 => Lang::Json,
            5 => Lang::Toml,
            6 => Lang::Yaml,
            7 => Lang::Markdown,
            _ => Lang::Other,
        }
    }

}

// ---------------------------------------------------------------- records

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SymKind {
    Function,
    Method,
    Class,
    Struct,
    Enum,
    Trait,
    Impl,
    Module,
    Const,
    Type,
    Macro,
    Field,
    Key,
    Heading,
    Variable,
    Interface,
}

impl SymKind {
    fn as_str(self) -> &'static str {
        match self {
            SymKind::Function => "function",
            SymKind::Method => "method",
            SymKind::Class => "class",
            SymKind::Struct => "struct",
            SymKind::Enum => "enum",
            SymKind::Trait => "trait",
            SymKind::Impl => "impl",
            SymKind::Module => "module",
            SymKind::Const => "const",
            SymKind::Type => "type",
            SymKind::Macro => "macro",
            SymKind::Field => "field",
            SymKind::Key => "key",
            SymKind::Heading => "heading",
            SymKind::Variable => "variable",
            SymKind::Interface => "interface",
        }
    }

    fn id(self) -> u8 {
        match self {
            SymKind::Function => 0,
            SymKind::Method => 1,
            SymKind::Class => 2,
            SymKind::Struct => 3,
            SymKind::Enum => 4,
            SymKind::Trait => 5,
            SymKind::Impl => 6,
            SymKind::Module => 7,
            SymKind::Const => 8,
            SymKind::Type => 9,
            SymKind::Macro => 10,
            SymKind::Field => 11,
            SymKind::Key => 12,
            SymKind::Heading => 13,
            SymKind::Variable => 14,
            SymKind::Interface => 15,
        }
    }

    fn from_id(id: u8) -> SymKind {
        match id {
            0 => SymKind::Function,
            1 => SymKind::Method,
            2 => SymKind::Class,
            3 => SymKind::Struct,
            4 => SymKind::Enum,
            5 => SymKind::Trait,
            6 => SymKind::Impl,
            7 => SymKind::Module,
            8 => SymKind::Const,
            9 => SymKind::Type,
            10 => SymKind::Macro,
            11 => SymKind::Field,
            12 => SymKind::Key,
            13 => SymKind::Heading,
            14 => SymKind::Variable,
            _ => SymKind::Interface,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RefKind {
    /// The occurrence is the definition's own name.
    Def,
    /// The identifier is followed by `(` (a call or constructor).
    Call,
    /// The identifier appears in an import / use / from statement.
    Import,
    /// Any other identifier use (type position, field access, argument...).
    Use,
}

impl RefKind {
    fn id(self) -> u8 {
        match self {
            RefKind::Def => 0,
            RefKind::Call => 1,
            RefKind::Import => 2,
            RefKind::Use => 3,
        }
    }

    fn from_id(id: u8) -> RefKind {
        match id {
            0 => RefKind::Def,
            1 => RefKind::Call,
            2 => RefKind::Import,
            _ => RefKind::Use,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            RefKind::Def => "def",
            RefKind::Call => "call",
            RefKind::Import => "import",
            RefKind::Use => "use",
        }
    }
}

/// One definition. `name` and `container` are ids into `CodeIndex::names`
/// (`u32::MAX` means no container); keeping the strings in one table is what
/// makes the on-disk index small - a name used a thousand times is stored
/// once.
#[derive(Clone, Debug)]
pub struct Symbol {
    pub name: u32,
    pub kind: SymKind,
    pub line: u32,
    pub end_line: u32,
    pub col: u32,
    pub container: u32,
    pub sig: String,
}

/// One identifier occurrence (including the definition's own name).
#[derive(Clone, Debug)]
pub struct Ref {
    pub name: u32,
    pub kind: RefKind,
    pub line: u32,
    pub col: u32,
    /// Local symbol index of the innermost enclosing definition, or
    /// `u32::MAX` at file scope.
    pub owner: u32,
}

/// One import statement: the raw module text plus the imported names.
#[derive(Clone, Debug)]
pub struct Import {
    pub module: String,
    pub line: u32,
    pub names: Vec<u32>,
}

#[derive(Clone, Debug)]
pub struct FileIndex {
    pub path: String,
    pub lang: Lang,
    pub mtime: u64,
    pub size: u64,
    pub hash: u64,
    pub lines: u32,
    pub symbols: Vec<Symbol>,
    pub refs: Vec<Ref>,
    pub imports: Vec<Import>,
}

/// The whole index. `names` is the shared string table.
#[derive(Clone, Debug)]
pub struct CodeIndex {
    pub root: String,
    pub parser: u32,
    pub built_ms: u64,
    pub names: Vec<String>,
    pub files: Vec<FileIndex>,
}

impl CodeIndex {
    pub fn new(root: &str) -> CodeIndex {
        CodeIndex {
            root: root.to_string(),
            parser: PARSER_VERSION,
            built_ms: 0,
            names: Vec::new(),
            files: Vec::new(),
        }
    }

    pub fn name(&self, id: u32) -> &str {
        if id == u32::MAX {
            ""
        } else {
            self.names.get(id as usize).map(|s| s.as_str()).unwrap_or("")
        }
    }

    pub fn file_by_path(&self, path: &str) -> Option<usize> {
        self.files.iter().position(|f| f.path == path)
    }

    /// Files touched by an import edge (best effort resolution of the
    /// module text to a file in the index). The module text keeps every
    /// segment the parser saw (`crate::pkg::core::Engine`), so resolution
    /// tries the full path and then progressively shorter prefixes.
    pub fn resolve_import(&self, from: usize, module: &str) -> Vec<usize> {
        let lang = self.files[from].lang;
        let from_dir = Path::new(&self.files[from].path)
            .parent()
            .map(|p| p.to_path_buf())
            .unwrap_or_default();
        let mut spellings: Vec<String> = vec![module.to_string()];
        let sep = if lang == Lang::Rust { "::" } else { "." };
        if matches!(lang, Lang::Rust | Lang::Python) {
            let mut parts: Vec<&str> = module.split(sep).collect();
            while parts.len() > 1 {
                parts.pop();
                spellings.push(parts.join(sep));
            }
        }
        let mut candidates: Vec<String> = Vec::new();
        for m in &spellings {
            match lang {
                Lang::Python => {
                    let ups = m.chars().take_while(|c| *c == '.').count();
                    let rest = m[ups..].replace('.', "/");
                    let base = if ups > 0 {
                        let mut base = from_dir.clone();
                        for _ in 1..ups {
                            base = base.parent().map(|p| p.to_path_buf()).unwrap_or_default();
                        }
                        base
                    } else {
                        PathBuf::new()
                    };
                    let joined = join_rel(&base, &rest);
                    if !joined.is_empty() {
                        candidates.push(joined);
                    }
                }
                Lang::Rust => {
                    let m2 = m.replace("::", "/");
                    if let Some(rest) = m2.strip_prefix("crate/") {
                        candidates.push(format!("src/{rest}"));
                    } else if let Some(rest) = m2.strip_prefix("super/") {
                        let base = from_dir.parent().unwrap_or(Path::new(""));
                        candidates.push(join_rel(base, rest));
                    } else if let Some(rest) = m2.strip_prefix("self/") {
                        candidates.push(join_rel(&from_dir, rest));
                    }
                    candidates.push(m2.clone());
                    candidates.push(join_rel(&from_dir, &m2));
                }
                Lang::Js | Lang::Ts => {
                    if m.starts_with('.') {
                        candidates.push(join_rel(&from_dir, m));
                    }
                }
                _ => {}
            }
        }
        // a module prefix names a file with some extension (or a package
        // directory): try the common ones for both exact and suffix matches.
        let mut variants: Vec<String> = Vec::new();
        for c in &candidates {
            let c = normalize_rel(c);
            if c.is_empty() {
                continue;
            }
            variants.push(c.clone());
            for ext in ["py", "rs", "ts", "tsx", "js", "jsx", "mjs", "json", "toml", "yaml", "md"] {
                variants.push(format!("{c}.{ext}"));
            }
            for tail in ["__init__.py", "mod.rs", "index.ts", "index.tsx", "index.js"] {
                variants.push(format!("{c}/{tail}"));
            }
        }
        let mut out = Vec::new();
        for c in variants {
            if let Some(i) = self.file_by_path(&c) {
                if !out.contains(&i) {
                    out.push(i);
                }
                continue;
            }
            let tail = format!("/{c}");
            for (i, f) in self.files.iter().enumerate() {
                if f.path.ends_with(&tail) && !out.contains(&i) {
                    out.push(i);
                }
            }
        }
        out
    }

    pub fn stats(&self) -> IndexStats {
        let mut s = IndexStats::default();
        s.files = self.files.len();
        for f in &self.files {
            s.symbols += f.symbols.len();
            s.refs += f.refs.len();
            s.imports += f.imports.len();
            s.bytes += f.size;
        }
        s.names = self.names.len();
        s
    }
}

#[derive(Default, Debug, Clone)]
pub struct IndexStats {
    pub files: usize,
    pub symbols: usize,
    pub refs: usize,
    pub imports: usize,
    pub bytes: u64,
    pub names: usize,
}

fn join_rel(base: &Path, rel: &str) -> String {
    let p = base.join(rel);
    normalize_rel(&p.to_string_lossy())
}

fn normalize_rel(p: &str) -> String {
    let mut parts: Vec<&str> = Vec::new();
    for c in p.split('/') {
        match c {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            other => parts.push(other),
        }
    }
    parts.join("/")
}

// ---------------------------------------------------------------- name table

#[derive(Default)]
struct Names {
    list: Vec<String>,
    map: HashMap<String, u32>,
}

impl Names {
    fn intern(&mut self, s: &str) -> u32 {
        if let Some(id) = self.map.get(s) {
            return *id;
        }
        let id = self.list.len() as u32;
        self.list.push(s.to_string());
        self.map.insert(s.to_string(), id);
        id
    }

    fn from_existing(list: Vec<String>) -> Names {
        let mut n = Names::default();
        for (i, s) in list.into_iter().enumerate() {
            n.map.insert(s.clone(), i as u32);
            n.list.push(s);
        }
        n
    }
}

// ---------------------------------------------------------------- file walk

pub const SKIP_DIRS: &[&str] = &[
    ".git",
    ".hg",
    ".svn",
    "target",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    "env",
    "dist",
    "build",
    ".mypy_cache",
    ".pytest_cache",
    "site-packages",
    ".ruff_cache",
    ".tox",
    ".idea",
    ".cache",
    ".next",
    "vendor",
];

fn should_skip_dir(name: &str) -> bool {
    if SKIP_DIRS.contains(&name) {
        return true;
    }
    // hidden directories (except .github/.gitlab, which carry real docs)
    if name.starts_with('.') && name != ".github" && name != ".gitlab" {
        return true;
    }
    false
}

pub struct WalkOptions {
    pub max_file_bytes: u64,
    pub max_files: usize,
}

impl Default for WalkOptions {
    fn default() -> Self {
        WalkOptions { max_file_bytes: 1_000_000, max_files: 20_000 }
    }
}

/// Every indexable source file under `root`, relative to it, sorted.
pub fn walk_sources(root: &Path, opts: &WalkOptions) -> Vec<String> {
    let mut out = Vec::new();
    walk_dir(root, root, opts, &mut out, 0);
    out.sort();
    out
}

fn walk_dir(root: &Path, dir: &Path, opts: &WalkOptions, out: &mut Vec<String>, depth: usize) {
    if depth > 32 || out.len() >= opts.max_files {
        return;
    }
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    let mut entries: Vec<_> = rd.flatten().collect();
    entries.sort_by_key(|e| e.file_name());
    for e in entries {
        if out.len() >= opts.max_files {
            return;
        }
        let path = e.path();
        let name = e.file_name().to_string_lossy().to_string();
        let Ok(ft) = e.file_type() else { continue };
        if ft.is_dir() {
            if !should_skip_dir(&name) {
                walk_dir(root, &path, opts, out, depth + 1);
            }
        } else if ft.is_file() {
            if Lang::from_path(&name) == Lang::Other {
                continue;
            }
            if let Ok(md) = e.metadata() {
                if md.len() > opts.max_file_bytes {
                    continue;
                }
            }
            if let Ok(rel) = path.strip_prefix(root) {
                out.push(rel.to_string_lossy().replace('\\', "/"));
            }
        }
    }
}

pub fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in bytes {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn mtime_ns(md: &std::fs::Metadata) -> u64 {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        (md.mtime() as u64).wrapping_mul(1_000_000_000).wrapping_add(md.mtime_nsec() as u64)
    }
    #[cfg(not(unix))]
    {
        md.modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0)
    }
}

// ---------------------------------------------------------------- lexer

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Tk {
    Ident,
    Keyword,
    Str,
    Num,
    Punct,
    Comment,
}

#[derive(Clone, Debug)]
struct Tok {
    text: String,
    kind: Tk,
    line: u32,
    col: u32,
}

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_' || b == b'$'
}

fn is_ident_cont(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'$'
}

struct Lexer<'a> {
    src: &'a [u8],
    i: usize,
    line: u32,
    col: u32,
}

impl<'a> Lexer<'a> {
    fn new(src: &'a str) -> Lexer<'a> {
        Lexer { src: src.as_bytes(), i: 0, line: 1, col: 1 }
    }

    fn peek(&self, off: usize) -> u8 {
        *self.src.get(self.i + off).unwrap_or(&0)
    }

    fn bump(&mut self) -> u8 {
        let b = self.src[self.i];
        self.i += 1;
        if b == b'\n' {
            self.line += 1;
            self.col = 1;
        } else {
            self.col += 1;
        }
        b
    }

    fn push(&mut self, out: &mut Vec<Tok>, start: usize, kind: Tk, line: u32, col: u32) {
        let text = String::from_utf8_lossy(&self.src[start..self.i]).to_string();
        out.push(Tok { text, kind, line, col });
    }

    /// Skip a quoted literal starting at the current quote byte. `triple`
    /// allows Python's triple quotes; `raw` disables backslash escapes.
    fn quoted(&mut self, out: &mut Vec<Tok>, quote: u8, triple: bool, raw: bool) {
        let start = self.i;
        let line = self.line;
        let col = self.col;
        let n = if triple { 3 } else { 1 };
        for _ in 0..n {
            self.bump();
        }
        loop {
            if self.i >= self.src.len() {
                break;
            }
            let b = self.peek(0);
            if !raw && b == b'\\' {
                self.bump();
                if self.i < self.src.len() {
                    self.bump();
                }
                continue;
            }
            if triple {
                if b == quote && self.peek(1) == quote && self.peek(2) == quote {
                    self.bump();
                    self.bump();
                    self.bump();
                    break;
                }
            } else if b == quote {
                self.bump();
                break;
            } else if b == b'\n' && !triple {
                // unterminated single-line string: stop at the newline
                break;
            }
            self.bump();
        }
        self.push(out, start, Tk::Str, line, col);
    }

    /// Rust raw string: r"..." / r#"..."# (the `r` is already consumed).
    fn raw_string(&mut self, out: &mut Vec<Tok>, start: usize, line: u32, col: u32) {
        let mut hashes = 0usize;
        while self.peek(0) == b'#' {
            hashes += 1;
            self.bump();
        }
        if self.peek(0) != b'"' {
            self.push(out, start, Tk::Ident, line, col);
            return;
        }
        self.bump();
        loop {
            if self.i >= self.src.len() {
                break;
            }
            if self.peek(0) == b'"' {
                let mut ok = true;
                for h in 0..hashes {
                    if self.peek(1 + h) != b'#' {
                        ok = false;
                        break;
                    }
                }
                self.bump();
                if ok {
                    for _ in 0..hashes {
                        self.bump();
                    }
                    break;
                }
                continue;
            }
            self.bump();
        }
        self.push(out, start, Tk::Str, line, col);
    }

    fn line_comment(&mut self, out: &mut Vec<Tok>, start: usize, line: u32, col: u32) {
        while self.i < self.src.len() && self.peek(0) != b'\n' {
            self.bump();
        }
        self.push(out, start, Tk::Comment, line, col);
    }

    fn block_comment(&mut self, out: &mut Vec<Tok>, start: usize, line: u32, col: u32) {
        self.bump();
        self.bump();
        loop {
            if self.i >= self.src.len() {
                break;
            }
            if self.peek(0) == b'*' && self.peek(1) == b'/' {
                self.bump();
                self.bump();
                break;
            }
            self.bump();
        }
        self.push(out, start, Tk::Comment, line, col);
    }
}

fn keywords(lang: Lang) -> &'static [&'static str] {
    match lang {
        Lang::Python => &[
            "and", "as", "assert", "async", "await", "break", "class", "continue",
            "def", "del", "elif", "else", "except", "False", "finally", "for",
            "from", "global", "if", "import", "in", "is", "lambda", "None",
            "nonlocal", "not", "or", "pass", "raise", "return", "True", "try",
            "while", "with", "yield", "match", "case",
        ],
        Lang::Rust => &[
            "as", "async", "await", "break", "const", "continue", "crate", "dyn",
            "else", "enum", "extern", "false", "fn", "for", "if", "impl", "in",
            "let", "loop", "match", "mod", "move", "mut", "pub", "ref", "return",
            "self", "Self", "static", "struct", "super", "trait", "true", "type",
            "union", "unsafe", "use", "where", "while", "macro_rules",
        ],
        Lang::Js | Lang::Ts => &[
            "async", "await", "break", "case", "catch", "class", "const",
            "continue", "debugger", "default", "delete", "do", "else", "export",
            "extends", "false", "finally", "for", "from", "function", "if",
            "import", "in", "instanceof", "interface", "let", "new", "null",
            "of", "return", "static", "super", "switch", "this", "throw",
            "true", "try", "type", "typeof", "var", "void", "while", "yield",
            "enum", "implements", "private", "protected", "public", "readonly",
            "declare", "namespace", "as", "satisfies", "keyof",
        ],
        _ => &[],
    }
}

fn lex(src: &str, lang: Lang) -> Vec<Tok> {
    let mut lx = Lexer::new(src);
    let mut out: Vec<Tok> = Vec::new();
    let kws = keywords(lang);
    let c_like = matches!(lang, Lang::Rust | Lang::Js | Lang::Ts | Lang::Json);
    while lx.i < lx.src.len() {
        let b = lx.peek(0);
        if b == b'\n' || b == b' ' || b == b'\t' || b == b'\r' {
            lx.bump();
            continue;
        }
        let line = lx.line;
        let col = lx.col;
        let start = lx.i;
        // comments
        if b == b'#' && matches!(lang, Lang::Python | Lang::Toml | Lang::Yaml) {
            lx.line_comment(&mut out, start, line, col);
            continue;
        }
        if c_like && b == b'/' && lx.peek(1) == b'/' {
            lx.line_comment(&mut out, start, line, col);
            continue;
        }
        if c_like && b == b'/' && lx.peek(1) == b'*' {
            lx.block_comment(&mut out, start, line, col);
            continue;
        }
        // rust raw strings: r"..." / r#"..."#
        if lang == Lang::Rust && b == b'r' && (lx.peek(1) == b'"' || lx.peek(1) == b'#') {
            lx.bump();
            lx.raw_string(&mut out, start, line, col);
            continue;
        }
        // a Rust lifetime ('a, 'static, '_) is not a char literal: lex the
        // quote as punctuation and let the identifier branch take the name.
        if lang == Lang::Rust && b == b'\'' && is_ident_start(lx.peek(1)) && lx.peek(2) != b'\'' {
            lx.bump();
            out.push(Tok { text: "'".into(), kind: Tk::Punct, line, col });
            continue;
        }
        // strings
        if b == b'"' || b == b'\'' || (b == b'`' && matches!(lang, Lang::Js | Lang::Ts)) {
            let triple = lang == Lang::Python
                && lx.peek(1) == b
                && lx.peek(2) == b;
            lx.quoted(&mut out, b, triple, false);
            continue;
        }
        // identifiers
        if is_ident_start(b) {
            lx.bump();
            while lx.i < lx.src.len() && is_ident_cont(lx.peek(0)) {
                lx.bump();
            }
            let text = String::from_utf8_lossy(&lx.src[start..lx.i]).to_string();
            let kind = if kws.contains(&text.as_str()) { Tk::Keyword } else { Tk::Ident };
            out.push(Tok { text, kind, line, col });
            continue;
        }
        // numbers
        if b.is_ascii_digit() {
            lx.bump();
            while lx.i < lx.src.len()
                && (lx.peek(0).is_ascii_alphanumeric() || lx.peek(0) == b'.' || lx.peek(0) == b'_')
            {
                lx.bump();
            }
            lx.push(&mut out, start, Tk::Num, line, col);
            continue;
        }
        // punctuation, one byte at a time (ASCII operators)
        lx.bump();
        lx.push(&mut out, start, Tk::Punct, line, col);
    }
    out
}

// ---------------------------------------------------------------- parsing

/// One parsed file, in index-local form (names already interned).
#[derive(Default)]
struct Parsed {
    symbols: Vec<Symbol>,
    refs: Vec<Ref>,
    imports: Vec<Import>,
    lines: u32,
}

fn group_lines(toks: &[Tok]) -> Vec<(u32, Vec<usize>)> {
    let mut out: Vec<(u32, Vec<usize>)> = Vec::new();
    for (i, t) in toks.iter().enumerate() {
        if t.kind == Tk::Comment {
            continue;
        }
        match out.last_mut() {
            Some((line, v)) if *line == t.line => v.push(i),
            _ => out.push((t.line, vec![i])),
        }
    }
    out
}

fn sig_of(toks: &[Tok], ids: &[usize], max: usize) -> String {
    let mut s = String::new();
    for &i in ids {
        let t = &toks[i];
        if t.kind == Tk::Comment {
            continue;
        }
        if !s.is_empty() {
            s.push(' ');
        }
        s.push_str(&t.text);
        if s.len() >= max {
            s.truncate(max);
            s.push_str("...");
            break;
        }
    }
    s
}

/// Only a definition that opens a scope can own a reference. A variable
/// assigned on the same line as a call (`z = head(x)`) is a definition, not
/// the caller: attributing the call to it made every such call site wrong.
fn is_scope(kind: SymKind) -> bool {
    matches!(
        kind,
        SymKind::Function
            | SymKind::Method
            | SymKind::Class
            | SymKind::Struct
            | SymKind::Enum
            | SymKind::Trait
            | SymKind::Impl
            | SymKind::Module
            | SymKind::Interface
            | SymKind::Macro
    )
}

fn assign_owners(refs: &mut [Ref], symbols: &[Symbol]) {
    for r in refs.iter_mut() {
        let mut best: Option<(u32, u32)> = None; // (span, idx)
        for (i, s) in symbols.iter().enumerate() {
            if !is_scope(s.kind) {
                continue;
            }
            if s.line <= r.line && r.line <= s.end_line.max(s.line) {
                let span = s.end_line.max(s.line) - s.line;
                if best.map(|b| span < b.0).unwrap_or(true) {
                    best = Some((span, i as u32));
                }
            }
        }
        r.owner = best.map(|b| b.1).unwrap_or(u32::MAX);
    }
}

fn is_stop(lang: Lang, name: &str) -> bool {
    match lang {
        Lang::Python => matches!(name, "self" | "cls" | "super" | "__name__" | "__init__"),
        Lang::Rust => matches!(name, "self" | "Self" | "std" | "core" | "alloc"),
        Lang::Js | Lang::Ts => matches!(name, "this" | "super" | "console" | "window" | "document"),
        _ => false,
    }
}

fn parse_source(_path: &str, src: &str, lang: Lang, names: &mut Names) -> Parsed {
    let mut p = Parsed { lines: src.lines().count() as u32, ..Default::default() };
    match lang {
        Lang::Python => parse_python(src, names, &mut p),
        Lang::Rust => parse_clike(src, Lang::Rust, names, &mut p),
        Lang::Js | Lang::Ts => parse_clike(src, lang, names, &mut p),
        Lang::Json => parse_json(src, names, &mut p),
        Lang::Toml => parse_keylines(src, Lang::Toml, names, &mut p),
        Lang::Yaml => parse_keylines(src, Lang::Yaml, names, &mut p),
        Lang::Markdown => parse_markdown(src, names, &mut p),
        Lang::Other => {}
    }
    p.symbols.retain(|s| s.name != u32::MAX);
    p
}

fn unquote(s: &str) -> String {
    let t = s.trim();
    let t = t.strip_prefix('"').or_else(|| t.strip_prefix('\'')).unwrap_or(t);
    let t = t.strip_suffix('"').or_else(|| t.strip_suffix('\'')).unwrap_or(t);
    t.to_string()
}

// ---- python ---------------------------------------------------------------

fn parse_python(src: &str, names: &mut Names, p: &mut Parsed) {
    let toks = lex(src, Lang::Python);
    let lines = group_lines(&toks);
    // (indent, symbol index) for the open definition blocks
    let mut stack: Vec<(u32, usize)> = Vec::new();
    let mut marks: HashMap<(u32, u32), RefKind> = HashMap::new();
    // The last line that carried a token: a block ends there, not on the
    // blank line before the next statement.
    let mut last_code: u32 = 0;

    for (line, ids) in &lines {
        let line = *line;
        let indent = toks[ids[0]].col.saturating_sub(1);
        while let Some((ind, _)) = stack.last() {
            if *ind >= indent {
                if let Some((_, idx)) = stack.pop() {
                    p.symbols[idx].end_line =
                        last_code.max(p.symbols[idx].line);
                }
            } else {
                break;
            }
        }
        let text: Vec<&str> = ids.iter().map(|&i| toks[i].text.as_str()).collect();
        let first = text.first().copied().unwrap_or("");
        let mut k = 0usize;
        if first == "async" {
            k = 1;
        }
        if k < text.len() && (text[k] == "def" || text[k] == "class") {
            let is_class = text[k] == "class";
            if let Some(name) = text.get(k + 1) {
                let container = stack.last().map(|(_, i)| p.symbols[*i].name).unwrap_or(u32::MAX);
                let kind = if is_class {
                    SymKind::Class
                } else if container != u32::MAX {
                    SymKind::Method
                } else {
                    SymKind::Function
                };
                let idx = p.symbols.len();
                p.symbols.push(Symbol {
                    name: names.intern(name),
                    kind,
                    line,
                    end_line: line,
                    col: toks[ids[k + 1]].col,
                    container,
                    sig: sig_of(&toks, ids, 100),
                });
                marks.insert((line, toks[ids[k + 1]].col), RefKind::Def);
                stack.push((indent, idx));
            }
        } else if first == "import" || first == "from" {
            if first == "from" {
                // `from .pkg.mod import a, b as c`: module is the dotted
                // prefix, the names after `import` are the imported names.
                let mut module = String::new();
                let mut imp_names: Vec<u32> = Vec::new();
                let mut in_names = false;
                for &i in ids {
                    let t = &toks[i];
                    if t.text == "import" {
                        in_names = true;
                        continue;
                    }
                    if t.text == "as" {
                        continue;
                    }
                    if in_names {
                        if t.kind == Tk::Ident {
                            marks.insert((t.line, t.col), RefKind::Import);
                            let id = names.intern(&t.text);
                            if !imp_names.contains(&id) {
                                imp_names.push(id);
                            }
                        }
                    } else if t.kind == Tk::Ident || t.text == "." {
                        module.push_str(&t.text);
                    }
                }
                if !module.is_empty() {
                    p.imports.push(Import { module, line, names: imp_names });
                }
            } else {
                // `import a.b as c, d`: one import record per dotted group.
                let mut group: Vec<usize> = Vec::new();
                let mut groups: Vec<Vec<usize>> = Vec::new();
                for &i in ids {
                    if toks[i].text == "," {
                        if !group.is_empty() { groups.push(std::mem::take(&mut group)); }
                    } else {
                        group.push(i);
                    }
                }
                if !group.is_empty() { groups.push(group); }
                for g in groups {
                    let mut module = String::new();
                    let mut alias: Option<u32> = None;
                    let mut after_as = false;
                    for &i in &g {
                        let t = &toks[i];
                        if t.text == "as" { after_as = true; continue; }
                        if t.kind != Tk::Ident && t.text != "." { continue; }
                        marks.insert((t.line, t.col), RefKind::Import);
                        if after_as {
                            alias = Some(names.intern(&t.text));
                        } else {
                            module.push_str(&t.text);
                        }
                    }
                    let last = module.rsplit('.').next().unwrap_or(&module).to_string();
                    let name = alias.unwrap_or_else(|| names.intern(&last));
                    if !module.is_empty() {
                        p.imports.push(Import { module, line, names: vec![name] });
                    }
                }
            }
        } else if text.len() >= 2 && toks[ids[0]].kind == Tk::Ident {
            // module/class level assignment: NAME = ...
            if text[1] == "=" {
                let container = stack.last().map(|(_, i)| p.symbols[*i].name).unwrap_or(u32::MAX);
                let upper = text[0].chars().all(|c| !c.is_ascii_lowercase());
                p.symbols.push(Symbol {
                    name: names.intern(text[0]),
                    kind: if upper { SymKind::Const } else { SymKind::Variable },
                    line,
                    end_line: line,
                    col: toks[ids[0]].col,
                    container,
                    sig: sig_of(&toks, ids, 80),
                });
                marks.insert((line, toks[ids[0]].col), RefKind::Def);
            }
        }
        last_code = line;
    }
    while let Some((_, idx)) = stack.pop() {
        p.symbols[idx].end_line = last_code.max(p.symbols[idx].line);
    }

    // every identifier occurrence becomes exactly one ref
    for (i, t) in toks.iter().enumerate() {
        if t.kind != Tk::Ident || is_stop(Lang::Python, &t.text) {
            continue;
        }
        let kind = marks.get(&(t.line, t.col)).copied().unwrap_or_else(|| {
            if toks.get(i + 1).map(|n| n.text == "(").unwrap_or(false) {
                RefKind::Call
            } else {
                RefKind::Use
            }
        });
        p.refs.push(Ref { name: names.intern(&t.text), kind, line: t.line, col: t.col, owner: u32::MAX });
    }
    // an f-string is one string token to the lexer but code to Python:
    // index the identifiers inside its {...} expressions as well.
    let fstrings: Vec<(u32, u32, String)> = toks
        .iter()
        .filter(|t| t.kind == Tk::Str && is_fstring(&t.text))
        .map(|t| (t.line, t.col, t.text.clone()))
        .collect();
    for (line, col, text) in fstrings {
        for (ident, off) in fstring_idents(&text) {
            if is_stop(Lang::Python, &ident) {
                continue;
            }
            p.refs.push(Ref {
                name: names.intern(&ident),
                kind: RefKind::Use,
                line,
                col: col + off as u32,
                owner: u32::MAX,
            });
        }
    }
    assign_owners(&mut p.refs, &p.symbols);
}

fn is_fstring(text: &str) -> bool {
    let mut chars = text.chars();
    let mut prev = '\0';
    for c in chars.by_ref() {
        match c {
            'f' | 'F' if prev == '\0' => return true,
            'r' | 'R' | 'b' | 'B' | 'u' | 'U' if prev == '\0' => {
                prev = c;
                continue;
            }
            _ => return false,
        }
    }
    false
}

/// Identifiers inside the `{...}` expressions of an f-string, with the byte
/// offset of each from the start of the token text.
fn fstring_idents(text: &str) -> Vec<(String, usize)> {
    let b = text.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    let mut depth = 0usize;
    while i < b.len() {
        if b[i] == b'{' {
            if i + 1 < b.len() && b[i + 1] == b'{' {
                i += 2;
                continue;
            }
            depth += 1;
            i += 1;
            continue;
        }
        if b[i] == b'}' && depth > 0 {
            depth -= 1;
            i += 1;
            continue;
        }
        if depth > 0 && is_ident_start(b[i]) {
            let start = i;
            i += 1;
            while i < b.len() && is_ident_cont(b[i]) {
                i += 1;
            }
            let word = String::from_utf8_lossy(&b[start..i]).to_string();
            out.push((word, start));
            continue;
        }
        i += 1;
    }
    out
}

// ---- rust / js / ts -------------------------------------------------------

fn parse_clike(src: &str, lang: Lang, names: &mut Names, p: &mut Parsed) {
    let toks = lex(src, lang);
    let mut marks: HashMap<(u32, u32), RefKind> = HashMap::new();
    let mut stack: Vec<(usize, usize)> = Vec::new(); // (brace depth at def, symbol)
    let mut depth: usize = 0usize;
    let mut i = 0usize;
    while i < toks.len() {
        let t = &toks[i];
        if t.kind == Tk::Comment {
            i += 1;
            continue;
        }
        if t.text == "{" {
            depth += 1;
            i += 1;
            continue;
        }
        if t.text == "}" {
            depth = depth.saturating_sub(1);
            while let Some((d, idx)) = stack.last().copied() {
                if d >= depth {
                    stack.pop();
                    p.symbols[idx].end_line = p.symbols[idx].end_line.max(t.line);
                } else {
                    break;
                }
            }
            i += 1;
            continue;
        }
        if t.text == ";" {
            // a forward declaration (fn f(); type X; mod m;) closes here
            if let Some((d, idx)) = stack.last().copied() {
                if d >= depth && p.symbols[idx].end_line <= p.symbols[idx].line {
                    stack.pop();
                    p.symbols[idx].end_line = t.line;
                }
            }
            i += 1;
            continue;
        }
        let kw = if t.kind == Tk::Keyword { t.text.as_str() } else { "" };
        let is_def_kw = match lang {
            Lang::Rust => matches!(kw, "fn" | "struct" | "enum" | "trait" | "union" | "mod" | "type" | "const" | "static" | "macro_rules"),
            _ => matches!(kw, "function" | "class" | "interface" | "type" | "const" | "let" | "var" | "enum" | "namespace"),
        };
        if is_def_kw {
            // name token: next identifier (for `type X`, `const X`, macro_rules X)
            let mut j = i + 1;
            while j < toks.len() && (toks[j].kind == Tk::Comment) {
                j += 1;
            }
            if j < toks.len() && toks[j].kind == Tk::Ident {
                let name = toks[j].text.clone();
                let is_type_def = matches!(kw, "struct" | "enum" | "trait" | "union" | "type" | "class" | "interface" | "mod" | "namespace");
                let kind = match kw {
                    "fn" => {
                        if stack.iter().any(|(_, idx)| matches!(p.symbols[*idx].kind, SymKind::Impl | SymKind::Trait | SymKind::Class | SymKind::Interface)) {
                            SymKind::Method
                        } else {
                            SymKind::Function
                        }
                    }
                    "struct" => SymKind::Struct,
                    "enum" => SymKind::Enum,
                    "trait" => SymKind::Trait,
                    "union" => SymKind::Struct,
                    "mod" | "namespace" => SymKind::Module,
                    "type" => SymKind::Type,
                    "const" | "static" => SymKind::Const,
                    "macro_rules" => SymKind::Macro,
                    "function" => SymKind::Function,
                    "class" => SymKind::Class,
                    "interface" => SymKind::Interface,
                    _ => {
                        if is_type_def { SymKind::Type } else { SymKind::Variable }
                    }
                };
                let container = stack.last().map(|(_, idx)| p.symbols[*idx].name).unwrap_or(u32::MAX);
                let idx = p.symbols.len();
                // signature: tokens to the end of the line / block opener
                let mut end = j;
                while end < toks.len() && toks[end].text != "{" && toks[end].text != ";" && toks[end].line == toks[j].line {
                    end += 1;
                }
                let ids: Vec<usize> = (i..end.max(j + 1)).collect();
                p.symbols.push(Symbol {
                    name: names.intern(&name),
                    kind,
                    line: toks[j].line,
                    end_line: toks[j].line,
                    col: toks[j].col,
                    container,
                    sig: sig_of(&toks, &ids, 100),
                });
                marks.insert((toks[j].line, toks[j].col), RefKind::Def);
                stack.push((depth, idx));
                i = j + 1;
                continue;
            }
        }
        if lang == Lang::Rust && kw == "impl" {
            let mut j = i + 1;
            let mut text = String::from("impl");
            let mut last_ident: Option<(String, u32, u32)> = None;
            while j < toks.len() && toks[j].text != "{" && toks[j].line <= t.line + 2 {
                if toks[j].kind == Tk::Ident {
                    last_ident = Some((toks[j].text.clone(), toks[j].line, toks[j].col));
                }
                text.push(' ');
                text.push_str(&toks[j].text);
                j += 1;
            }
            let name = match &last_ident {
                Some((n, _, _)) => n.clone(),
                None => text.clone(),
            };
            if let Some((_, l, c)) = &last_ident {
                marks.insert((*l, *c), RefKind::Def);
            }
            let idx = p.symbols.len();
            p.symbols.push(Symbol {
                name: names.intern(&name),
                kind: SymKind::Impl,
                line: t.line,
                end_line: t.line,
                col: t.col,
                container: stack.last().map(|(_, x)| p.symbols[*x].name).unwrap_or(u32::MAX),
                sig: text.chars().take(100).collect(),
            });
            stack.push((depth, idx));
            i = j;
            continue;
        }
        if (lang == Lang::Rust && kw == "use") || (matches!(lang, Lang::Js | Lang::Ts) && kw == "import") {
            let mut j = i + 1;
            let mut segs: Vec<String> = Vec::new();
            let mut module = String::new();
            let mut imp_names: Vec<u32> = Vec::new();
            while j < toks.len() && toks[j].text != ";" {
                let tj = &toks[j];
                if tj.kind == Tk::Ident {
                    marks.insert((tj.line, tj.col), RefKind::Import);
                    imp_names.push(names.intern(&tj.text));
                    segs.push(tj.text.clone());
                } else if tj.kind == Tk::Str {
                    module = unquote(&tj.text);
                }
                j += 1;
            }
            if module.is_empty() {
                module = segs.join("::");
            }
            if !module.is_empty() {
                p.imports.push(Import { module, line: t.line, names: imp_names });
            }
            i = j;
            continue;
        }
        // js: class methods at class body depth
        if matches!(lang, Lang::Js | Lang::Ts) && t.kind == Tk::Ident {
            if let Some((d, cidx)) = stack.last().copied() {
                if matches!(p.symbols[cidx].kind, SymKind::Class | SymKind::Interface)
                    && d + 1 == depth
                    && toks.get(i + 1).map(|n| n.text == "(").unwrap_or(false)
                {
                    let idx = p.symbols.len();
                    let container = p.symbols[cidx].name;
                    p.symbols.push(Symbol {
                        name: names.intern(&t.text),
                        kind: SymKind::Method,
                        line: t.line,
                        end_line: t.line,
                        col: t.col,
                        container,
                        sig: String::new(),
                    });
                    marks.insert((t.line, t.col), RefKind::Def);
                    stack.push((depth, idx));
                }
            }
        }
        i += 1;
    }
    // close anything still open at EOF
    for (_, idx) in stack.drain(..) {
        p.symbols[idx].end_line = p.lines;
    }
    for (i, t) in toks.iter().enumerate() {
        if t.kind != Tk::Ident || is_stop(lang, &t.text) {
            continue;
        }
        let kind = marks.get(&(t.line, t.col)).copied().unwrap_or_else(|| {
            let next_call = toks.get(i + 1).map(|n| n.text == "(").unwrap_or(false)
                || (lang == Lang::Rust
                    && toks.get(i + 1).map(|n| n.text == "!").unwrap_or(false)
                    && toks.get(i + 2).map(|n| n.text == "(" || n.text == "[" || n.text == "{").unwrap_or(false));
            if next_call { RefKind::Call } else { RefKind::Use }
        });
        p.refs.push(Ref { name: names.intern(&t.text), kind, line: t.line, col: t.col, owner: u32::MAX });
    }
    assign_owners(&mut p.refs, &p.symbols);
}

// ---- config / prose formats ----------------------------------------------

fn parse_json(src: &str, names: &mut Names, p: &mut Parsed) {
    let toks = lex(src, Lang::Json);
    let mut depth = 0usize;
    let mut stack: Vec<(usize, u32)> = Vec::new(); // (depth, key name)
    let mut i = 0usize;
    while i < toks.len() {
        let t = &toks[i];
        match t.text.as_str() {
            "{" | "[" => {
                depth += 1;
                i += 1;
            }
            "}" | "]" => {
                depth = depth.saturating_sub(1);
                while let Some((d, _)) = stack.last() {
                    if *d >= depth {
                        stack.pop();
                    } else {
                        break;
                    }
                }
                i += 1;
            }
            _ => {
                if t.kind == Tk::Str && toks.get(i + 1).map(|n| n.text == ":").unwrap_or(false) {
                    let key = unquote(&t.text);
                    let name = names.intern(&key);
                    let container = stack.last().map(|x| x.1).unwrap_or(u32::MAX);
                    p.symbols.push(Symbol {
                        name,
                        kind: SymKind::Key,
                        line: t.line,
                        end_line: t.line,
                        col: t.col,
                        container,
                        sig: String::new(),
                    });
                    p.refs.push(Ref { name, kind: RefKind::Def, line: t.line, col: t.col, owner: u32::MAX });
                    while let Some((d, _)) = stack.last() {
                        if *d >= depth {
                            stack.pop();
                        } else {
                            break;
                        }
                    }
                    stack.push((depth, name));
                } else if t.kind == Tk::Str {
                    let v = unquote(&t.text);
                    let v: String = v.chars().take(80).collect();
                    if !v.is_empty() {
                        p.refs.push(Ref {
                            name: names.intern(&v),
                            kind: RefKind::Use,
                            line: t.line,
                            col: t.col,
                            owner: u32::MAX,
                        });
                    }
                }
                i += 1;
            }
        }
    }
}

fn parse_keylines(src: &str, lang: Lang, names: &mut Names, p: &mut Parsed) {
    if lang == Lang::Toml {
        let toks = lex(src, Lang::Toml);
        let lines = group_lines(&toks);
        let mut section = u32::MAX;
        for (line, ids) in &lines {
            let first = &toks[ids[0]];
            if first.text == "[" {
                let mut end = ids.len();
                for (n, &i) in ids.iter().enumerate() {
                    if toks[i].text == "]" {
                        end = n;
                        break;
                    }
                }
                let section_name: String = ids[1..end].iter().map(|&i| toks[i].text.as_str()).collect::<Vec<_>>().join("");
                section = names.intern(&section_name);
                p.symbols.push(Symbol {
                    name: section,
                    kind: SymKind::Module,
                    line: *line,
                    end_line: *line,
                    col: first.col,
                    container: u32::MAX,
                    sig: format!("[{section_name}]"),
                });
                p.refs.push(Ref { name: section, kind: RefKind::Def, line: *line, col: first.col, owner: u32::MAX });
                continue;
            }
            if ids.len() >= 2 && toks[ids[1]].text == "=" {
                let key = toks[ids[0]].text.clone();
                let name = names.intern(&key);
                p.symbols.push(Symbol {
                    name,
                    kind: SymKind::Key,
                    line: *line,
                    end_line: *line,
                    col: first.col,
                    container: section,
                    sig: key.clone(),
                });
                p.refs.push(Ref { name, kind: RefKind::Def, line: *line, col: first.col, owner: u32::MAX });
                for &i in &ids[2..] {
                    if toks[i].kind == Tk::Str {
                        let v: String = unquote(&toks[i].text).chars().take(80).collect();
                        if !v.is_empty() {
                            p.refs.push(Ref { name: names.intern(&v), kind: RefKind::Use, line: toks[i].line, col: toks[i].col, owner: u32::MAX });
                        }
                    }
                }
            }
        }
        assign_owners(&mut p.refs, &p.symbols);
        return;
    }
    // YAML: indentation stack of keys, `-` list markers
    let mut stack: Vec<(usize, u32)> = Vec::new();
    for (n, raw) in src.lines().enumerate() {
        let line = n as u32 + 1;
        let no_comment = strip_yaml_comment(raw);
        let trimmed = no_comment.trim();
        if trimmed.is_empty() || trimmed == "---" || trimmed == "..." {
            continue;
        }
        let indent = no_comment.len() - no_comment.trim_start().len();
        let body = trimmed.strip_prefix("- ").unwrap_or(trimmed);
        let body_off = no_comment.len() - body.len();
        while let Some((ind, _)) = stack.last() {
            if *ind >= indent {
                stack.pop();
            } else {
                break;
            }
        }
        if let Some(colon) = key_colon(body) {
            let key = body[..colon].trim().trim_matches('"').trim_matches('\'');
            if key.is_empty() {
                continue;
            }
            let name = names.intern(key);
            let container = stack.last().map(|x| x.1).unwrap_or(u32::MAX);
            p.symbols.push(Symbol {
                name,
                kind: SymKind::Key,
                line,
                end_line: line,
                col: body_off as u32 + 1,
                container,
                sig: key.chars().take(80).collect(),
            });
            p.refs.push(Ref { name, kind: RefKind::Def, line, col: body_off as u32 + 1, owner: u32::MAX });
            stack.push((indent, name));
            let value = body[colon + 1..].trim();
            if !value.is_empty() && !value.starts_with('|') && !value.starts_with('>') {
                let v: String = value.trim_matches('"').trim_matches('\'').chars().take(80).collect();
                if !v.is_empty() {
                    p.refs.push(Ref { name: names.intern(&v), kind: RefKind::Use, line, col: body_off as u32 + colon as u32 + 2, owner: u32::MAX });
                }
            }
        }
    }
    assign_owners(&mut p.refs, &p.symbols);
}

fn strip_yaml_comment(line: &str) -> &str {
    let b = line.as_bytes();
    let mut q: u8 = 0;
    for i in 0..b.len() {
        let c = b[i];
        if q != 0 {
            if c == q {
                q = 0;
            }
        } else if c == b'"' || c == b'\'' {
            q = c;
        } else if c == b'#' && (i == 0 || b[i - 1] == b' ') {
            return &line[..i];
        }
    }
    line
}

fn key_colon(body: &str) -> Option<usize> {
    let b = body.as_bytes();
    let mut q: u8 = 0;
    for i in 0..b.len() {
        let c = b[i];
        if q != 0 {
            if c == q {
                q = 0;
            }
        } else if c == b'"' || c == b'\'' {
            q = c;
        } else if c == b':' && (i + 1 == b.len() || b[i + 1] == b' ') {
            return Some(i);
        }
    }
    None
}

fn parse_markdown(src: &str, names: &mut Names, p: &mut Parsed) {
    let mut stack: Vec<(usize, u32)> = Vec::new();
    let mut in_fence = false;
    for (n, raw) in src.lines().enumerate() {
        let line = n as u32 + 1;
        let t = raw.trim_start();
        if t.starts_with("```") || t.starts_with("~~~") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence {
            continue;
        }
        if t.starts_with('#') {
            let level = t.chars().take_while(|c| *c == '#').count();
            if level <= 6 && t.chars().nth(level).map(|c| c == ' ').unwrap_or(false) {
                let title = t[level..].trim();
                while let Some((l, _)) = stack.last() {
                    if *l >= level {
                        stack.pop();
                    } else {
                        break;
                    }
                }
                let name = names.intern(title);
                p.symbols.push(Symbol {
                    name,
                    kind: SymKind::Heading,
                    line,
                    end_line: line,
                    col: level as u32 + 1,
                    container: stack.last().map(|x| x.1).unwrap_or(u32::MAX),
                    sig: format!("{} {}", "#".repeat(level), title),
                });
                p.refs.push(Ref { name, kind: RefKind::Def, line, col: level as u32 + 1, owner: u32::MAX });
                stack.push((level, name));
            }
        }
        // inline code spans are the identifiers a document cites
        let mut rest = raw;
        while let Some(a) = rest.find('`') {
            let after = &rest[a + 1..];
            let Some(b) = after.find('`') else { break };
            let span = &after[..b];
            if !span.is_empty() && span.len() <= 80 && !span.contains('\n') {
                p.refs.push(Ref {
                    name: names.intern(span),
                    kind: RefKind::Use,
                    line,
                    col: (a + 2) as u32,
                    owner: u32::MAX,
                });
            }
            rest = &after[b + 1..];
        }
    }
    assign_owners(&mut p.refs, &p.symbols);
}

// ---------------------------------------------------------------- storage

const MAGIC: &[u8; 4] = b"RBCI";
/// On-disk layout version.
const FORMAT: u32 = 2;
/// Parsing/extraction version. An index built by a different parser is
/// rejected on load: incremental reuse is keyed on file content, so a
/// parser change would otherwise keep stale symbol/owner data for every
/// file that did not change. Bump it whenever the extraction changes.
pub const PARSER_VERSION: u32 = 1;

struct W {
    buf: Vec<u8>,
}

impl W {
    fn new() -> W {
        W { buf: Vec::new() }
    }
    fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }
    fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn varint(&mut self, mut v: u64) {
        loop {
            let b = (v & 0x7f) as u8;
            v >>= 7;
            if v == 0 {
                self.buf.push(b);
                break;
            }
            self.buf.push(b | 0x80);
        }
    }
    fn str(&mut self, s: &str) {
        self.varint(s.len() as u64);
        self.buf.extend_from_slice(s.as_bytes());
    }
}

struct R<'a> {
    buf: &'a [u8],
    i: usize,
}

impl<'a> R<'a> {
    fn new(buf: &'a [u8]) -> R<'a> {
        R { buf, i: 0 }
    }
    fn u8(&mut self) -> Result<u8, String> {
        let v = *self.buf.get(self.i).ok_or("truncated index")?;
        self.i += 1;
        Ok(v)
    }
    fn u32(&mut self) -> Result<u32, String> {
        if self.i + 4 > self.buf.len() {
            return Err("truncated index".into());
        }
        let v = u32::from_le_bytes(self.buf[self.i..self.i + 4].try_into().unwrap());
        self.i += 4;
        Ok(v)
    }
    fn u64(&mut self) -> Result<u64, String> {
        if self.i + 8 > self.buf.len() {
            return Err("truncated index".into());
        }
        let v = u64::from_le_bytes(self.buf[self.i..self.i + 8].try_into().unwrap());
        self.i += 8;
        Ok(v)
    }
    fn varint(&mut self) -> Result<u64, String> {
        let mut v = 0u64;
        let mut shift = 0;
        loop {
            let b = self.u8()?;
            v |= ((b & 0x7f) as u64) << shift;
            if b & 0x80 == 0 {
                return Ok(v);
            }
            shift += 7;
            if shift > 63 {
                return Err("bad varint".into());
            }
        }
    }
    fn str(&mut self) -> Result<String, String> {
        let n = self.varint()? as usize;
        if self.i + n > self.buf.len() {
            return Err("truncated string".into());
        }
        let s = String::from_utf8_lossy(&self.buf[self.i..self.i + n]).to_string();
        self.i += n;
        Ok(s)
    }
}

impl CodeIndex {
    pub fn encode(&self) -> Vec<u8> {
        let mut w = W::new();
        w.buf.extend_from_slice(MAGIC);
        w.u32(FORMAT);
        w.str(&self.root);
        w.u32(self.parser);
        w.u64(self.built_ms);
        w.varint(self.names.len() as u64);
        for n in &self.names {
            w.str(n);
        }
        w.varint(self.files.len() as u64);
        for f in &self.files {
            w.str(&f.path);
            w.u8(f.lang.id());
            w.u64(f.mtime);
            w.u64(f.size);
            w.u64(f.hash);
            w.varint(f.lines as u64);
            w.varint(f.symbols.len() as u64);
            for s in &f.symbols {
                w.varint(s.name as u64);
                w.u8(s.kind.id());
                w.varint(s.line as u64);
                w.varint(s.end_line as u64);
                w.varint(s.col as u64);
                w.varint(if s.container == u32::MAX { 0 } else { s.container as u64 + 1 });
                w.str(&s.sig);
            }
            w.varint(f.refs.len() as u64);
            for r in &f.refs {
                w.varint(r.name as u64);
                w.u8(r.kind.id());
                w.varint(r.line as u64);
                w.varint(r.col as u64);
                w.varint(if r.owner == u32::MAX { 0 } else { r.owner as u64 + 1 });
            }
            w.varint(f.imports.len() as u64);
            for im in &f.imports {
                w.str(&im.module);
                w.varint(im.line as u64);
                w.varint(im.names.len() as u64);
                for n in &im.names {
                    w.varint(*n as u64);
                }
            }
        }
        w.buf
    }

    pub fn decode(buf: &[u8]) -> Result<CodeIndex, String> {
        let mut r = R::new(buf);
        if buf.len() < 4 || &buf[..4] != MAGIC {
            return Err("not a code index".into());
        }
        r.i = 4;
        let fmt = r.u32()?;
        if fmt != FORMAT {
            return Err(format!("code index format {fmt} != {FORMAT}"));
        }
        let root = r.str()?;
        let parser = r.u32()?;
        if parser != PARSER_VERSION {
            return Err(format!("code index parser {parser} != {PARSER_VERSION}"));
        }
        let built_ms = r.u64()?;
        let nnames = r.varint()? as usize;
        let mut names = Vec::with_capacity(nnames);
        for _ in 0..nnames {
            names.push(r.str()?);
        }
        let nfiles = r.varint()? as usize;
        let mut files = Vec::with_capacity(nfiles);
        for _ in 0..nfiles {
            let path = r.str()?;
            let lang = Lang::from_id(r.u8()?);
            let mtime = r.u64()?;
            let size = r.u64()?;
            let hash = r.u64()?;
            let lines = r.varint()? as u32;
            let nsym = r.varint()? as usize;
            let mut symbols = Vec::with_capacity(nsym);
            for _ in 0..nsym {
                let name = r.varint()? as u32;
                let kind = SymKind::from_id(r.u8()?);
                let line = r.varint()? as u32;
                let end_line = r.varint()? as u32;
                let col = r.varint()? as u32;
                let c = r.varint()?;
                let container = if c == 0 { u32::MAX } else { (c - 1) as u32 };
                let sig = r.str()?;
                symbols.push(Symbol { name, kind, line, end_line, col, container, sig });
            }
            let nrefs = r.varint()? as usize;
            let mut refs = Vec::with_capacity(nrefs);
            for _ in 0..nrefs {
                let name = r.varint()? as u32;
                let kind = RefKind::from_id(r.u8()?);
                let line = r.varint()? as u32;
                let col = r.varint()? as u32;
                let o = r.varint()?;
                let owner = if o == 0 { u32::MAX } else { (o - 1) as u32 };
                refs.push(Ref { name, kind, line, col, owner });
            }
            let nimp = r.varint()? as usize;
            let mut imports = Vec::with_capacity(nimp);
            for _ in 0..nimp {
                let module = r.str()?;
                let line = r.varint()? as u32;
                let nn = r.varint()? as usize;
                let mut ins = Vec::with_capacity(nn);
                for _ in 0..nn {
                    ins.push(r.varint()? as u32);
                }
                imports.push(Import { module, line, names: ins });
            }
            files.push(FileIndex { path, lang, mtime, size, hash, lines, symbols, refs, imports });
        }
        Ok(CodeIndex { root, parser, built_ms, names, files })
    }

    pub fn save(&self, path: &Path) -> Result<u64, String> {
        let bytes = self.encode();
        if let Some(dir) = path.parent() {
            if !dir.as_os_str().is_empty() {
                std::fs::create_dir_all(dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
            }
        }
        let tmp = path.with_extension("tmp");
        std::fs::write(&tmp, &bytes).map_err(|e| format!("write {}: {e}", tmp.display()))?;
        std::fs::rename(&tmp, path).map_err(|e| format!("rename {}: {e}", path.display()))?;
        Ok(bytes.len() as u64)
    }

    pub fn load(path: &Path) -> Result<CodeIndex, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        CodeIndex::decode(&bytes)
    }
}

// ---------------------------------------------------------------- build

#[derive(Clone, Debug)]
pub struct BuildOptions {
    pub max_file_bytes: u64,
    pub max_files: usize,
    pub force: bool,
}

impl Default for BuildOptions {
    fn default() -> Self {
        BuildOptions { max_file_bytes: 1_000_000, max_files: 20_000, force: false }
    }
}

#[derive(Default, Clone, Debug)]
pub struct BuildReport {
    pub files: usize,
    pub added: usize,
    pub updated: usize,
    pub unchanged: usize,
    pub removed: usize,
    pub symbols: usize,
    pub refs: usize,
    pub imports: usize,
    pub bytes: u64,
    pub ms: u64,
}

/// Build (or incrementally update) the index of `root`. When `prev` is the
/// index of the same tree, files whose mtime+size (or hash) is unchanged are
/// carried over instead of reparsed.
pub fn build(root: &Path, prev: Option<&CodeIndex>, opts: &BuildOptions) -> Result<(CodeIndex, BuildReport), String> {
    let t0 = std::time::Instant::now();
    let root_str = root.to_string_lossy().trim_end_matches('/').to_string();
    let walk = WalkOptions { max_file_bytes: opts.max_file_bytes, max_files: opts.max_files };
    let paths = walk_sources(root, &walk);
    let mut names = match prev {
        Some(p) => Names::from_existing(p.names.clone()),
        None => Names::default(),
    };
    let prev_map: HashMap<&str, &FileIndex> = match prev {
        Some(p) => p.files.iter().map(|f| (f.path.as_str(), f)).collect(),
        None => HashMap::new(),
    };
    let mut files: Vec<FileIndex> = Vec::with_capacity(paths.len());
    let mut rep = BuildReport::default();
    let mut seen: HashSet<&str> = HashSet::new();
    for rel in &paths {
        seen.insert(rel.as_str());
        let full = root.join(rel);
        let md = match std::fs::metadata(&full) {
            Ok(m) => m,
            Err(_) => continue,
        };
        let mtime = mtime_ns(&md);
        let size = md.len();
        let lang = Lang::from_path(rel);
        if let Some(old) = prev_map.get(rel.as_str()) {
            if !opts.force && old.mtime == mtime && old.size == size {
                files.push((*old).clone());
                rep.unchanged += 1;
                continue;
            }
        }
        let bytes = match std::fs::read(&full) {
            Ok(b) => b,
            Err(_) => continue,
        };
        let hash = fnv1a(&bytes);
        if let Some(old) = prev_map.get(rel.as_str()) {
            if !opts.force && old.hash == hash {
                let mut f = (*old).clone();
                f.mtime = mtime;
                f.size = size;
                files.push(f);
                rep.unchanged += 1;
                continue;
            }
        }
        let src = String::from_utf8_lossy(&bytes);
        let parsed = parse_source(rel, &src, lang, &mut names);
        let f = FileIndex {
            path: rel.clone(),
            lang,
            mtime,
            size,
            hash,
            lines: parsed.lines,
            symbols: parsed.symbols,
            refs: parsed.refs,
            imports: parsed.imports,
        };
        if prev_map.contains_key(rel.as_str()) {
            rep.updated += 1;
        } else {
            rep.added += 1;
        }
        rep.bytes += size;
        files.push(f);
    }
    if let Some(p) = prev {
        for f in &p.files {
            if !seen.contains(f.path.as_str()) {
                rep.removed += 1;
            }
        }
    }
    files.sort_by(|a, b| a.path.cmp(&b.path));
    let mut idx = CodeIndex { root: root_str, parser: PARSER_VERSION, built_ms: 0, names: names.list, files };
    rep.files = idx.files.len();
    rep.bytes = idx.files.iter().map(|f| f.size).sum();
    for f in &idx.files {
        rep.symbols += f.symbols.len();
        rep.refs += f.refs.len();
        rep.imports += f.imports.len();
    }
    rep.ms = t0.elapsed().as_millis() as u64;
    idx.built_ms = rep.ms;
    Ok((idx, rep))
}

// ---------------------------------------------------------------- queries

#[derive(Clone, Debug)]
pub struct DefHit {
    pub file: usize,
    pub sym: usize,
}

#[derive(Clone, Debug)]
pub struct RefHit {
    pub file: usize,
    pub line: u32,
    pub col: u32,
    pub kind: RefKind,
    pub owner_file: Option<usize>,
    pub owner_line: u32,
    pub owner_name: String,
}

#[derive(Clone, Debug)]
pub struct CallerGroup {
    pub file: usize,
    pub owner_line: u32,
    pub owner_name: String,
    pub calls: Vec<(u32, u32)>,
}

#[derive(Clone, Debug)]
pub struct SearchHit {
    pub file: usize,
    pub sym: usize,
    pub score: i64,
}

#[derive(Default)]
pub struct Occurrences {
    defs: HashMap<u32, Vec<(u32, u32)>>,
    refs: HashMap<u32, Vec<(u32, u32)>>,
}

impl CodeIndex {
    pub fn occurrences(&self) -> Occurrences {
        let mut o = Occurrences::default();
        for (fi, f) in self.files.iter().enumerate() {
            for (si, s) in f.symbols.iter().enumerate() {
                o.defs.entry(s.name).or_default().push((fi as u32, si as u32));
            }
            for (ri, r) in f.refs.iter().enumerate() {
                o.refs.entry(r.name).or_default().push((fi as u32, ri as u32));
            }
        }
        o
    }

    fn exact_id(&self, name: &str) -> Option<u32> {
        self.names.iter().position(|n| n == name).map(|i| i as u32)
    }

    /// Exact name first; when nothing matches exactly, qualified
    /// (`Type::method`, `module.name`) and case-insensitive spellings.
    fn matching_ids(&self, name: &str) -> Vec<u32> {
        let mut out = Vec::new();
        if let Some(id) = self.exact_id(name) {
            out.push(id);
            return out;
        }
        let lower = name.to_ascii_lowercase();
        for (i, n) in self.names.iter().enumerate() {
            let nl = n.to_ascii_lowercase();
            if nl == lower || nl.ends_with(&format!("::{lower}")) || nl.ends_with(&format!(".{lower}")) {
                out.push(i as u32);
            }
        }
        out
    }

    pub fn defs(&self, name: &str) -> Vec<DefHit> {
        // one pass over the definition table: a query must not pay for a
        // map of every symbol in the tree
        let ids: HashSet<u32> = self.matching_ids(name).into_iter().collect();
        if ids.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::new();
        for (fi, f) in self.files.iter().enumerate() {
            for (si, s) in f.symbols.iter().enumerate() {
                if ids.contains(&s.name) {
                    out.push(DefHit { file: fi, sym: si });
                }
            }
        }
        out.sort_by_key(|h| (self.files[h.file].path.clone(), self.files[h.file].symbols[h.sym].line));
        out.dedup_by_key(|h| (h.file, h.sym));
        out
    }

    pub fn defs_with(&self, name: &str, occ: &Occurrences) -> Vec<DefHit> {
        let mut out = Vec::new();
        for id in self.matching_ids(name) {
            if let Some(v) = occ.defs.get(&id) {
                for (f, s) in v {
                    out.push(DefHit { file: *f as usize, sym: *s as usize });
                }
            }
        }
        out.sort_by_key(|h| (self.files[h.file].path.clone(), self.files[h.file].symbols[h.sym].line));
        out.dedup_by_key(|h| (h.file, h.sym));
        out
    }

    pub fn refs(&self, name: &str, include_def: bool, limit: usize) -> Vec<RefHit> {
        let ids: HashSet<u32> = self.matching_ids(name).into_iter().collect();
        if ids.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::new();
        for (fi, f) in self.files.iter().enumerate() {
            for r in &f.refs {
                if !ids.contains(&r.name) || (!include_def && r.kind == RefKind::Def) {
                    continue;
                }
                let (owner_file, owner_line, owner_name) = if r.owner == u32::MAX {
                    (None, 0, String::new())
                } else {
                    let s = &f.symbols[r.owner as usize];
                    (Some(fi), s.line, self.name(s.name).to_string())
                };
                out.push(RefHit { file: fi, line: r.line, col: r.col, kind: r.kind,
                                  owner_file, owner_line, owner_name });
                if out.len() >= limit {
                    out.sort_by_key(|h| (h.file, h.line, h.col));
                    return out;
                }
            }
        }
        out.sort_by_key(|h| (h.file, h.line, h.col));
        out
    }

    pub fn refs_with(&self, name: &str, include_def: bool, limit: usize, occ: &Occurrences) -> Vec<RefHit> {
        let mut out = Vec::new();
        for id in self.matching_ids(name) {
            if let Some(v) = occ.refs.get(&id) {
                for (f, r) in v {
                    let file = &self.files[*f as usize];
                    let rf = &file.refs[*r as usize];
                    if !include_def && rf.kind == RefKind::Def {
                        continue;
                    }
                    let (owner_file, owner_line, owner_name) = if rf.owner == u32::MAX {
                        (None, 0, String::new())
                    } else {
                        let s = &file.symbols[rf.owner as usize];
                        (Some(*f as usize), s.line, self.name(s.name).to_string())
                    };
                    out.push(RefHit {
                        file: *f as usize,
                        line: rf.line,
                        col: rf.col,
                        kind: rf.kind,
                        owner_file,
                        owner_line,
                        owner_name,
                    });
                    if out.len() >= limit {
                        return out;
                    }
                }
            }
        }
        out.sort_by_key(|h| (h.file, h.line, h.col));
        out
    }

    /// Call sites grouped by the enclosing definition (who calls `name`).
    pub fn callers(&self, name: &str, limit: usize) -> Vec<CallerGroup> {
        let ids: HashSet<u32> = self.matching_ids(name).into_iter().collect();
        if ids.is_empty() {
            return Vec::new();
        }
        let mut groups: BTreeMap<(usize, u32, String), Vec<(u32, u32)>> = BTreeMap::new();
        let mut n = 0usize;
        'outer: for (fi, f) in self.files.iter().enumerate() {
            for r in &f.refs {
                if r.kind != RefKind::Call || !ids.contains(&r.name) {
                    continue;
                }
                let (line, owner) = if r.owner == u32::MAX {
                    (0, "<top-level>".to_string())
                } else {
                    let s = &f.symbols[r.owner as usize];
                    (s.line, self.name(s.name).to_string())
                };
                groups.entry((fi, line, owner)).or_default().push((r.line, r.col));
                n += 1;
                if n >= limit {
                    break 'outer;
                }
            }
        }
        groups
            .into_iter()
            .map(|((file, owner_line, owner_name), calls)| CallerGroup { file, owner_line, owner_name, calls })
            .collect()
    }

    pub fn callers_with(&self, name: &str, limit: usize, occ: &Occurrences) -> Vec<CallerGroup> {
        let mut groups: BTreeMap<(usize, u32, String), Vec<(u32, u32)>> = BTreeMap::new();
        let mut n = 0usize;
        for id in self.matching_ids(name) {
            let Some(v) = occ.refs.get(&id) else { continue };
            for (f, r) in v {
                let file = &self.files[*f as usize];
                let rf = &file.refs[*r as usize];
                if rf.kind != RefKind::Call {
                    continue;
                }
                let (line, owner) = if rf.owner == u32::MAX {
                    (0, "<top-level>".to_string())
                } else {
                    let s = &file.symbols[rf.owner as usize];
                    (s.line, self.name(s.name).to_string())
                };
                groups.entry((*f as usize, line, owner)).or_default().push((rf.line, rf.col));
                n += 1;
                if n >= limit {
                    break;
                }
            }
        }
        groups
            .into_iter()
            .map(|((file, owner_line, owner_name), calls)| CallerGroup { file, owner_line, owner_name, calls })
            .collect()
    }

    pub fn search(&self, query: &str, k: usize) -> Vec<SearchHit> {
        let q = query.trim().to_ascii_lowercase();
        if q.is_empty() {
            return Vec::new();
        }
        let parts: Vec<&str> = q.split(|c: char| !c.is_alphanumeric() && c != '_' && c != ':')
            .filter(|s| !s.is_empty())
            .collect();
        let mut ref_counts: HashMap<u32, usize> = HashMap::new();
        for f in &self.files {
            for r in &f.refs {
                if r.kind != RefKind::Def {
                    *ref_counts.entry(r.name).or_default() += 1;
                }
            }
        }
        let mut out = Vec::new();
        for (fi, f) in self.files.iter().enumerate() {
            let pl = f.path.to_ascii_lowercase();
            for (si, s) in f.symbols.iter().enumerate() {
                let name = self.name(s.name).to_ascii_lowercase();
                let sig = s.sig.to_ascii_lowercase();
                let mut score = 0i64;
                if name == q {
                    score += 100;
                } else if name.starts_with(&q) {
                    score += 60;
                } else if name.contains(&q) {
                    score += 40;
                }
                let mut all = !parts.is_empty();
                for p in &parts {
                    if name.contains(p) {
                        score += 12;
                    } else if sig.contains(p) {
                        score += 5;
                    } else if pl.contains(p) {
                        score += 3;
                    } else {
                        all = false;
                    }
                }
                if all {
                    score += 20;
                }
                if score == 0 {
                    continue;
                }
                score += ref_counts.get(&s.name).copied().unwrap_or(0).min(20) as i64;
                match s.kind {
                    SymKind::Function | SymKind::Class | SymKind::Method | SymKind::Struct | SymKind::Trait => score += 4,
                    _ => {}
                }
                out.push(SearchHit { file: fi, sym: si, score });
            }
        }
        out.sort_by(|a, b| {
            b.score
                .cmp(&a.score)
                .then_with(|| self.files[a.file].path.cmp(&self.files[b.file].path))
                .then_with(|| self.files[a.file].symbols[a.sym].line.cmp(&self.files[b.file].symbols[b.sym].line))
        });
        out.truncate(k);
        out
    }

    pub fn outline(&self, path: &str) -> Vec<(usize, SymKind, u32, u32, usize)> {
        // (symbol index, kind, line, end_line, depth)
        let Some(fi) = self.file_by_path(path) else { return Vec::new() };
        let f = &self.files[fi];
        let mut out = Vec::new();
        for (si, s) in f.symbols.iter().enumerate() {
            let mut depth = 0usize;
            let mut c = s.container;
            let mut guard = 0;
            while c != u32::MAX && guard < 32 {
                depth += 1;
                guard += 1;
                let Some(parent) = f.symbols.iter().find(|x| x.name == c) else { break };
                c = parent.container;
            }
            out.push((si, s.kind, s.line, s.end_line, depth));
        }
        out.sort_by_key(|x| (x.2, x.0));
        out
    }

    /// (imports of `path` with resolved targets, files importing `path`).
    pub fn import_graph(&self, path: &str) -> (Vec<(String, u32, Vec<String>)>, Vec<String>) {
        let Some(fi) = self.file_by_path(path) else { return (Vec::new(), Vec::new()) };
        let mut out = Vec::new();
        for im in &self.files[fi].imports {
            let targets = self.resolve_import(fi, &im.module);
            out.push((
                im.module.clone(),
                im.line,
                targets.into_iter().map(|t| self.files[t].path.clone()).collect(),
            ));
        }
        let mut rev = Vec::new();
        for (i, f) in self.files.iter().enumerate() {
            if i == fi {
                continue;
            }
            for im in &f.imports {
                if self.resolve_import(i, &im.module).contains(&fi) {
                    rev.push(f.path.clone());
                    break;
                }
            }
        }
        rev.sort();
        rev.dedup();
        (out, rev)
    }
}

// ---------------------------------------------------------------- context

pub struct ContextPack {
    pub text: String,
    pub used: usize,
    pub budget: usize,
    pub sections: usize,
}

fn lang_tag(l: Lang) -> &'static str {
    match l {
        Lang::Python => "python",
        Lang::Rust => "rust",
        Lang::Js => "javascript",
        Lang::Ts => "typescript",
        Lang::Json => "json",
        Lang::Toml => "toml",
        Lang::Yaml => "yaml",
        Lang::Markdown => "markdown",
        Lang::Other => "text",
    }
}

fn est_tokens(s: &str) -> usize {
    (s.len() + 3) / 4
}

impl CodeIndex {
    fn file_lines(&self, file: usize, cache: &mut HashMap<usize, Vec<String>>) -> Vec<String> {
        if let Some(v) = cache.get(&file) {
            return v.clone();
        }
        let path = Path::new(&self.root).join(&self.files[file].path);
        let text = std::fs::read_to_string(&path).unwrap_or_default();
        let v: Vec<String> = text.lines().map(|s| s.to_string()).collect();
        cache.insert(file, v.clone());
        v
    }

    /// Pack the most relevant definitions, their callers and their imports
    /// into a token budget. Every section carries `path:start-end`.
    pub fn context(&self, query: &str, budget: usize, k: usize) -> ContextPack {
        let occ = self.occurrences();
        let hits = self.search(query, k);
        let mut sections: Vec<(usize, u32, u32, String, String)> = Vec::new(); // file,start,end,title,body
        let mut seen: Vec<(usize, u32, u32)> = Vec::new();
        let mut cache: HashMap<usize, Vec<String>> = HashMap::new();
        let overlaps = |seen: &Vec<(usize, u32, u32)>, f: usize, a: u32, b: u32| {
            seen.iter().any(|(sf, sa, sb)| *sf == f && a <= *sb && *sa <= b)
        };
        for h in &hits {
            let f = &self.files[h.file];
            let s = &f.symbols[h.sym];
            let lines = self.file_lines(h.file, &mut cache);
            let start = s.line.max(1);
            let end = s.end_line.max(start).min(start + 120).min(lines.len() as u32);
            if end < start || overlaps(&seen, h.file, start, end) {
                continue;
            }
            let body = lines[(start - 1) as usize..end as usize].join("\n");
            let title = format!("{}:{}-{}  {} {}", f.path, start, end, s.kind.as_str(), self.name(s.name));
            seen.push((h.file, start, end));
            sections.push((h.file, start, end, title, body));
            // callers of this symbol
            for g in self.callers_with(self.name(s.name), 6, &occ) {
                let clines = self.file_lines(g.file, &mut cache);
                let owner_end = self.files[g.file]
                    .symbols
                    .iter()
                    .find(|s| s.line == g.owner_line && self.name(s.name) == g.owner_name)
                    .map(|s| s.end_line)
                    .unwrap_or(g.owner_line + 24)
                    .min(g.owner_line + 48);
                let (a, b) = if g.owner_line > 0 {
                    (g.owner_line, owner_end.min(clines.len() as u32))
                } else {
                    let l = g.calls.first().map(|c| c.0).unwrap_or(1);
                    (l.saturating_sub(2).max(1), (l + 2).min(clines.len() as u32))
                };
                if b < a || overlaps(&seen, g.file, a, b) {
                    continue;
                }
                let body = clines[(a - 1) as usize..b as usize].join("\n");
                let title = format!(
                    "{}:{}-{}  caller {} ({} call site{})",
                    self.files[g.file].path,
                    a,
                    b,
                    g.owner_name,
                    g.calls.len(),
                    if g.calls.len() == 1 { "" } else { "s" }
                );
                seen.push((g.file, a, b));
                sections.push((g.file, a, b, title, body));
            }
        }
        // imports of the files already in the pack
        let mut import_files: Vec<usize> = sections.iter().map(|s| s.0).collect();
        import_files.sort();
        import_files.dedup();
        for fi in import_files {
            let f = &self.files[fi];
            if f.imports.is_empty() {
                continue;
            }
            let body: Vec<String> = f
                .imports
                .iter()
                .map(|im| format!("line {}: {}", im.line, im.module))
                .collect();
            let title = format!("{}  imports", f.path);
            sections.push((fi, 0, 0, title, body.join("\n")));
        }
        let mut text = format!(
            "# code context: {}\n# budget {} tokens, sections ranked by relevance\n",
            query, budget
        );
        let mut used = est_tokens(&text);
        let mut n = 0usize;
        for (fi, _a, _b, title, body) in sections {
            let lang = lang_tag(self.files[fi].lang);
            let block = format!("\n## {title}\n```{lang}\n{body}\n```\n");
            let cost = est_tokens(&block);
            if used + cost > budget && n > 0 {
                break;
            }
            text.push_str(&block);
            used += cost;
            n += 1;
        }
        ContextPack { text, used, budget, sections: n }
    }
}

pub fn peak_rss_kb() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines().find_map(|l| {
                let v = l.strip_prefix("VmHWM:")?;
                v.split_whitespace().next()?.parse().ok()
            })
        })
        .unwrap_or(0)
}

// ---------------------------------------------------------------- CLI

struct CmdArgs {
    pos: Vec<String>,
    vals: HashMap<String, String>,
    flags: HashSet<String>,
}

impl CmdArgs {
    fn val(&self, k: &str) -> Option<&str> {
        self.vals.get(k).map(|s| s.as_str())
    }
    fn num(&self, k: &str, d: usize) -> usize {
        self.val(k).and_then(|v| v.parse().ok()).unwrap_or(d)
    }
    fn has(&self, k: &str) -> bool {
        self.flags.contains(k) || self.vals.contains_key(k)
    }
}

fn parse_cmd(args: &[String], value_opts: &[&str]) -> CmdArgs {
    let mut out = CmdArgs { pos: Vec::new(), vals: HashMap::new(), flags: HashSet::new() };
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if let Some(stripped) = a.strip_prefix("--") {
            if let Some((k, v)) = stripped.split_once('=') {
                out.vals.insert(k.to_string(), v.to_string());
            } else if value_opts.contains(&stripped) {
                i += 1;
                out.vals.insert(stripped.to_string(), args.get(i).cloned().unwrap_or_default());
            } else {
                out.flags.insert(stripped.to_string());
            }
        } else {
            out.pos.push(a.clone());
        }
        i += 1;
    }
    out
}

fn abs_root(root: &str) -> PathBuf {
    std::fs::canonicalize(root).unwrap_or_else(|_| PathBuf::from(root))
}

fn index_path(root: &Path, a: &CmdArgs) -> PathBuf {
    match a.val("index") {
        Some(p) => PathBuf::from(p),
        None => root.join(".rebar-code-index"),
    }
}

fn build_opts(a: &CmdArgs) -> BuildOptions {
    BuildOptions {
        max_file_bytes: a.num("max-file-bytes", 1_000_000) as u64,
        max_files: a.num("max-files", 20_000),
        force: a.has("rebuild"),
    }
}

fn load_existing(root: &Path, path: &Path) -> Option<CodeIndex> {
    let idx = CodeIndex::load(path).ok()?;
    let want = root.to_string_lossy().trim_end_matches('/').to_string();
    if idx.root == want {
        Some(idx)
    } else {
        None
    }
}

fn load_or_build(root: &Path, a: &CmdArgs) -> Result<CodeIndex, String> {
    let path = index_path(root, a);
    if let Some(idx) = load_existing(root, &path) {
        return Ok(idx);
    }
    let (idx, _) = build(root, None, &build_opts(a))?;
    Ok(idx)
}

fn ms_since(t: std::time::Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

/// Entry point for the `code-*` CLI verbs. Returns None when `args` is not a
/// code command, so the caller can continue with the archive verbs.
pub fn cli(args: &[String]) -> Option<Result<(), String>> {
    let cmd = args.get(1)?.as_str();
    if !cmd.starts_with("code-") {
        return None;
    }
    Some(run_cmd(cmd, &args[2..]))
}

fn run_cmd(cmd: &str, rest: &[String]) -> Result<(), String> {
    let a = parse_cmd(
        rest,
        &["index", "k", "budget", "max-file-bytes", "max-files"],
    );
    let root_arg = a.pos.first().cloned().unwrap_or_else(|| ".".to_string());
    let root = abs_root(&root_arg);
    if !root.is_dir() {
        return Err(format!("not a directory: {}", root.display()));
    }
    let t = std::time::Instant::now();
    match cmd {
        "code-index" => {
            let path = index_path(&root, &a);
            let prev = load_existing(&root, &path);
            let had_prev = prev.is_some();
            let (idx, rep) = build(&root, prev.as_ref(), &build_opts(&a))?;
            let bytes = idx.save(&path)?;
            if a.has("json") {
                println!(
                    "{{\"root\":{},\"index\":{},\"index_bytes\":{},\"incremental\":{},\"files\":{},\"added\":{},\"updated\":{},\"unchanged\":{},\"removed\":{},\"symbols\":{},\"refs\":{},\"imports\":{},\"bytes\":{},\"ms\":{},\"peak_rss_kb\":{}}}",
                    crate::json_str(&root.to_string_lossy()),
                    crate::json_str(&path.to_string_lossy()),
                    bytes,
                    had_prev,
                    rep.files,
                    rep.added,
                    rep.updated,
                    rep.unchanged,
                    rep.removed,
                    rep.symbols,
                    rep.refs,
                    rep.imports,
                    rep.bytes,
                    rep.ms,
                    peak_rss_kb()
                );
            } else {
                println!(
                    "indexed {} files ({} new, {} updated, {} unchanged, {} removed) into {} - {} symbols, {} refs, {} imports, {} bytes, {} ms{}",
                    rep.files,
                    rep.added,
                    rep.updated,
                    rep.unchanged,
                    rep.removed,
                    path.display(),
                    rep.symbols,
                    rep.refs,
                    rep.imports,
                    bytes,
                    rep.ms,
                    if had_prev { " (incremental)" } else { "" }
                );
            }
            Ok(())
        }
        "code-stats" => {
            let path = index_path(&root, &a);
            let idx = load_or_build(&root, &a)?;
            let st = idx.stats();
            let index_bytes = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
            let mut by_lang: BTreeMap<String, usize> = BTreeMap::new();
            for f in &idx.files {
                *by_lang.entry(format!("{:?}", f.lang)).or_default() += 1;
            }
            if a.has("json") {
                let langs: Vec<String> = by_lang
                    .iter()
                    .map(|(k, v)| format!("{}:{}", crate::json_str(k), v))
                    .collect();
                println!(
                    "{{\"root\":{},\"index\":{},\"index_bytes\":{},\"stored\":{},\"files\":{},\"symbols\":{},\"refs\":{},\"imports\":{},\"names\":{},\"source_bytes\":{},\"build_ms\":{},\"peak_rss_kb\":{},\"languages\":{{{}}}}}",
                    crate::json_str(&root.to_string_lossy()),
                    crate::json_str(&path.to_string_lossy()),
                    index_bytes,
                    path.exists(),
                    st.files,
                    st.symbols,
                    st.refs,
                    st.imports,
                    st.names,
                    st.bytes,
                    idx.built_ms,
                    peak_rss_kb(),
                    langs.join(",")
                );
            } else {
                println!("root:        {}", root.display());
                println!("index:       {} ({} bytes, stored: {})", path.display(), index_bytes, path.exists());
                println!("files:       {}", st.files);
                println!("symbols:     {}", st.symbols);
                println!("references:  {}", st.refs);
                println!("imports:     {}", st.imports);
                println!("names:       {}", st.names);
                println!("source:      {} bytes", st.bytes);
                println!("build:       {} ms", idx.built_ms);
                println!("peak rss:    {} kB", peak_rss_kb());
                for (k, v) in &by_lang {
                    println!("  {k:<10} {v}");
                }
            }
            Ok(())
        }
        "code-search" => {
            let q = a.pos[1..].join(" ");
            if q.is_empty() {
                return Err("code-search needs a query".into());
            }
            let idx = load_or_build(&root, &a)?;
            let k = a.num("k", 10);
            let hits = idx.search(&q, k);
            if a.has("json") {
                let items: Vec<String> = hits
                    .iter()
                    .map(|h| {
                        let s = &idx.files[h.file].symbols[h.sym];
                        format!(
                            "{{\"path\":{},\"line\":{},\"end_line\":{},\"kind\":{},\"name\":{},\"container\":{},\"sig\":{},\"score\":{}}}",
                            crate::json_str(&idx.files[h.file].path),
                            s.line,
                            s.end_line,
                            crate::json_str(s.kind.as_str()),
                            crate::json_str(idx.name(s.name)),
                            crate::json_str(idx.name(s.container)),
                            crate::json_str(&s.sig),
                            h.score
                        )
                    })
                    .collect();
                println!(
                    "{{\"query\":{},\"count\":{},\"results\":[{}],\"ms\":{:.3},\"peak_rss_kb\":{}}}",
                    crate::json_str(&q),
                    hits.len(),
                    items.join(","),
                    ms_since(t),
                    peak_rss_kb()
                );
            } else {
                for h in &hits {
                    let s = &idx.files[h.file].symbols[h.sym];
                    println!(
                        "{:>4}  {}:{}  {:<9} {}{}",
                        h.score,
                        idx.files[h.file].path,
                        s.line,
                        s.kind.as_str(),
                        idx.name(s.name),
                        if s.sig.is_empty() { String::new() } else { format!("   {}", s.sig) }
                    );
                }
            }
            Ok(())
        }
        "code-def" => {
            let name = a.pos.get(1).cloned().unwrap_or_default();
            if name.is_empty() {
                return Err("code-def needs a name".into());
            }
            let idx = load_or_build(&root, &a)?;
            let hits = idx.defs(&name);
            if a.has("json") {
                let items: Vec<String> = hits
                    .iter()
                    .map(|h| {
                        let s = &idx.files[h.file].symbols[h.sym];
                        format!(
                            "{{\"path\":{},\"line\":{},\"end_line\":{},\"kind\":{},\"name\":{},\"container\":{},\"sig\":{}}}",
                            crate::json_str(&idx.files[h.file].path),
                            s.line,
                            s.end_line,
                            crate::json_str(s.kind.as_str()),
                            crate::json_str(idx.name(s.name)),
                            crate::json_str(idx.name(s.container)),
                            crate::json_str(&s.sig)
                        )
                    })
                    .collect();
                println!(
                    "{{\"name\":{},\"count\":{},\"definitions\":[{}],\"ms\":{:.3}}}",
                    crate::json_str(&name),
                    hits.len(),
                    items.join(","),
                    ms_since(t)
                );
            } else if hits.is_empty() {
                println!("no definition for {name}");
            } else {
                for h in &hits {
                    let s = &idx.files[h.file].symbols[h.sym];
                    println!(
                        "{}:{}  {:<9} {}{}",
                        idx.files[h.file].path,
                        s.line,
                        s.kind.as_str(),
                        idx.name(s.name),
                        if s.container != u32::MAX {
                            format!("  (in {})", idx.name(s.container))
                        } else {
                            String::new()
                        }
                    );
                }
            }
            Ok(())
        }
        "code-refs" => {
            let name = a.pos.get(1).cloned().unwrap_or_default();
            if name.is_empty() {
                return Err("code-refs needs a name".into());
            }
            let idx = load_or_build(&root, &a)?;
            let limit = a.num("k", 200);
            let include_def = a.has("defs");
            let hits = idx.refs(&name, include_def, limit);
            if a.has("json") {
                let items: Vec<String> = hits
                    .iter()
                    .map(|h| {
                        format!(
                            "{{\"path\":{},\"line\":{},\"col\":{},\"kind\":{},\"owner\":{},\"owner_line\":{}}}",
                            crate::json_str(&idx.files[h.file].path),
                            h.line,
                            h.col,
                            crate::json_str(h.kind.as_str()),
                            crate::json_str(&h.owner_name),
                            h.owner_line
                        )
                    })
                    .collect();
                println!(
                    "{{\"name\":{},\"count\":{},\"references\":[{}],\"ms\":{:.3}}}",
                    crate::json_str(&name),
                    hits.len(),
                    items.join(","),
                    ms_since(t)
                );
            } else {
                for h in &hits {
                    println!(
                        "{}:{}:{}  {:<6} {}",
                        idx.files[h.file].path,
                        h.line,
                        h.col,
                        h.kind.as_str(),
                        if h.owner_name.is_empty() { "<top-level>" } else { &h.owner_name }
                    );
                }
            }
            Ok(())
        }
        "code-callers" => {
            let name = a.pos.get(1).cloned().unwrap_or_default();
            if name.is_empty() {
                return Err("code-callers needs a name".into());
            }
            let idx = load_or_build(&root, &a)?;
            let groups = idx.callers(&name, a.num("k", 200));
            if a.has("json") {
                let items: Vec<String> = groups
                    .iter()
                    .map(|g| {
                        let calls: Vec<String> = g
                            .calls
                            .iter()
                            .map(|c| format!("{{\"line\":{},\"col\":{}}}", c.0, c.1))
                            .collect();
                        format!(
                            "{{\"path\":{},\"owner\":{},\"owner_line\":{},\"calls\":[{}]}}",
                            crate::json_str(&idx.files[g.file].path),
                            crate::json_str(&g.owner_name),
                            g.owner_line,
                            calls.join(",")
                        )
                    })
                    .collect();
                println!(
                    "{{\"name\":{},\"groups\":{},\"callers\":[{}],\"ms\":{:.3}}}",
                    crate::json_str(&name),
                    groups.len(),
                    items.join(","),
                    ms_since(t)
                );
            } else {
                for g in &groups {
                    println!(
                        "{}:{}  {}  <- {} call{}",
                        idx.files[g.file].path,
                        g.owner_line,
                        g.owner_name,
                        g.calls.len(),
                        if g.calls.len() == 1 { "" } else { "s" }
                    );
                    for (line, col) in &g.calls {
                        println!("    {}:{line}:{col}", idx.files[g.file].path);
                    }
                }
            }
            Ok(())
        }
        "code-outline" => {
            let path = a.pos.get(1).cloned().unwrap_or_default();
            if path.is_empty() {
                return Err("code-outline needs a repo-relative path".into());
            }
            let idx = load_or_build(&root, &a)?;
            let rel = path.trim_start_matches("./").to_string();
            let rows = idx.outline(&rel);
            if a.has("json") {
                let fi = idx.file_by_path(&rel).unwrap_or(0);
                let items: Vec<String> = rows
                    .iter()
                    .map(|(si, kind, line, end, depth)| {
                        let s = &idx.files[fi].symbols[*si];
                        format!(
                            "{{\"name\":{},\"kind\":{},\"line\":{},\"end_line\":{},\"depth\":{},\"sig\":{}}}",
                            crate::json_str(idx.name(s.name)),
                            crate::json_str(kind.as_str()),
                            line,
                            end,
                            depth,
                            crate::json_str(&s.sig)
                        )
                    })
                    .collect();
                println!("{{\"path\":{},\"count\":{},\"symbols\":[{}]}}", crate::json_str(&rel), rows.len(), items.join(","));
            } else if rows.is_empty() {
                println!("no indexed symbols in {rel}");
            } else {
                let fi = idx.file_by_path(&rel).unwrap();
                for (si, kind, line, end, depth) in &rows {
                    let s = &idx.files[fi].symbols[*si];
                    println!(
                        "{:indent$}{} {}:{}-{}",
                        "",
                        kind.as_str(),
                        idx.name(s.name),
                        line,
                        end,
                        indent = depth * 2
                    );
                }
            }
            Ok(())
        }
        "code-imports" => {
            let path = a.pos.get(1).cloned().unwrap_or_default();
            if path.is_empty() {
                return Err("code-imports needs a repo-relative path".into());
            }
            let idx = load_or_build(&root, &a)?;
            let rel = path.trim_start_matches("./").to_string();
            let (out, rev) = idx.import_graph(&rel);
            if a.has("json") {
                let items: Vec<String> = out
                    .iter()
                    .map(|(m, line, targets)| {
                        let ts: Vec<String> = targets.iter().map(|t| crate::json_str(t)).collect();
                        format!("{{\"module\":{},\"line\":{},\"targets\":[{}]}}", crate::json_str(m), line, ts.join(","))
                    })
                    .collect();
                let rs: Vec<String> = rev.iter().map(|t| crate::json_str(t)).collect();
                println!("{{\"path\":{},\"imports\":[{}],\"imported_by\":[{}]}}", crate::json_str(&rel), items.join(","), rs.join(","));
            } else {
                println!("{rel} imports:");
                for (m, line, targets) in &out {
                    println!("  line {line}: {m}  -> {}", if targets.is_empty() { "-".to_string() } else { targets.join(", ") });
                }
                println!("imported by:");
                for r in &rev {
                    println!("  {r}");
                }
            }
            Ok(())
        }
        "code-context" => {
            let q = a.pos[1..].join(" ");
            if q.is_empty() {
                return Err("code-context needs a query".into());
            }
            let idx = load_or_build(&root, &a)?;
            let budget = a.num("budget", 32_000);
            let k = a.num("k", 8);
            let pack = idx.context(&q, budget, k);
            if a.has("json") {
                println!(
                    "{{\"query\":{},\"budget\":{},\"used_tokens\":{},\"sections\":{},\"text\":{},\"ms\":{:.3}}}",
                    crate::json_str(&q),
                    pack.budget,
                    pack.used,
                    pack.sections,
                    crate::json_str(&pack.text),
                    ms_since(t)
                );
            } else {
                print!("{}", pack.text);
                eprintln!("# used {} / {} tokens, {} sections, {:.1} ms", pack.used, pack.budget, pack.sections, ms_since(t));
            }
            Ok(())
        }
        other => Err(format!("unknown code command: {other}")),
    }
}

// ---------------------------------------------------------------- tests

#[cfg(test)]
mod tests {
    use super::*;

    fn tmpdir(tag: &str) -> PathBuf {
        let n = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let d = std::env::temp_dir().join(format!("rbc-{tag}-{}-{n}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn parse_one(src: &str, lang: Lang) -> (Parsed, Vec<String>) {
        let mut names = Names::default();
        let p = parse_source("x", src, lang, &mut names);
        (p, names.list)
    }

    fn name_of(p: &Parsed, names: &[String], sym: usize) -> String {
        names[p.symbols[sym].name as usize].clone()
    }

    #[test]
    fn comments_and_strings_are_not_references() {
        let src = "def helper(x):\n    return x\n\ndef caller():\n    # helper(1) in a comment\n    s = \"helper(2) in a string\"\n    return helper(3)\n";
        let (p, names) = parse_one(src, Lang::Python);
        let helper_hits: Vec<&Ref> = p
            .refs
            .iter()
            .filter(|r| names[r.name as usize] == "helper" && r.kind != RefKind::Def)
            .collect();
        assert_eq!(helper_hits.len(), 1, "only the real call is a reference");
        assert_eq!(helper_hits[0].kind, RefKind::Call);
        assert_eq!(helper_hits[0].line, 7);
        let owner = helper_hits[0].owner as usize;
        assert_eq!(name_of(&p, &names, owner), "caller");
    }

    #[test]
    fn python_definitions_and_containers() {
        let src = "class Engine:\n    def run(self):\n        pass\n\ndef top():\n    pass\n\nVALUE = 1\n";
        let (p, names) = parse_one(src, Lang::Python);
        let kinds: Vec<(String, SymKind)> = p.symbols.iter().map(|s| (names[s.name as usize].clone(), s.kind)).collect();
        assert!(kinds.contains(&("Engine".into(), SymKind::Class)));
        assert!(kinds.contains(&("run".into(), SymKind::Method)));
        assert!(kinds.contains(&("top".into(), SymKind::Function)));
        assert!(kinds.contains(&("VALUE".into(), SymKind::Const)));
        let engine = p.symbols.iter().find(|s| names[s.name as usize] == "Engine").unwrap();
        assert_eq!(engine.end_line, 3);
    }

    #[test]
    fn rust_lifetime_is_not_a_string() {
        let src = "struct Holder<'a> { x: &'a str }\n\nfn after<'a>(v: &'a str) -> &'a str {\n    v\n}\n";
        let (p, names) = parse_one(src, Lang::Rust);
        let syms: Vec<String> = p.symbols.iter().map(|s| names[s.name as usize].clone()).collect();
        assert!(syms.contains(&"Holder".to_string()));
        assert!(syms.contains(&"after".to_string()), "lifetime lexing must not swallow the next fn: {syms:?}");
    }

    #[test]
    fn rust_macro_call_is_a_call() {
        let src = "fn f() {\n    println!(\"x\");\n}\n";
        let (p, _names) = parse_one(src, Lang::Rust);
        assert!(p.refs.iter().any(|r| r.kind == RefKind::Call));
    }

    #[test]
    fn json_keys_and_values() {
        let src = "{\"server\": {\"host\": \"localhost\", \"port\": 1}}\n";
        let (p, names) = parse_one(src, Lang::Json);
        let keys: Vec<String> = p.symbols.iter().map(|s| names[s.name as usize].clone()).collect();
        assert!(keys.contains(&"server".to_string()));
        assert!(keys.contains(&"host".to_string()));
        assert!(p.refs.iter().any(|r| names[r.name as usize] == "localhost"));
    }

    #[test]
    fn index_roundtrip_and_incremental_update() {
        let d = tmpdir("inc");
        std::fs::create_dir_all(d.join("pkg")).unwrap();
        std::fs::write(d.join("pkg/a.py"), "def alpha():\n    return beta()\n\ndef beta():\n    return 1\n").unwrap();
        std::fs::write(d.join("pkg/b.rs"), "pub fn gamma() -> usize { 1 }\n").unwrap();
        let opts = BuildOptions::default();
        let (idx, rep) = build(&d, None, &opts).unwrap();
        assert_eq!(rep.files, 2);
        assert_eq!(rep.added, 2);
        assert!(idx.defs("alpha").len() == 1);
        assert_eq!(idx.callers("beta", 10).len(), 1);
        let path = d.join("idx.bin");
        idx.save(&path).unwrap();
        let loaded = CodeIndex::load(&path).unwrap();
        assert_eq!(loaded.stats().symbols, idx.stats().symbols);
        assert_eq!(loaded.stats().refs, idx.stats().refs);
        assert_eq!(loaded.resolve_import(loaded.file_by_path("pkg/a.py").unwrap(), "pkg.b")[0],
                   loaded.file_by_path("pkg/b.rs").unwrap());
        // unchanged: everything is reused
        let (_, rep2) = build(&d, Some(&loaded), &opts).unwrap();
        assert_eq!((rep2.added, rep2.updated, rep2.removed), (0, 0, 0));
        assert_eq!(rep2.unchanged, 2);
        // one edit: exactly one file reparsed
        std::fs::write(d.join("pkg/a.py"), "def alpha():\n    return beta() + 1\n\ndef beta():\n    return 1\n").unwrap();
        let (idx3, rep3) = build(&d, Some(&loaded), &opts).unwrap();
        assert_eq!(rep3.updated, 1);
        assert_eq!(rep3.unchanged, 1);
        assert_eq!(idx3.callers("beta", 10).len(), 1);
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn context_respects_budget_and_cites_lines() {
        let d = tmpdir("ctx");
        std::fs::write(
            d.join("m.py"),
            "def target(n):\n    total = 0\n    for i in range(n):\n        total += i\n    return total\n\ndef caller():\n    return target(10)\n",
        )
        .unwrap();
        let (idx, _) = build(&d, None, &BuildOptions::default()).unwrap();
        let pack = idx.context("target", 200, 4);
        assert!(pack.used <= pack.budget);
        assert!(pack.text.contains("m.py:1-5"), "citation missing: {}", pack.text);
        assert!(pack.text.contains("caller"), "caller section missing: {}", pack.text);
        let tight = idx.context("target", 20, 4);
        assert!(tight.used <= tight.budget || tight.sections == 1);
        std::fs::remove_dir_all(&d).ok();
    }
}
