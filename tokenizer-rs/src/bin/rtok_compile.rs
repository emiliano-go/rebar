use std::path::PathBuf;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 4 {
        eprintln!("usage: rtok_compile <tokenizer.json> <out.rtok> <sha256hex>");
        std::process::exit(2);
    }
    let src = PathBuf::from(&args[1]);
    let out = PathBuf::from(&args[2]);
    if let Err(e) = rebar_tokenizer::compile::compile_file(&src, &out, &args[3]) {
        eprintln!("rtok_compile: {e}");
        std::process::exit(1);
    }
}
