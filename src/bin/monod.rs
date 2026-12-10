//! `monod` entry point.

fn main() {
    if std::env::args().nth(1).as_deref() == Some("--version") {
        println!("monod {}", mono::VERSION);
    }
}
