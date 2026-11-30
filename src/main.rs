//! Command-line entry point; the crate's contents and `run` live in `lib.rs`.

fn main() -> anyhow::Result<()> {
    rocket_inference::run()
}
