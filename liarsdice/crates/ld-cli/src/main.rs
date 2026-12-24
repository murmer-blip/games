#![forbid(unsafe_code)]

use clap::Parser;

fn main() -> anyhow::Result<()> {
    let cli = ld_cli::Cli::parse();
    ld_cli::run(cli)
}
