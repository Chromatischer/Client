//! `pomme-shader iris <pack> [dimension]`: lowers an Iris pack's frame into
//! the frame graph and prints the compiled graph, or the findings that
//! reject it. Warnings go to stderr either way.

use std::path::Path;
use std::process::ExitCode;

use pomme_shader::describe::describe;
use pomme_shader::iris::ShaderPack;
use pomme_shader::iris::lower::{lower, render};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (Some("iris"), Some(path)) = (args.first().map(String::as_str), args.get(1)) else {
        eprintln!("usage: pomme-shader iris <pack folder or zip> [dimension]");
        return ExitCode::from(2);
    };
    let dimension = args.get(2).map_or("minecraft:overworld", String::as_str);
    let pack = match ShaderPack::open(Path::new(path)) {
        Ok(pack) => pack,
        Err(e) => {
            eprintln!("error[E1000]: {path} is not a shader pack: {e}");
            return ExitCode::FAILURE;
        }
    };
    let (findings, code) = match lower(&pack, dimension) {
        Ok(lowered) => {
            print!("{}", describe(&lowered.graph, &lowered.compiled));
            (lowered.warnings, ExitCode::SUCCESS)
        }
        Err(findings) => (findings, ExitCode::FAILURE),
    };
    if !findings.is_empty() {
        eprintln!("{}", render(&findings, &pack));
    }
    let errors = findings.iter().filter(|d| !d.is_warning()).count();
    eprintln!("{errors} errors, {} warnings", findings.len() - errors);
    code
}
