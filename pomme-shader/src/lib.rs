//! The frame graph and shader packs: an IR describing one frame's resources
//! and passes, the compiler that turns it into what a renderer records, the
//! front end that reads a native pack (`pomme-shader.toml` and WGSL) into
//! that IR, and OptiFine/Iris-format packs, read and lowered into it.
//!
//! No GPU and no client dependency, so graphs and packs can be built and
//! checked in plain tests.

pub mod catalog;
pub mod classes;
pub mod describe;
pub mod diagnostic;
pub mod graph;
pub mod ir;
pub mod iris;
pub mod native;
pub mod read;
pub mod shader;
pub mod source;
pub mod wgsl;

mod shader_diagnostic;
