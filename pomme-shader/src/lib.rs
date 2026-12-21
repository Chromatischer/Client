//! The frame graph: an IR describing one frame's resources and passes, and
//! the compiler that turns it into what a renderer records.
//!
//! No GPU and no client dependency, so the graph can be built and checked in
//! plain tests.

pub mod diagnostic;
pub mod graph;
pub mod ir;
