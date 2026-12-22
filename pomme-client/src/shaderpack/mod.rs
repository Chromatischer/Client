//! OptiFine/Iris-format shader packs. `pomme_shader::iris` reads them, as
//! the frame graph's front end does; this adds what needs the client's own
//! state, the block ids of its block states.

pub use pomme_shader::iris::*;

pub mod block_ids;
