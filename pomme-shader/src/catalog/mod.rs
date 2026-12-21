//! The catalog: the `pomme::*` WGSL modules pack shaders import, and the
//! engine's side of what they declare.
//!
//! This catalog is the part of catalog 1.0 that full-screen and compute
//! passes over the vanilla frame need; the modules geometry passes import
//! arrive with them.

/// The catalog version a pack's `catalog` must name.
pub const VERSION: &str = "1.0";

/// The modules packs may import.
const MODULES: [(&str, &str); 5] = [
    ("pomme::frame", include_str!("frame.wgsl")),
    ("pomme::samplers", include_str!("samplers.wgsl")),
    ("pomme::color", include_str!("color.wgsl")),
    ("pomme::fullscreen", include_str!("fullscreen.wgsl")),
    ("pomme::pass", include_str!("pass.wgsl")),
];

/// The source of catalog module `name`.
pub fn module(name: &str) -> Option<&'static str> {
    MODULES
        .iter()
        .find(|(n, _)| *n == name)
        .map(|(_, source)| *source)
}

/// The names of the modules packs may import.
pub fn names() -> impl Iterator<Item = &'static str> {
    MODULES.iter().map(|(n, _)| *n)
}

/// The vertex stage of full-screen passes: one triangle, writing
/// `pomme::fullscreen::Input`.
pub fn fullscreen_vertex_source() -> &'static str {
    include_str!("fullscreen_vertex.wgsl")
}

/// `pomme::frame::Frame` as the engine fills its uniform buffer.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Frame {
    pub screen: [f32; 4],
    pub output: [f32; 4],
    pub seconds: f32,
    pub delta: f32,
    pub index: u32,
}

impl Frame {
    /// Bytes of the uniform block.
    pub const SIZE: usize = 48;

    /// The uniform block's bytes.
    pub fn to_bytes(&self) -> [u8; Self::SIZE] {
        let mut out = [0; Self::SIZE];
        let words = self
            .screen
            .iter()
            .chain(&self.output)
            .chain([&self.seconds, &self.delta])
            .map(|f| f.to_bits())
            .chain([self.index]);
        for (chunk, word) in out.as_chunks_mut::<4>().0.iter_mut().zip(words) {
            *chunk = word.to_le_bytes();
        }
        out
    }
}

/// `pomme::pass::PassConstants`' bytes for a target of `size` texels.
pub fn pass_constants(size: [u32; 2]) -> [u8; 16] {
    let [w, h] = size.map(|v| v.max(1) as f32);
    let mut out = [0; 16];
    let values = [w, h, 1.0 / w, 1.0 / h];
    for (chunk, v) in out.as_chunks_mut::<4>().0.iter_mut().zip(values) {
        *chunk = v.to_le_bytes();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The engine writes `Frame` where naga lays the WGSL struct out.
    #[test]
    fn the_frame_block_matches_its_wgsl() {
        let module = naga::front::wgsl::parse_str(include_str!("frame.wgsl")).expect("it parses");
        let mut layouter = naga::proc::Layouter::default();
        layouter.update(module.to_ctx()).expect("it lays out");
        let (ty, _) = module
            .types
            .iter()
            .find(|(_, t)| t.name.as_deref() == Some("Frame"))
            .expect("Frame is declared");
        assert_eq!(layouter[ty].size as usize, Frame::SIZE);
        let naga::TypeInner::Struct { members, .. } = &module.types[ty].inner else {
            panic!("Frame is a struct");
        };
        let offsets: Vec<(&str, u32)> = members
            .iter()
            .map(|m| (m.name.as_deref().unwrap_or(""), m.offset))
            .collect();
        assert_eq!(
            offsets,
            [
                ("screen", 0),
                ("output", 16),
                ("seconds", 32),
                ("delta", 36),
                ("index", 40)
            ]
        );
        let bytes = Frame {
            index: 7,
            ..Frame::default()
        }
        .to_bytes();
        assert_eq!(bytes[40..44], 7u32.to_le_bytes());
    }
}
