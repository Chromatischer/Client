//! The world's geometry, as every renderer draws it.
//!
//! Vanilla's passes and a shader pack's programs draw the same buffers in the
//! same vertex layouts. Each [`Source`] is one kind of the world's geometry,
//! kept once by its own pipeline module, and names the vertex input every
//! pipeline drawing it is built with. Terrain also keeps a
//! [`QuadRecord`](super::chunk::mesher::QuadRecord) per quad for renderers
//! that shade it their own way, which [`Terrain::draw`] binds for them.

use super::chunk::buffer::{CHUNK_VERTEX_BUFFERS, ChunkBufferStore, Layer, View};
use super::chunk::moving_blocks::MovingBlockBuffers;
use super::pipelines::entity_renderer::INSTANCED_BUFFERS;
use super::pipelines::particle::ParticleVertex;
use super::pipelines::sky::SkyVertex;
use super::rhi;

/// A kind of the world's geometry, by the buffers it is drawn from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    /// Chunk sections and the blocks pistons move: 16-byte
    /// [`PackedVertex`](super::chunk::mesher::PackedVertex)es, a section
    /// origin per instance and a quad record per quad.
    Terrain,
    /// Distant terrain's sections: quads and their models in storage
    /// buffers, and no vertex buffer.
    Distant,
    /// Entity model parts:
    /// [`EntityVertex`](super::entity_model::EntityVertex)es, instanced per
    /// entity part.
    Entity,
    /// Block entity parts: the same vertices, placed by push constants.
    BlockEntity,
    /// Particle billboards: [`ParticleVertex`]es around their anchor.
    Particle,
    /// The sky dome, sun, moon, stars and sunrise fan: [`SkyVertex`]es.
    Sky,
}

impl From<pomme_shader::classes::Source> for Source {
    /// The buffers a native pack's geometry class is drawn from.
    fn from(source: pomme_shader::classes::Source) -> Self {
        use pomme_shader::classes::Source as S;
        match source {
            S::Terrain => Self::Terrain,
            S::Distant => Self::Distant,
            S::Entity => Self::Entity,
            S::BlockEntity => Self::BlockEntity,
            S::Particle => Self::Particle,
        }
    }
}

impl Source {
    /// The vertex buffers a pipeline drawing it binds.
    pub fn vertex_buffers(self) -> &'static [rhi::VertexBufferLayout<'static>] {
        match self {
            Self::Terrain => &CHUNK_VERTEX_BUFFERS,
            Self::Distant => &[],
            Self::Entity => &INSTANCED_BUFFERS,
            Self::BlockEntity => &INSTANCED_BUFFERS[..1],
            Self::Particle => &[ParticleVertex::BUFFER],
            Self::Sky => &[SkyVertex::BUFFER],
        }
    }
}

/// Terrain, the [`Source::Terrain`] geometry: the chunk sections and the
/// blocks pistons move.
#[derive(Clone, Copy)]
pub struct Terrain<'a> {
    pub chunks: &'a ChunkBufferStore,
    pub moving_blocks: &'a MovingBlockBuffers,
}

impl Terrain<'_> {
    /// Draws `layer` as `view` culled it: the chunk sections, then the moving
    /// blocks. The caller binds a [`Source::Terrain`] pipeline first; one
    /// that reads the quad records gets each buffer's bound at set
    /// `records`, in the chunk store's `RECORDS_LAYOUT`.
    pub fn draw(
        self,
        pass: &rhi::backend::RenderPassEncoder,
        frame: usize,
        layer: Layer,
        view: View,
        records: Option<u32>,
    ) {
        self.chunks.draw_indirect(pass, frame, layer, view, records);
        self.moving_blocks.draw(pass, frame, layer, records);
    }
}

#[cfg(test)]
mod tests {
    use glam::Vec3;
    use pomme_shader::catalog::{distant, terrain};

    use super::super::chunk::mesher;
    use super::super::distant::{gpu, models};

    /// A native pack's terrain decoder unpacks vertices as the mesher packs
    /// them.
    #[test]
    fn the_terrain_decoder_matches_the_mesher() {
        assert_eq!(terrain::POS_RANGE, mesher::POS_RANGE);
        assert_eq!(terrain::POS_BIAS, mesher::POS_BIAS);
        assert_eq!(terrain::UV_SCALE, mesher::TERRAIN_UV_FIXED_SCALE);
        assert_eq!(terrain::UV_BITS, mesher::TERRAIN_UV_BITS);
        assert_eq!(terrain::SPRITE_BITS, mesher::SPRITE_BITS);
    }

    /// Its distant decoder finds a model's tile and tints where the model
    /// factory puts them.
    #[test]
    fn the_distant_decoder_matches_the_models() {
        assert_eq!(distant::ATLAS_COLUMNS, models::ATLAS_COLUMNS);
        assert_eq!(distant::ATLAS_ROWS, models::ATLAS_ROWS);
        assert_eq!(
            distant::TILE_SIZE,
            [models::TILE_WIDTH, models::TILE_HEIGHT]
        );
        assert_eq!(distant::TINT_BIOMES as usize, gpu::TINT_BIOMES);
    }

    /// Each distant face is front facing seen from outside: its triangles
    /// wind counter-clockwise there, or it is one of the faces the decoder
    /// turns around.
    #[test]
    fn distant_faces_front_outward() {
        // As the decoder places a quad's corner on the face's plane.
        let swizzle = |axis, v: Vec3| match axis {
            0 => Vec3::new(v.x, v.z, v.y),
            1 => v,
            _ => Vec3::new(v.z, v.x, v.y),
        };
        for face in 0..6u32 {
            let (axis, far) = (face >> 1, face & 1);
            let outward = swizzle(axis, Vec3::Z * if far == 1 { 1.0 } else { -1.0 });
            let corner =
                |i: u32| swizzle(axis, Vec3::new((i >> 1 & 1) as f32, (i & 1) as f32, 0.0));
            for triangle in gpu::QUAD.chunks(3) {
                let [a, b, c] = [0, 1, 2].map(|i| corner(triangle[i]));
                let front = (b - a).cross(c - a).dot(outward) > 0.0;
                let reversed = distant::REVERSED_FACES & 1 << face != 0;
                assert_eq!(front, !reversed, "face {face}");
            }
        }
    }
}
