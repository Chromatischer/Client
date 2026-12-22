//! Geometry classes: the parts of the world's geometry a native pack's
//! geometry passes draw, each from one of the engine's geometry sources and
//! in one layer. A pass names them in `draw` with selectors: `entity.eyes`
//! (one class), `entity.*` (a source), `*.translucent` (a layer) or `*`.
//!
//! The names are catalog 1.0's. This engine draws the classes in
//! [`Class::ALL`]; [`LATER`] lists the rest of the catalog's, which a pack
//! can't select yet.

use crate::ir::Stage;

/// The engine's buffers a class is drawn from, each with its own vertex
/// input.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Source {
    /// Chunk sections and moving blocks, with a record per quad.
    Terrain,
    /// Distant terrain's sections of merged quads, beyond the loaded chunks.
    Distant,
    /// Instanced entity model parts.
    Entity,
    /// Block entity model parts, placed by push constants.
    BlockEntity,
    /// Particle billboards.
    Particle,
}

/// How a class is blended, which selectors name as its second part.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Layer {
    Opaque,
    Cutout,
    Translucent,
    Additive,
}

impl Layer {
    pub fn name(self) -> &'static str {
        match self {
            Self::Opaque => "opaque",
            Self::Cutout => "cutout",
            Self::Translucent => "translucent",
            Self::Additive => "additive",
        }
    }
}

/// A class this engine draws.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Class {
    /// Solid chunk geometry and moving blocks.
    TerrainOpaque,
    /// Leaves, plants, glass panes with holes.
    TerrainCutout,
    /// Distant terrain, with its cutout blocks.
    DistantOpaque,
    /// Distant water, stained glass, ice.
    DistantTranslucent,
    /// Water, stained glass, ice.
    TerrainTranslucent,
    /// Chests, beds, signs, banners, skulls, decorated pots.
    BlockEntityCutout,
    /// Entity models.
    EntityCutout,
    /// Slime shells, seen-invisible mobs.
    EntityTranslucent,
    /// Spider, enderman and phantom eyes.
    EntityEyes,
    /// The charged creeper's and wither's armor swirl.
    EntityEnergy,
    /// Opaque particles.
    ParticleCutout,
    /// Translucent particles.
    ParticleTranslucent,
}

/// Classes of catalog 1.0 this engine doesn't draw yet.
pub const LATER: [&str; 28] = [
    "block_entity.opaque",
    "block_entity.translucent",
    "block_entity.portal",
    "entity.opaque",
    "entity.glowing",
    "entity.shadow",
    "item.cutout",
    "item.translucent",
    "glint",
    "weather",
    "clouds",
    "lightning",
    "beacon_beam.opaque",
    "beacon_beam.translucent",
    "sky.dome",
    "sky.sunrise",
    "sky.stars",
    "sky.sun",
    "sky.moon",
    "sky.horizon",
    "sky.end",
    "lines",
    "text.glyph",
    "text.background",
    "crumbling",
    "world_border",
    "hand.opaque",
    "hand.cutout",
];

impl Class {
    /// Every class, in catalog order: a class's index is its `CLASS_*`
    /// value.
    pub const ALL: [Self; 12] = [
        Self::TerrainOpaque,
        Self::TerrainCutout,
        Self::DistantOpaque,
        Self::DistantTranslucent,
        Self::TerrainTranslucent,
        Self::BlockEntityCutout,
        Self::EntityCutout,
        Self::EntityTranslucent,
        Self::EntityEyes,
        Self::EntityEnergy,
        Self::ParticleCutout,
        Self::ParticleTranslucent,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::TerrainOpaque => "terrain.opaque",
            Self::TerrainCutout => "terrain.cutout",
            Self::DistantOpaque => "distant.opaque",
            Self::DistantTranslucent => "distant.translucent",
            Self::TerrainTranslucent => "terrain.translucent",
            Self::BlockEntityCutout => "block_entity.cutout",
            Self::EntityCutout => "entity.cutout",
            Self::EntityTranslucent => "entity.translucent",
            Self::EntityEyes => "entity.eyes",
            Self::EntityEnergy => "entity.energy",
            Self::ParticleCutout => "particle.cutout",
            Self::ParticleTranslucent => "particle.translucent",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|c| c.name() == name)
    }

    pub fn source(self) -> Source {
        match self {
            Self::TerrainOpaque | Self::TerrainCutout | Self::TerrainTranslucent => Source::Terrain,
            Self::DistantOpaque | Self::DistantTranslucent => Source::Distant,
            Self::BlockEntityCutout => Source::BlockEntity,
            Self::EntityCutout
            | Self::EntityTranslucent
            | Self::EntityEyes
            | Self::EntityEnergy => Source::Entity,
            Self::ParticleCutout | Self::ParticleTranslucent => Source::Particle,
        }
    }

    /// The engine's sampled images `stage` binds for this class, besides
    /// the pass's reads: its source's own texture, as the block atlas or an
    /// entity's texture, and for distant terrain the depth of the drawn
    /// chunks' far side. With the reads they make the stage's sampled
    /// images, which every device binds 16 of.
    pub fn engine_images(self, stage: Stage) -> usize {
        match stage {
            Stage::Fragment if self.source() == Source::Distant => 2,
            Stage::Fragment => 1,
            Stage::Vertex | Stage::Compute => 0,
        }
    }

    pub fn layer(self) -> Layer {
        match self {
            Self::TerrainOpaque | Self::DistantOpaque => Layer::Opaque,
            Self::TerrainCutout
            | Self::BlockEntityCutout
            | Self::EntityCutout
            | Self::ParticleCutout => Layer::Cutout,
            Self::DistantTranslucent
            | Self::TerrainTranslucent
            | Self::EntityTranslucent
            | Self::ParticleTranslucent => Layer::Translucent,
            Self::EntityEyes | Self::EntityEnergy => Layer::Additive,
        }
    }

    /// Its `CLASS_*` value in `pomme::geometry`.
    pub fn id(self) -> u32 {
        Self::ALL.iter().position(|c| *c == self).unwrap_or(0) as u32
    }

    /// `CLASS_TERRAIN_CUTOUT` for `terrain.cutout`.
    pub fn constant(self) -> String {
        format!("CLASS_{}", self.name().replace('.', "_").to_uppercase())
    }

    /// Whether `selector` names the class.
    pub fn matches(self, selector: &str) -> bool {
        let source = self.name().split('.').next().unwrap_or_default();
        selector == "*"
            || selector == self.name()
            || selector.strip_suffix(".*") == Some(source)
            || selector.strip_prefix("*.") == Some(self.layer().name())
    }
}

/// Whether `selector` would name a class of catalog 1.0 this engine doesn't
/// draw yet.
pub fn later(selector: &str) -> bool {
    LATER.iter().any(|name| {
        selector == *name
            || name.split_once('.').is_some_and(|(source, layer)| {
                selector.strip_suffix(".*") == Some(source)
                    || selector.strip_prefix("*.") == Some(layer)
            })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selectors_name_classes_by_source_and_layer() {
        let named = |selector: &str| -> Vec<&str> {
            Class::ALL
                .into_iter()
                .filter(|c| c.matches(selector))
                .map(Class::name)
                .collect()
        };
        assert_eq!(named("entity.eyes"), ["entity.eyes"]);
        assert_eq!(
            named("terrain.*"),
            ["terrain.opaque", "terrain.cutout", "terrain.translucent"]
        );
        assert_eq!(
            named("*.translucent"),
            [
                "distant.translucent",
                "terrain.translucent",
                "entity.translucent",
                "particle.translucent"
            ]
        );
        assert_eq!(
            named("distant.*"),
            ["distant.opaque", "distant.translucent"]
        );
        assert_eq!(named("*").len(), Class::ALL.len());
        assert_eq!(named("*.additive"), ["entity.eyes", "entity.energy"]);
        assert!(named("sky.*").is_empty());
        assert!(later("sky.*") && later("item.cutout") && later("glint"));
        assert!(!later("terrain.*") && !later("*.") && !later("glint.*"));
    }

    #[test]
    fn names_round_trip() {
        for class in Class::ALL {
            assert_eq!(Class::from_name(class.name()), Some(class));
            assert_eq!(Class::ALL[class.id() as usize], class);
        }
        assert_eq!(Class::TerrainCutout.constant(), "CLASS_TERRAIN_CUTOUT");
    }
}
