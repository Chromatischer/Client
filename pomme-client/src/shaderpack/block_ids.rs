//! `block.properties` resolved against the client's block states: the
//! `mc_Entity` of each state, as Iris's `BlockMaterialMapping` assigns them.
//! `pomme_shader::iris::block_ids` reads the file.

use std::collections::HashMap;
use std::sync::Arc;

pub use pomme_shader::iris::block_ids::{BlockIds, Entry};

use crate::world::block::{BlockStateTable, BlockTags};

/// Each state's id: the first block entry naming its block whose
/// properties it has, else the first such tag entry, else -1. A property
/// the block lacks is ignored, as are entries naming air.
fn state_ids(ids: &BlockIds, table: BlockStateTable, tags: &BlockTags) -> Vec<i32> {
    let mut blocks: HashMap<&str, Vec<(i32, &Entry)>> = HashMap::new();
    let mut tag_entries = Vec::new();
    for (id, entries) in ids.entries() {
        for entry in entries {
            if entry.tag {
                tag_entries.push((id, entry));
            } else if entry.namespace == "minecraft" && entry.name != "air" {
                blocks.entry(&entry.name).or_default().push((id, entry));
            }
        }
    }
    (0..table.state_count() as u32)
        .filter_map(|id| table.try_state(id))
        .map(|state| {
            let data = table.block_state_data(state);
            let properties = data.properties();
            let matches = |entry: &Entry| {
                entry
                    .properties
                    .iter()
                    .all(|(key, value)| properties.get(key).is_none_or(|actual| actual == value))
            };
            let block = blocks
                .get(data.id())
                .into_iter()
                .flatten()
                .find(|(_, entry)| matches(entry));
            let tag = || {
                tag_entries.iter().find(|(_, entry)| {
                    // Iris matches tag names ignoring case.
                    let tag = format!("{}:{}", entry.namespace, entry.name).to_lowercase();
                    tags.contains(&tag, data.id()) && matches(entry)
                })
            };
            block.or_else(tag).map_or(-1, |(id, _)| *id)
        })
        .collect()
}

/// The packed `mc_Entity` of every block state, by raw state id, which a
/// terrain program looks its quad's block up in: Iris's `(id + 1) << 1`,
/// whose low bit the quad's record sets for a fluid's surface.
pub struct PackBlockIds {
    /// The entries these came from, to tell when a pack changes.
    pub source: Arc<BlockIds>,
    /// The state table and block tags they were resolved against, which a
    /// server with another protocol, or new tags, replaces.
    table_slot: usize,
    tags: Arc<BlockTags>,
    states: Vec<u32>,
}

impl PackBlockIds {
    pub fn new(source: Arc<BlockIds>, table: BlockStateTable, tags: &Arc<BlockTags>) -> Self {
        let states = state_ids(&source, table, tags)
            .into_iter()
            .map(|id| ((id + 1) as u32) << 1)
            .collect();
        Self {
            source,
            table_slot: table.table_slot(),
            tags: Arc::clone(tags),
            states,
        }
    }

    /// Whether these are `source`'s ids for `table`'s states with `tags`.
    pub fn built_from(
        &self,
        source: &Arc<BlockIds>,
        table: BlockStateTable,
        tags: &Arc<BlockTags>,
    ) -> bool {
        Arc::ptr_eq(&self.source, source)
            && self.table_slot == table.table_slot()
            && Arc::ptr_eq(&self.tags, tags)
    }

    /// Each state's packed id, by raw state id.
    pub fn states(&self) -> &[u32] {
        &self.states
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packs_without_block_properties_read_the_legacy_ids() {
        let table = BlockStateTable::native();
        let state_ids = state_ids(&BlockIds::legacy(), table, &BlockTags::default());
        let id = |name| state_ids[table.find_state(name, &[]).id() as usize];
        assert_eq!(id("stone"), 1);
        assert_eq!(id("white_wool"), 35);
        assert_eq!(id("emerald_block"), -123);
        assert_eq!(id("dirt"), -1);
    }

    #[test]
    fn states_take_the_first_matching_id() {
        let ids = BlockIds::parse(
            "block.10=grass_block:snowy=false\nblock.20=grass_block stone\nblock.30=%minecraft:mineable/pickaxe\n",
        );
        let table = BlockStateTable::native();
        let state_ids = state_ids(&ids, table, &BlockTags::default());
        let id =
            |name, props: &[(&str, &str)]| state_ids[table.find_state(name, props).id() as usize];
        assert_eq!(id("grass_block", &[("snowy", "false")]), 10);
        assert_eq!(id("grass_block", &[("snowy", "true")]), 20);
        assert_eq!(id("stone", &[]), 20);
        assert_eq!(id("dirt", &[]), -1);
    }

    #[test]
    fn ids_rebuild_for_another_pack_table_or_tags() {
        let source = Arc::new(BlockIds::legacy());
        let table = BlockStateTable::native();
        let tags = Arc::new(BlockTags::default());
        let ids = PackBlockIds::new(Arc::clone(&source), table, &tags);
        assert!(ids.built_from(&source, table, &tags));
        assert_eq!(ids.states().len(), table.state_count());
        assert!(!ids.built_from(&Arc::new(BlockIds::legacy()), table, &tags));
        assert!(!ids.built_from(&source, table, &Arc::new(BlockTags::default())));
        let other = BlockStateTable::for_protocol(776);
        assert_ne!(other.table_slot(), table.table_slot());
        assert!(!ids.built_from(&source, other, &tags));
    }
}
