//! `block.properties`: the entries a pack's `mc_Entity` ids come from, as
//! Iris's `IdMap` reads them. The client resolves them against its block
//! states, as Iris's `BlockMaterialMapping` does.

use std::sync::LazyLock;

use regex::Regex;

/// One `block.<id>` entry: a block or, with `%`, a block tag, and the state
/// properties it must have.
#[derive(Debug, PartialEq)]
pub struct Entry {
    /// `%`: a block tag rather than a block.
    pub tag: bool,
    pub namespace: String,
    pub name: String,
    pub properties: Vec<(String, String)>,
}

impl Entry {
    /// Iris's `BlockEntry.parse`.
    fn parse(text: &str) -> Self {
        let tag = text.starts_with('%');
        let text = text.replace('%', "");
        let parts: Vec<&str> = text.split(':').collect();
        let (namespace, name, states) = match parts.as_slice() {
            [name] => ("minecraft", *name, &[][..]),
            [namespace, name] if !name.contains('=') => (*namespace, *name, &[][..]),
            [name, states @ ..] if states[0].contains('=') => ("minecraft", *name, states),
            [namespace, name, states @ ..] => (*namespace, *name, states),
            [] => unreachable!("split yields at least one part"),
        };
        // A repeated key keeps its last value, as Iris's map does.
        let mut properties: Vec<(String, String)> = Vec::new();
        for state in states {
            let [key, value] = state.split('=').collect::<Vec<_>>()[..] else {
                tracing::warn!("block.properties: {text}: {state} isn't key=value");
                continue;
            };
            properties.retain(|(k, _)| k != key);
            properties.push((key.to_owned(), value.to_owned()));
        }
        Self {
            tag,
            namespace: namespace.to_owned(),
            name: name.to_owned(),
            properties,
        }
    }
}

/// A pack's `block.properties` entries, by id in file order.
#[derive(Debug, Default)]
pub struct BlockIds(Vec<(i32, Vec<Entry>)>);

impl BlockIds {
    /// The preprocessed file, after Iris's fix-ups: a `\` continuation across
    /// a blank line joins, and a `block.` key starts its own line.
    pub fn parse(text: &str) -> Self {
        static CONTINUED: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\\\n\s*\n").unwrap());
        static INLINE_KEY: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\S *block\.").unwrap());
        let text = CONTINUED.replace_all(text, " ");
        let text = INLINE_KEY.replace_all(&text, "\nblock.");
        // A repeated key keeps its first place and takes its last value.
        let mut ids: Vec<(i32, &str)> = Vec::new();
        let entries = super::properties::parse_ordered(&text);
        for (key, value) in &entries {
            let Some(id) = key.strip_prefix("block.") else {
                continue;
            };
            let Ok(id) = id.parse() else {
                tracing::warn!("block.properties: invalid key {key}");
                continue;
            };
            match ids.iter_mut().find(|(i, _)| *i == id) {
                Some(slot) => slot.1 = value,
                None => ids.push((id, value)),
            }
        }
        Self(
            ids.into_iter()
                .map(|(id, value)| (id, value.split_whitespace().map(Entry::parse).collect()))
                .collect(),
        )
    }

    /// Iris's `LegacyIdMap`: the old numeric ids a pack without
    /// `block.properties` reads.
    pub fn legacy() -> Self {
        const COLORS: [&str; 16] = [
            "white",
            "orange",
            "magenta",
            "light_blue",
            "yellow",
            "lime",
            "pink",
            "gray",
            "light_gray",
            "cyan",
            "purple",
            "blue",
            "brown",
            "green",
            "red",
            "black",
        ];
        const WOODS: [&str; 6] = ["oak", "birch", "jungle", "spruce", "acacia", "dark_oak"];
        fn blocks(id: i32, names: impl IntoIterator<Item = impl AsRef<str>>) -> (i32, Vec<Entry>) {
            (
                id,
                names
                    .into_iter()
                    .map(|n| Entry::parse(n.as_ref()))
                    .collect(),
            )
        }
        Self(vec![
            blocks(1, ["stone", "granite", "diorite", "andesite"]),
            blocks(2, ["grass_block"]),
            blocks(4, ["cobblestone"]),
            blocks(50, ["torch"]),
            blocks(89, ["glowstone"]),
            blocks(124, ["redstone_lamp"]),
            blocks(12, ["sand"]),
            blocks(24, ["sandstone"]),
            blocks(41, ["gold_block"]),
            blocks(42, ["iron_block"]),
            blocks(57, ["diamond_block"]),
            blocks(-123, ["emerald_block"]),
            blocks(35, COLORS.map(|p| format!("{p}_wool"))),
            blocks(9, ["water"]),
            blocks(11, ["lava"]),
            blocks(79, ["ice"]),
            blocks(18, WOODS.map(|p| format!("{p}_leaves"))),
            blocks(95, COLORS.map(|p| format!("{p}_stained_glass"))),
            blocks(160, COLORS.map(|p| format!("{p}_stained_glass_pane"))),
            blocks(31, ["grass", "seagrass", "sweet_berry_bush"]),
            blocks(59, ["wheat", "carrots", "potatoes"]),
            blocks(
                37,
                [
                    "dandelion",
                    "poppy",
                    "blue_orchid",
                    "allium",
                    "azure_bluet",
                    "red_tulip",
                    "pink_tulip",
                    "white_tulip",
                    "orange_tulip",
                    "oxeye_daisy",
                    "cornflower",
                    "lily_of_the_valley",
                    "wither_rose",
                ],
            ),
            blocks(
                175,
                [
                    "sunflower",
                    "lilac",
                    "tall_grass",
                    "large_fern",
                    "rose_bush",
                    "peony",
                    "tall_seagrass",
                ],
            ),
            blocks(51, ["fire"]),
            blocks(111, ["lily_pad"]),
        ])
    }

    /// Each id's entries, in file order.
    pub fn entries(&self) -> impl Iterator<Item = (i32, &[Entry])> {
        self.0.iter().map(|(id, entries)| (*id, entries.as_slice()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entries_parse_like_iris() {
        let entry = |text| Entry::parse(text);
        assert_eq!(entry("stone").name, "stone");
        assert_eq!(entry("mod:ore").namespace, "mod");
        let lower = entry("tall_grass:half=lower");
        assert_eq!(
            (lower.namespace.as_str(), lower.name.as_str()),
            ("minecraft", "tall_grass")
        );
        assert_eq!(lower.properties, [("half".to_owned(), "lower".to_owned())]);
        let tagged = entry("%minecraft:leaves:persistent=true");
        assert!(tagged.tag);
        assert_eq!(tagged.name, "leaves");
        assert_eq!(tagged.properties.len(), 1);
        let repeated = entry("stone:a=1:a=2");
        assert_eq!(repeated.properties, [("a".to_owned(), "2".to_owned())]);
    }

    #[test]
    fn inline_keys_and_repeats_follow_iris() {
        let ids = BlockIds::parse("block.1=dirt\nblock.2=stone block.3=sand\nblock.1=gravel\n");
        let ids: Vec<_> = ids.0.iter().map(|(id, e)| (*id, e.len())).collect();
        // The character before an inline `block.` key goes with the newline.
        assert_eq!(ids, [(1, 1), (2, 1), (3, 1)]);
    }
}
