//! Takes out of a lowered frame what no pixel of it depends on. The lowering
//! writes the frame as Iris runs it, clearing both copies of every buffer and
//! copying whatever a pack might read; a pack uses little of that.
//!
//! - A pass whose results nothing reads goes: a clear a later pass draws over,
//!   or a copy into a buffer no program samples.
//! - A clear a geometry pass then draws onto becomes that pass's load
//!   operation, and the clears left share render passes.
//! - A buffer that keeps its contents and ends the frame in its other copy
//!   changes places with it, where that is as good as copying it back.

use std::collections::BTreeSet;

use super::lower::{Draw, ProgramPass};
use crate::diagnostic::Span;
use crate::graph::texture;
use crate::ir::*;

/// The engine pass that only clears its targets.
pub const CLEAR: &str = "iris:clear";
/// The most color targets of one render pass on every Vulkan device.
const MAX_TARGETS: usize = 8;

/// What a pass does with a resource's old contents.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Effect {
    /// Doesn't touch it.
    None,
    /// Samples, copies, tests or blends onto it.
    Reads,
    /// Draws over some of it, so what it held still counts to whoever reads
    /// it next.
    Modifies,
    /// Replaces all of it.
    Overwrites,
}

/// Optimizes `graph`, whose drawing passes run `programs`, keeping `spans`,
/// one a pass, in step.
pub(super) fn optimize(
    graph: &mut FrameGraph,
    programs: &mut Vec<ProgramPass>,
    spans: &mut Vec<Option<Span>>,
) {
    let covering: BTreeSet<String> = programs
        .iter()
        .filter(|p| p.draw.is_none() && p.programs.iter().all(|p| !discards(&p.compiled.fragment)))
        .map(|p| p.engine.clone())
        .collect();
    let mut passes: Vec<(Pass, Option<Span>)> = std::mem::take(&mut graph.passes)
        .into_iter()
        .zip(std::mem::take(spans))
        .collect();
    drop_dead(&graph.resources, &mut passes, &covering);
    graph.exchanges = exchange(&graph.resources, &mut passes, &covering);
    fold_clears(&mut passes, &covering);
    merge_clears(&graph.resources, &mut passes);
    (graph.passes, *spans) = passes.into_iter().unzip();
    programs.retain(|p| graph.passes.iter().any(|g| engine(g) == Some(&p.engine)));
}

/// Makes `graph` keep its shadow maps after the frame, and returns the graph
/// of a frame that reads them as an earlier one left them: the same without
/// the passes that draw them. `None` for a pack without shadows.
pub(super) fn keep_shadows(graph: &mut FrameGraph) -> Option<FrameGraph> {
    let maps: BTreeSet<ResourceId> = graph
        .passes
        .iter()
        .filter(|p| {
            Draw::ALL
                .iter()
                .any(|d| d.shadow() && engine(p) == Some(d.name()))
        })
        .flat_map(written)
        .collect();
    // Copies out of the maps too: `shadowtex1`, and snapshots of them.
    let copied = |p: &Pass| match &p.kind {
        PassKind::Copy { from, to } if maps.contains(&from.resource) => Some(to.resource),
        _ => None,
    };
    let maps: BTreeSet<ResourceId> = maps
        .iter()
        .copied()
        .chain(graph.passes.iter().filter_map(copied))
        .collect();
    if maps.is_empty() {
        return None;
    }
    for id in &maps {
        graph.resources[id.0 as usize].lifetime = Lifetime::External;
    }
    let mut kept = graph.clone();
    kept.label = format!("{}, shadows kept", kept.label);
    kept.passes.retain_mut(|p| {
        // A clear may share its pass with buffers that aren't kept.
        if engine(p) == Some(CLEAR) {
            p.color.retain(|c| !maps.contains(&c.target.resource));
            p.depth.take_if(|d| maps.contains(&d.target.resource));
            return written(p).next().is_some();
        }
        !written(p).any(|id| maps.contains(&id))
    });
    Some(kept)
}

fn engine(pass: &Pass) -> Option<&str> {
    match &pass.kind {
        PassKind::Engine { name } => Some(name),
        _ => None,
    }
}

/// Whether SPIR-V `words` can end an invocation without its outputs.
fn discards(words: &[u32]) -> bool {
    const OP_KILL: u32 = 252;
    const OP_TERMINATE_INVOCATION: u32 = 4416;
    const OP_DEMOTE_TO_HELPER_INVOCATION: u32 = 5380;
    // Past the module's five header words, each instruction starts with its
    // word count and opcode.
    let mut at = 5;
    while let Some(&word) = words.get(at) {
        if matches!(
            word & 0xFFFF,
            OP_KILL | OP_TERMINATE_INVOCATION | OP_DEMOTE_TO_HELPER_INVOCATION
        ) {
            return true;
        }
        at += (word >> 16).max(1) as usize;
    }
    false
}

/// `pass`'s effect on `id`; the engine passes in `covering` draw over every
/// texel of their targets.
fn effect(pass: &Pass, id: ResourceId, covering: &BTreeSet<String>) -> Effect {
    if pass.reads.iter().any(|a| a.resource == id) {
        return Effect::Reads;
    }
    if let PassKind::Copy { from, to } = &pass.kind {
        if from.resource == id {
            return Effect::Reads;
        }
        if to.resource == id {
            return Effect::Overwrites;
        }
    }
    let covers = engine(pass).is_some_and(|e| covering.contains(e));
    let color = pass.color.iter().find(|c| c.target.resource == id);
    let depth = pass.depth.as_ref().filter(|d| d.target.resource == id);
    match (color, depth) {
        (Some(c), _) if matches!(c.load, Some(Load::Clear(_))) => Effect::Overwrites,
        (Some(c), _) if c.blends => Effect::Reads,
        (Some(_), _) if covers => Effect::Overwrites,
        (Some(_), _) => Effect::Modifies,
        (_, Some(d)) if matches!(d.load, Some(Load::Clear(_))) => Effect::Overwrites,
        (_, Some(d)) if d.test => Effect::Reads,
        (_, Some(_)) => Effect::Modifies,
        _ if pass.writes.iter().any(|a| a.resource == id) => Effect::Modifies,
        _ => Effect::None,
    }
}

/// Removes every pass that writes only what nothing reads after it.
fn drop_dead(
    resources: &[Resource],
    passes: &mut Vec<(Pass, Option<Span>)>,
    covering: &BTreeSet<String>,
) {
    let ids = || (0..resources.len() as u32).map(ResourceId);
    loop {
        // The engine uses its own images after the frame, and the next frame
        // what a buffer keeps, if any pass reads it.
        let mut live: BTreeSet<ResourceId> = ids()
            .filter(|&id| {
                let resource = &resources[id.0 as usize];
                match resource.kind {
                    ResourceKind::Engine { .. } => true,
                    ResourceKind::Texture(_) => {
                        resource.lifetime != Lifetime::Transient
                            && passes
                                .iter()
                                .any(|(p, _)| effect(p, id, covering) == Effect::Reads)
                    }
                }
            })
            .collect();
        let before = passes.len();
        let mut keep: Vec<bool> = passes
            .iter()
            .rev()
            .map(|(pass, _)| {
                if !written(pass).any(|id| live.contains(&id)) {
                    return false;
                }
                for id in ids() {
                    match effect(pass, id, covering) {
                        Effect::Reads => {
                            live.insert(id);
                        }
                        Effect::Overwrites => {
                            live.remove(&id);
                        }
                        Effect::None | Effect::Modifies => {}
                    }
                }
                true
            })
            .collect();
        passes.retain(|_| keep.pop().unwrap_or(true));
        if passes.len() == before {
            return;
        }
    }
}

/// Takes out the frame's last copies between two buffers that keep their
/// contents, and returns the pairs that change places after the frame
/// instead. The copy leaves both ends the same, the exchange leaves the
/// source what the destination held: nothing may read that before a pass
/// draws over all of it.
fn exchange(
    resources: &[Resource],
    passes: &mut Vec<(Pass, Option<Span>)>,
    covering: &BTreeSet<String>,
) -> Vec<[ResourceId; 2]> {
    let kept = |id: ResourceId| resources[id.0 as usize].lifetime == Lifetime::External;
    let mut pairs = Vec::new();
    let copies = passes
        .iter()
        .rev()
        .take_while(|(p, _)| matches!(p.kind, PassKind::Copy { .. }))
        .count();
    for at in (passes.len() - copies..passes.len()).rev() {
        let PassKind::Copy { from, to } = passes[at].0.kind else {
            continue;
        };
        let (from, to) = (from.resource, to.resource);
        let first = passes
            .iter()
            .map(|(p, _)| effect(p, from, covering))
            .find(|e| *e != Effect::None);
        if kept(from) && kept(to) && first == Some(Effect::Overwrites) {
            passes.remove(at);
            pairs.push([from, to]);
        }
    }
    pairs
}

/// What `pass` writes.
fn written(pass: &Pass) -> impl Iterator<Item = ResourceId> + '_ {
    let copied = match &pass.kind {
        PassKind::Copy { to, .. } => Some(to.resource),
        _ => None,
    };
    let depth = pass.depth.as_ref().filter(|d| d.write);
    copied
        .into_iter()
        .chain(pass.writes.iter().map(|a| a.resource))
        .chain(pass.color.iter().map(|c| c.target.resource))
        .chain(depth.map(|d| d.target.resource))
}

/// The one target a clear pass clears, and to what.
fn cleared(pass: &Pass) -> Option<(ResourceId, Load)> {
    if engine(pass) != Some(CLEAR) {
        return None;
    }
    match (&pass.color[..], &pass.depth) {
        ([c], None) => Some((c.target.resource, c.load?)),
        ([], Some(d)) => Some((d.target.resource, d.load?)),
        _ => None,
    }
}

/// Moves each clear into the load operation of the pass that next touches
/// its target, if that draws onto it. The sky opens render passes of its
/// own, which keep what is there.
fn fold_clears(passes: &mut Vec<(Pass, Option<Span>)>, covering: &BTreeSet<String>) {
    let mut at = 0;
    while at < passes.len() {
        let folded = cleared(&passes[at].0).is_some_and(|(id, load)| {
            let next = passes[at + 1..]
                .iter_mut()
                .map(|(p, _)| p)
                .find(|p| effect(p, id, covering) != Effect::None);
            next.is_some_and(|next| fold(next, id, load))
        });
        if folded {
            passes.remove(at);
        } else {
            at += 1;
        }
    }
}

/// Clears `id` to `load` as `pass` begins, if `pass` draws onto it in a
/// render pass of the executor's.
fn fold(pass: &mut Pass, id: ResourceId, load: Load) -> bool {
    if engine(pass) == Some(Draw::Sky.name()) || pass.reads.iter().any(|a| a.resource == id) {
        return false;
    }
    let color = pass.color.iter_mut().find(|c| c.target.resource == id);
    let slot = match color {
        Some(c) => &mut c.load,
        None => match &mut pass.depth {
            Some(d) if d.target.resource == id && d.write => &mut d.load,
            _ => return false,
        },
    };
    *slot = Some(load);
    true
}

/// Gathers the clears left, all at the start of the frame, into as few
/// render passes as their sizes allow.
fn merge_clears(resources: &[Resource], passes: &mut Vec<(Pass, Option<Span>)>) {
    let clears = passes
        .iter()
        .take_while(|(p, _)| engine(p) == Some(CLEAR))
        .count();
    let size = |p: &Pass| {
        let target = p.color.first().map(|c| c.target);
        target
            .or(p.depth.as_ref().map(|d| d.target))
            .map(|a| texture(&resources[a.resource.0 as usize]).size.clone())
    };
    let mut merged: Vec<(Pass, Option<Span>)> = Vec::new();
    for (clear, span) in passes.drain(..clears) {
        let room = merged.iter_mut().map(|(p, _)| p).find(|p| {
            size(p) == size(&clear)
                && p.color.len() + clear.color.len() <= MAX_TARGETS
                && (p.depth.is_none() || clear.depth.is_none())
        });
        match room {
            Some(pass) => {
                let name = clear.name.strip_prefix("clear ").unwrap_or(&clear.name);
                pass.name = format!("{}, {name}", pass.name);
                pass.color.extend(clear.color);
                pass.depth = pass.depth.take().or(clear.depth);
            }
            None => merged.push((clear, span)),
        }
    }
    passes.splice(..0, merged);
}

#[cfg(test)]
mod tests {
    use super::*;

    const RED: Load = Load::Clear(ClearValue::Color([1.0, 0.0, 0.0, 1.0]));

    fn textures(lifetimes: &[Lifetime]) -> Vec<Resource> {
        let mut out: Vec<Resource> = lifetimes
            .iter()
            .enumerate()
            .map(|(i, &lifetime)| Resource {
                name: format!("t{i}"),
                kind: ResourceKind::Texture(TextureDesc::screen(Format::Rgba8Unorm)),
                lifetime,
            })
            .collect();
        out.push(Resource {
            name: "swapchain".to_owned(),
            kind: ResourceKind::Engine {
                name: "swapchain".to_owned(),
                desc: TextureDesc::screen(Format::Swapchain),
            },
            lifetime: Lifetime::External,
        });
        out
    }

    fn pass(name: &str, reads: &[u32], color: &[u32], load: Option<Load>) -> Pass {
        let access = |&id: &u32| Access::base(ResourceId(id));
        Pass {
            reads: reads.iter().map(access).collect(),
            color: color
                .iter()
                .map(|id| ColorTarget {
                    target: access(id),
                    load,
                    blends: false,
                })
                .collect(),
            ..Pass::engine(name)
        }
    }

    fn copy(from: u32, to: u32) -> Pass {
        Pass {
            kind: PassKind::Copy {
                from: Access::base(ResourceId(from)),
                to: Access::base(ResourceId(to)),
            },
            ..Pass::engine("copy")
        }
    }

    /// The passes left of `passes`, by name; those in `covering` draw over
    /// all of their targets.
    fn run(lifetimes: &[Lifetime], passes: Vec<Pass>, covering: &[&str]) -> Vec<Pass> {
        let resources = textures(lifetimes);
        let covering = covering.iter().map(|&n| n.to_owned()).collect();
        let mut passes: Vec<_> = passes.into_iter().map(|p| (p, None)).collect();
        drop_dead(&resources, &mut passes, &covering);
        fold_clears(&mut passes, &covering);
        merge_clears(&resources, &mut passes);
        passes.into_iter().map(|(p, _)| p).collect()
    }

    fn names(passes: &[Pass]) -> Vec<&str> {
        passes.iter().map(|p| p.name.as_str()).collect()
    }

    #[test]
    fn a_clear_something_draws_over_goes() {
        let frame = || {
            vec![
                pass(CLEAR, &[], &[0], Some(RED)),
                pass("deferred", &[], &[0], None),
                pass("final", &[0], &[1], Some(RED)),
            ]
        };
        let transient = [Lifetime::Transient];
        let covered = run(&transient, frame(), &["deferred"]);
        assert_eq!(names(&covered), ["deferred", "final"]);
        assert_eq!(covered[0].color[0].load, None);
        // A pass that can discard shows the clear where it does.
        let partly = run(&transient, frame(), &[]);
        assert_eq!(names(&partly), ["deferred", "final"]);
        assert_eq!(partly[0].color[0].load, Some(RED));
    }

    #[test]
    fn a_clear_a_pass_samples_stays() {
        let passes = vec![
            pass(CLEAR, &[], &[0], Some(RED)),
            pass("final", &[0], &[1], Some(RED)),
        ];
        assert_eq!(
            names(&run(&[Lifetime::Transient], passes, &[])),
            [CLEAR, "final"]
        );
    }

    #[test]
    fn what_nothing_reads_goes_with_what_only_it_needs() {
        let passes = vec![
            pass("draws", &[], &[0], None),
            copy(0, 1),
            pass("final", &[], &[2], Some(RED)),
        ];
        let lifetimes = [Lifetime::Transient, Lifetime::External];
        assert_eq!(names(&run(&lifetimes, passes, &[])), ["final"]);
    }

    #[test]
    fn what_the_next_frame_reads_stays() {
        let passes = vec![
            pass("accumulate", &[0], &[1], None),
            pass("final", &[1], &[2], Some(RED)),
            copy(1, 0),
        ];
        let kept = run(
            &[Lifetime::External, Lifetime::External],
            passes,
            &["accumulate"],
        );
        assert_eq!(names(&kept), ["accumulate", "final", "copy"]);
    }

    #[test]
    fn a_buffer_drawn_over_whole_changes_places_with_its_copy() {
        let frame = || {
            [
                pass("accumulate", &[0], &[1], None),
                pass("final", &[1], &[2], Some(RED)),
                copy(1, 0),
            ]
            .map(|p| (p, None))
            .to_vec()
        };
        let resources = textures(&[Lifetime::External, Lifetime::External]);
        let covering = BTreeSet::from(["accumulate".to_owned()]);
        let mut passes = frame();
        let pairs = exchange(&resources, &mut passes, &covering);
        assert_eq!(
            (pairs, passes.len()),
            (vec![[ResourceId(1), ResourceId(0)]], 2)
        );
        // Where the pass can discard, last frame's texels show through.
        let mut passes = frame();
        assert!(exchange(&resources, &mut passes, &BTreeSet::new()).is_empty());
        assert_eq!(passes.len(), 3);
    }

    #[test]
    fn a_frame_that_keeps_its_shadows_reads_all_it_does_not_draw() {
        let mut graph = FrameGraph {
            resources: textures(&[Lifetime::Transient; 3]),
            passes: vec![
                pass(Draw::ShadowTerrain.name(), &[], &[0], Some(RED)),
                copy(0, 1),
                pass(Draw::Terrain.name(), &[0, 1], &[2], Some(RED)),
                pass("final", &[2], &[3], Some(RED)),
            ],
            ..FrameGraph::default()
        };
        let kept = keep_shadows(&mut graph).expect("it has shadows");
        assert_eq!(names(&kept.passes), [Draw::Terrain.name(), "final"]);
        for graph in [&graph, &kept] {
            let lifetimes: Vec<_> = graph.resources.iter().map(|r| r.lifetime).collect();
            assert_eq!(lifetimes[..2], [Lifetime::External; 2]);
            assert_eq!(lifetimes[2], Lifetime::Transient);
            crate::graph::compile(graph).expect("both frames compile");
        }
        graph.passes.remove(0);
        assert!(keep_shadows(&mut graph).is_none());
    }

    #[test]
    fn a_clear_shared_with_a_shadow_map_stays_for_the_rest() {
        let mut graph = FrameGraph {
            resources: textures(&[Lifetime::Transient; 2]),
            passes: vec![
                pass(CLEAR, &[], &[0, 1], Some(RED)),
                pass(Draw::ShadowTerrain.name(), &[], &[0], None),
                pass("final", &[0, 1], &[2], Some(RED)),
            ],
            ..FrameGraph::default()
        };
        let kept = keep_shadows(&mut graph).expect("it has shadows");
        assert_eq!(names(&kept.passes), [CLEAR, "final"]);
        let cleared: Vec<_> = written(&kept.passes[0]).collect();
        assert_eq!(cleared, [ResourceId(1)]);
        crate::graph::compile(&kept).expect("the frame compiles");
    }

    #[test]
    fn the_sky_keeps_its_clears_which_share_a_pass() {
        let passes = vec![
            pass(CLEAR, &[], &[0], Some(RED)),
            pass(CLEAR, &[], &[1], Some(RED)),
            pass(Draw::Sky.name(), &[], &[0, 1], None),
            pass("final", &[0, 1], &[2], Some(RED)),
        ];
        let kept = run(&[Lifetime::Transient; 2], passes, &[]);
        assert_eq!(kept.len(), 3);
        assert_eq!(kept[0].color.len(), 2);
        assert!(kept[1].color.iter().all(|c| c.load.is_none()));
    }
}
