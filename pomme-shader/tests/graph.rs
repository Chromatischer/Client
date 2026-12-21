use pomme_shader::graph::{Barrier, LoadOp, StoreOp, Use, compile};
use pomme_shader::ir::*;

fn texture(name: &str, format: Format, lifetime: Lifetime) -> Resource {
    Resource {
        name: name.into(),
        kind: ResourceKind::Texture(TextureDesc {
            mips: Mips::Count(2),
            ..TextureDesc::screen(format)
        }),
        lifetime,
    }
}

fn engine(name: &str, format: Format) -> Resource {
    Resource {
        name: name.into(),
        kind: ResourceKind::Engine {
            name: name.into(),
            desc: Some(TextureDesc::screen(format)),
        },
        lifetime: Lifetime::External,
    }
}

fn color(id: u32, load: Option<Load>) -> ColorTarget {
    ColorTarget {
        target: Access::base(ResourceId(id)),
        load,
        blends: false,
    }
}

fn depth(id: u32, write: bool, load: Option<Load>) -> DepthTarget {
    DepthTarget {
        target: Access::base(ResourceId(id)),
        test: true,
        write,
        load,
    }
}

fn drawing(name: &str, reads: &[u32], colors: &[u32]) -> Pass {
    Pass {
        reads: reads
            .iter()
            .map(|id| Access::base(ResourceId(*id)))
            .collect(),
        color: colors.iter().map(|id| color(*id, None)).collect(),
        ..Pass::engine(name)
    }
}

fn codes(graph: &FrameGraph) -> Vec<&'static str> {
    compile(graph)
        .expect_err("the graph is wrong")
        .iter()
        .map(|d| d.code)
        .collect()
}

/// A cleared target clears on its first write and is kept for its reader;
/// two transients whose passes don't overlap share one allocation.
#[test]
fn lifetimes_decide_loads_stores_and_aliasing() {
    let graph = FrameGraph {
        resources: vec![
            texture(
                "a",
                Format::Rgba16Float,
                Lifetime::Cleared(ClearValue::Color([0.0; 4])),
            ),
            texture("b", Format::Rgba16Float, Lifetime::Transient),
            texture("c", Format::Rgba16Float, Lifetime::Transient),
        ],
        passes: vec![
            drawing("write_a", &[], &[0]),
            drawing("read_a", &[0], &[1]),
            drawing("read_b", &[1], &[]),
            drawing("write_c", &[], &[2]),
            drawing("read_c", &[2], &[]),
        ],
        ..FrameGraph::default()
    };
    let compiled = compile(&graph).expect("the graph compiles");
    let write_a = &compiled.passes[0].color[0];
    assert_eq!(write_a.load, LoadOp::Clear(ClearValue::Color([0.0; 4])));
    assert_eq!(write_a.store, StoreOp::Store);
    assert!(compiled.passes[1].barriers.contains(&Barrier {
        subresource: Access {
            mip: Some(0),
            ..Access::whole(ResourceId(0))
        },
        from: Use::ColorAttachment,
        to: Use::ShaderRead,
    }));
    // A transient's first write discards what was there.
    assert_eq!(compiled.passes[1].color[0].load, LoadOp::Discard);
    assert!(
        compiled
            .allocations
            .iter()
            .any(|a| a.resources == [ResourceId(1), ResourceId(2)])
    );
}

/// A cleared resource first read rather than drawn into is cleared before
/// the pass, after a barrier to the clear's use.
#[test]
fn a_cleared_resource_read_first_is_cleared_ahead() {
    let graph = FrameGraph {
        resources: vec![
            texture(
                "mask",
                Format::R8Unorm,
                Lifetime::Cleared(ClearValue::Color([1.0; 4])),
            ),
            texture("out", Format::Rgba8Unorm, Lifetime::Transient),
        ],
        passes: vec![drawing("use_mask", &[0], &[1]), drawing("show", &[1], &[])],
        ..FrameGraph::default()
    };
    let compiled = compile(&graph).expect("the graph compiles");
    let clears = &compiled.passes[0].clears;
    // Only the mip the pass reads.
    assert_eq!(clears.len(), 1, "{clears:?}");
    assert!(clears.iter().all(|c| c.barrier.to == Use::CopyDst));
    assert!(
        compiled.passes[0]
            .barriers
            .iter()
            .any(|b| b.from == Use::CopyDst
                && b.to == Use::ShaderRead
                && b.subresource.resource == ResourceId(0))
    );
}

/// Last frame's copy of a history resource rests sampled, so reading it
/// moves nothing; this frame's copy is drawn, sampled, and returned to its
/// rest use before the copies swap.
#[test]
fn history_returns_to_its_rest_use_and_swaps() {
    let previous = Access {
        previous: true,
        ..Access::base(ResourceId(0))
    };
    let graph = FrameGraph {
        resources: vec![
            texture(
                "accumulated",
                Format::Rgba16Float,
                Lifetime::History { clear: None },
            ),
            texture(
                "depth",
                Format::Depth32Float,
                Lifetime::Persistent { clear: None },
            ),
        ],
        passes: vec![Pass {
            reads: vec![previous],
            color: vec![color(0, None)],
            depth: Some(depth(1, true, Some(Load::Keep))),
            ..Pass::engine("blend")
        }],
        ..FrameGraph::default()
    };
    let compiled = compile(&graph).expect("the graph compiles");
    assert!(
        !compiled.passes[0]
            .barriers
            .iter()
            .any(|b| b.subresource.previous)
    );
    assert_eq!(compiled.rest_uses, [Use::ShaderRead, Use::DepthRead]);
    let ends: Vec<(ResourceId, Use, Use)> = compiled
        .end_barriers
        .iter()
        .map(|b| (b.subresource.resource, b.from, b.to))
        .collect();
    assert!(ends.contains(&(ResourceId(0), Use::ColorAttachment, Use::ShaderRead)));
    assert!(ends.contains(&(ResourceId(1), Use::DepthAttachment, Use::DepthRead)));
    assert_eq!(compiled.history_swaps, [ResourceId(0)]);
}

/// The engine's images are stored after every pass, never cleared at frame
/// start, and the compiler returns them nowhere: the engine says where they
/// go.
#[test]
fn engine_images_belong_to_the_engine() {
    let keep = Some(Load::Keep);
    let graph = FrameGraph {
        resources: vec![
            engine("swapchain", Format::Bgra8UnormSrgb),
            engine("depth", Format::Depth32Float),
        ],
        passes: vec![
            Pass {
                color: vec![color(0, Some(Load::Clear(ClearValue::Color([0.0; 4]))))],
                depth: Some(depth(1, true, Some(Load::Clear(ClearValue::Depth(1.0))))),
                ..Pass::engine("sky")
            },
            Pass {
                color: vec![color(0, keep)],
                depth: Some(depth(1, true, keep)),
                ..Pass::engine("terrain")
            },
        ],
        ..FrameGraph::default()
    };
    let compiled = compile(&graph).expect("the graph compiles");
    assert!(compiled.passes.iter().all(|p| p.clears.is_empty()));
    assert!(compiled.passes[1].color[0].store == StoreOp::Store);
    assert!(compiled.end_barriers.is_empty());
    assert!(compiled.allocations.is_empty());
}

#[test]
fn an_unknown_resource_is_an_error() {
    let graph = FrameGraph {
        passes: vec![drawing("lost", &[7], &[])],
        ..FrameGraph::default()
    };
    assert_eq!(codes(&graph), ["E0107"]);
}

#[test]
fn reading_a_transient_before_it_is_written_is_an_error() {
    let graph = FrameGraph {
        resources: vec![texture("t", Format::Rgba8Unorm, Lifetime::Transient)],
        passes: vec![drawing("early", &[0], &[]), drawing("late", &[], &[0])],
        ..FrameGraph::default()
    };
    let errors = compile(&graph).expect_err("read before written");
    assert_eq!(errors[0].code, "E0207");
    assert!(errors[0].notes.iter().any(|n| n.contains("`late`")));
}

#[test]
fn sampling_a_target_of_the_same_pass_is_an_error() {
    let graph = FrameGraph {
        resources: vec![texture(
            "t",
            Format::Rgba8Unorm,
            Lifetime::Persistent { clear: None },
        )],
        passes: vec![drawing("feedback", &[0], &[0])],
        ..FrameGraph::default()
    };
    assert_eq!(codes(&graph), ["E0211"]);
}

/// A depth target the pass only tests may be sampled by it too.
#[test]
fn a_tested_depth_target_may_be_sampled() {
    let graph = FrameGraph {
        resources: vec![
            engine("frame", Format::Bgra8UnormSrgb),
            engine("depth", Format::Depth32Float),
        ],
        passes: vec![Pass {
            reads: vec![Access::base(ResourceId(1))],
            color: vec![color(0, Some(Load::Keep))],
            depth: Some(depth(1, false, Some(Load::Keep))),
            ..Pass::engine("water")
        }],
        ..FrameGraph::default()
    };
    compile(&graph).expect("both are reads");
}

#[test]
fn misused_formats_and_ranges_are_errors() {
    let graph = FrameGraph {
        resources: vec![
            texture(
                "depth",
                Format::Depth32Float,
                Lifetime::Persistent { clear: None },
            ),
            texture(
                "color",
                Format::Rgba8Unorm,
                Lifetime::Persistent { clear: None },
            ),
        ],
        passes: vec![
            Pass {
                color: vec![color(0, None)],
                depth: Some(depth(1, true, None)),
                ..Pass::engine("swapped")
            },
            Pass {
                reads: vec![Access {
                    previous: true,
                    ..Access::whole(ResourceId(1))
                }],
                ..Pass::engine("no_history")
            },
            Pass {
                reads: vec![Access {
                    mip: Some(5),
                    ..Access::whole(ResourceId(1))
                }],
                ..Pass::engine("no_such_mip")
            },
        ],
        ..FrameGraph::default()
    };
    assert_eq!(codes(&graph), ["E0212", "E0212", "E0212", "E0214"]);
}

#[test]
fn attachments_of_different_sizes_are_an_error() {
    let mut half = texture("half", Format::Rgba8Unorm, Lifetime::Transient);
    if let ResourceKind::Texture(desc) = &mut half.kind {
        desc.size = Size {
            width: SizeExpr::Div(
                Box::new(SizeExpr::ScreenWidth),
                Box::new(SizeExpr::Const(2.0)),
            ),
            height: SizeExpr::ScreenHeight,
        };
    }
    let graph = FrameGraph {
        resources: vec![
            texture("full", Format::Rgba8Unorm, Lifetime::Transient),
            half,
        ],
        passes: vec![drawing("both", &[], &[0, 1])],
        ..FrameGraph::default()
    };
    assert_eq!(codes(&graph), ["E0215"]);
}
