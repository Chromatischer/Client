use pomme_shader::graph::{Barrier, LoadOp, StoreOp, Use, compile, exact_copy};
use pomme_shader::ir::*;

fn image(name: &str, format: Format, lifetime: Lifetime) -> Resource {
    Resource {
        name: name.into(),
        kind: ResourceKind::Engine {
            name: name.into(),
            desc: TextureDesc::screen(format),
        },
        lifetime,
    }
}

fn texture(name: &str, desc: TextureDesc) -> Resource {
    Resource {
        name: name.into(),
        kind: ResourceKind::Texture(desc),
        lifetime: Lifetime::Transient,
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

const CLEAR: Option<Load> = Some(Load::Clear(ClearValue::Color([0.0; 4])));
const CLEAR_DEPTH: Option<Load> = Some(Load::Clear(ClearValue::Depth(1.0)));
const KEEP: Option<Load> = Some(Load::Keep);

/// The swapchain image and a transient depth, as the vanilla frame has them.
fn frame(passes: Vec<Pass>) -> FrameGraph {
    FrameGraph {
        resources: vec![
            image("swapchain", Format::Swapchain, Lifetime::External),
            image("depth", Format::Depth32Float, Lifetime::Transient),
        ],
        passes,
        ..FrameGraph::default()
    }
}

fn drawing(name: &str, color_load: Option<Load>, depth_load: Option<Load>) -> Pass {
    Pass {
        color: vec![color(0, color_load)],
        depth: Some(depth(1, true, depth_load)),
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

/// A resource's first barrier comes from `Undefined`; later ones from the
/// use the last pass left it in. An external image is always stored.
#[test]
fn barriers_follow_each_use() {
    let graph = frame(vec![
        drawing("sky", CLEAR, CLEAR_DEPTH),
        Pass {
            color: vec![color(0, KEEP)],
            depth: Some(depth(1, false, KEEP)),
            ..Pass::engine("water")
        },
        Pass {
            reads: vec![Access::whole(ResourceId(1))],
            ..Pass::engine("fog")
        },
    ]);
    let compiled = compile(&graph).expect("the graph compiles");
    assert!(compiled.passes[0].barriers.contains(&Barrier {
        subresource: Access::whole(ResourceId(1)),
        from: Use::Undefined,
        to: Use::DepthAttachment,
    }));
    assert!(compiled.passes[1].barriers.contains(&Barrier {
        subresource: Access::whole(ResourceId(1)),
        from: Use::DepthAttachment,
        to: Use::DepthTest,
    }));
    assert!(compiled.passes[2].barriers.contains(&Barrier {
        subresource: Access::whole(ResourceId(1)),
        from: Use::DepthTest,
        to: Use::DepthRead,
    }));
    assert!(
        compiled
            .passes
            .iter()
            .flat_map(|p| &p.color)
            .all(|c| c.store == StoreOp::Store)
    );
    assert_eq!(compiled.final_uses, [Use::ColorAttachment, Use::DepthRead]);
}

/// A transient depth is stored only while a later pass reads it: not when
/// the next pass to touch it clears it, nor after its last pass.
#[test]
fn a_transient_is_stored_only_for_a_later_read() {
    let graph = frame(vec![
        drawing("world", CLEAR, CLEAR_DEPTH),
        drawing("hand", KEEP, KEEP),
        drawing("outline", KEEP, CLEAR_DEPTH),
        drawing("gui", KEEP, KEEP),
    ]);
    let compiled = compile(&graph).expect("the graph compiles");
    let stores: Vec<StoreOp> = compiled
        .passes
        .iter()
        .map(|p| p.depth.map(|d| d.store).expect("each pass has depth"))
        .collect();
    assert_eq!(
        stores,
        [
            StoreOp::Store,
            StoreOp::Discard,
            StoreOp::Store,
            StoreOp::Discard
        ]
    );
}

/// A transient's first write without a load discards what was there.
#[test]
fn a_transients_first_write_discards() {
    let graph = FrameGraph {
        resources: vec![texture("bloom", TextureDesc::screen(Format::Rgba16Float))],
        passes: vec![
            Pass {
                color: vec![color(0, None)],
                ..Pass::engine("bloom")
            },
            Pass {
                color: vec![color(0, None)],
                ..Pass::engine("bloom_again")
            },
        ],
        ..FrameGraph::default()
    };
    let compiled = compile(&graph).expect("the graph compiles");
    assert_eq!(compiled.passes[0].color[0].load, LoadOp::Discard);
    // The second write keeps what the first drew, so the first stores it.
    assert_eq!(compiled.passes[0].color[0].store, StoreOp::Store);
    assert_eq!(compiled.passes[1].color[0].load, LoadOp::Keep);
    assert_eq!(compiled.passes[1].color[0].store, StoreOp::Discard);
}

/// Each mip's first write discards, even after another mip was written.
#[test]
fn first_writes_are_per_subresource() {
    let desc = TextureDesc {
        mips: Mips::Count(2),
        ..TextureDesc::screen(Format::Rgba16Float)
    };
    let mip = |mip: u32| ColorTarget {
        target: Access {
            mip: Some(mip),
            ..Access::base(ResourceId(0))
        },
        load: None,
        blends: false,
    };
    let graph = FrameGraph {
        resources: vec![
            texture("bloom", desc),
            texture("out", TextureDesc::screen(Format::Rgba8Unorm)),
        ],
        passes: vec![
            Pass {
                color: vec![mip(0)],
                ..Pass::engine("top")
            },
            Pass {
                reads: vec![Access {
                    mip: Some(0),
                    ..Access::whole(ResourceId(0))
                }],
                color: vec![mip(1)],
                ..Pass::engine("down")
            },
            Pass {
                reads: vec![Access::whole(ResourceId(0))],
                color: vec![color(1, None)],
                ..Pass::engine("combine")
            },
        ],
        ..FrameGraph::default()
    };
    let compiled = compile(&graph).expect("the graph compiles");
    assert_eq!(compiled.passes[0].color[0].load, LoadOp::Discard);
    assert_eq!(compiled.passes[1].color[0].load, LoadOp::Discard);
    assert_eq!(compiled.passes[0].color[0].store, StoreOp::Store);
    assert_eq!(compiled.passes[1].color[0].store, StoreOp::Store);
}

/// A pass may not sample the depth it tests: the read and the test would
/// need one layout that is both.
#[test]
fn sampling_a_tested_depth_is_an_error() {
    let graph = frame(vec![
        drawing("opaque", CLEAR, CLEAR_DEPTH),
        Pass {
            reads: vec![Access::whole(ResourceId(1))],
            color: vec![color(0, KEEP)],
            depth: Some(depth(1, false, KEEP)),
            ..Pass::engine("water")
        },
    ]);
    assert_eq!(codes(&graph), ["E0217"]);
}

#[test]
fn a_texture_in_the_swapchain_format_is_an_error() {
    let graph = FrameGraph {
        resources: vec![texture("copy", TextureDesc::screen(Format::Swapchain))],
        passes: vec![Pass {
            color: vec![color(0, CLEAR)],
            ..Pass::engine("copy")
        }],
        ..FrameGraph::default()
    };
    assert_eq!(codes(&graph), ["E0212"]);
}

#[test]
fn an_unknown_resource_is_an_error() {
    let graph = FrameGraph {
        passes: vec![Pass {
            reads: vec![Access::whole(ResourceId(7))],
            ..Pass::engine("lost")
        }],
        ..FrameGraph::default()
    };
    assert_eq!(codes(&graph), ["E0107"]);
}

#[test]
fn reading_a_transient_before_it_is_written_is_an_error() {
    let graph = frame(vec![
        Pass {
            reads: vec![Access::whole(ResourceId(1))],
            ..Pass::engine("early")
        },
        drawing("late", CLEAR, CLEAR_DEPTH),
    ]);
    let errors = compile(&graph).expect_err("read before written");
    assert_eq!(errors[0].code, "E0207");
    assert!(errors[0].notes.iter().any(|n| n.message.contains("`late`")));
}

/// A depth target that is only tested keeps its contents, even with a
/// clear: a clear writes.
#[test]
fn clearing_a_read_only_depth_is_an_error() {
    let graph = frame(vec![Pass {
        color: vec![color(0, CLEAR)],
        depth: Some(depth(1, false, CLEAR_DEPTH)),
        ..Pass::engine("water")
    }]);
    assert_eq!(codes(&graph), ["E0212"]);
}

#[test]
fn sampling_a_target_of_the_same_pass_is_an_error() {
    let graph = frame(vec![
        drawing("sky", CLEAR, CLEAR_DEPTH),
        Pass {
            reads: vec![Access::whole(ResourceId(1))],
            ..drawing("feedback", KEEP, KEEP)
        },
    ]);
    assert_eq!(codes(&graph), ["E0211"]);
}

#[test]
fn misused_formats_clears_and_ranges_are_errors() {
    let graph = frame(vec![
        Pass {
            color: vec![color(1, None)],
            depth: Some(depth(0, true, None)),
            ..Pass::engine("swapped")
        },
        Pass {
            color: vec![color(0, CLEAR_DEPTH)],
            depth: Some(depth(1, true, CLEAR)),
            ..Pass::engine("wrong_clears")
        },
        Pass {
            color: vec![ColorTarget {
                target: Access::whole(ResourceId(0)),
                load: KEEP,
                blends: false,
            }],
            ..Pass::engine("no_mip")
        },
        Pass {
            reads: vec![Access {
                mip: Some(5),
                ..Access::whole(ResourceId(0))
            }],
            ..Pass::engine("no_such_mip")
        },
    ]);
    assert_eq!(
        codes(&graph),
        ["E0212", "E0212", "E0212", "E0212", "E0212", "E0214"]
    );
}

/// A screen-sized and an output-sized target differ wherever the render
/// resolution isn't the output's.
#[test]
fn attachments_of_different_sizes_are_an_error() {
    let output = TextureDesc {
        size: Size {
            width: SizeExpr::OutputWidth,
            height: SizeExpr::OutputHeight,
        },
        ..TextureDesc::screen(Format::Rgba8Unorm)
    };
    let graph = FrameGraph {
        resources: vec![
            texture("scene", TextureDesc::screen(Format::Rgba8Unorm)),
            texture("display", output),
        ],
        passes: vec![Pass {
            color: vec![color(0, CLEAR), color(1, CLEAR)],
            ..Pass::engine("both")
        }],
        ..FrameGraph::default()
    };
    assert_eq!(codes(&graph), ["E0215"]);
}

/// A deep mip of a long chain shrinks to one texel rather than shifting out
/// of range.
#[test]
fn a_deep_mip_has_a_size() {
    let deep = TextureDesc {
        size: Size::fixed(64, 64),
        mips: Mips::Count(40),
        ..TextureDesc::screen(Format::Rgba8Unorm)
    };
    let graph = FrameGraph {
        resources: vec![texture("a", deep.clone()), texture("b", deep)],
        passes: vec![Pass {
            color: vec![
                ColorTarget {
                    target: Access {
                        mip: Some(39),
                        ..Access::base(ResourceId(0))
                    },
                    load: CLEAR,
                    blends: false,
                },
                ColorTarget {
                    target: Access {
                        mip: Some(38),
                        ..Access::base(ResourceId(1))
                    },
                    load: CLEAR,
                    blends: false,
                },
            ],
            ..Pass::engine("tiny")
        }],
        ..FrameGraph::default()
    };
    compile(&graph).expect("both are 1 × 1");
}

/// Depth copies are exact: into depth of the same size, between copy uses.
#[test]
fn depth_copies_are_exact() {
    let copy = |to: u32| Pass {
        kind: PassKind::Copy {
            from: Access::base(ResourceId(1)),
            to: Access::base(ResourceId(to)),
        },
        ..Pass::engine("copy")
    };
    let mut graph = frame(vec![drawing("opaque", CLEAR, CLEAR_DEPTH), copy(2)]);
    graph.resources.extend([
        texture("depth_copy", TextureDesc::screen(Format::Depth32Float)),
        texture(
            "small_copy",
            TextureDesc {
                size: Size::fixed(64, 64),
                ..TextureDesc::screen(Format::Depth32Float)
            },
        ),
        texture("color_copy", TextureDesc::screen(Format::R32Float)),
    ]);
    let compiled = compile(&graph).expect("an exact depth copy");
    assert_eq!(
        compiled.passes[1].barriers,
        [
            Barrier {
                subresource: Access::whole(ResourceId(1)),
                from: Use::DepthAttachment,
                to: Use::DepthCopySrc,
            },
            Barrier {
                subresource: Access::whole(ResourceId(2)),
                from: Use::Undefined,
                to: Use::DepthCopyDst,
            },
        ]
    );
    // The depth is stored for the copy.
    assert_eq!(compiled.passes[0].depth.unwrap().store, StoreOp::Store);
    graph.passes[1] = copy(3);
    assert_eq!(codes(&graph), ["E0212"]);
    graph.passes[1] = copy(4);
    assert_eq!(codes(&graph), ["E0212"]);
}

/// A 32-bit float texture copies exactly into one of its format and size,
/// and only so: other copies filter, which not every device can.
#[test]
fn unfilterable_copies_are_exact() {
    let float = |name: &str, side: u32| {
        texture(
            name,
            TextureDesc {
                size: Size::fixed(side, side),
                ..TextureDesc::screen(Format::Rgba32Float)
            },
        )
    };
    let copy = |to: u32| Pass {
        kind: PassKind::Copy {
            from: Access::base(ResourceId(0)),
            to: Access::base(ResourceId(to)),
        },
        ..Pass::engine("copy")
    };
    let mut graph = FrameGraph {
        resources: vec![float("a", 64), float("b", 64), float("small", 32)],
        passes: vec![
            Pass {
                color: vec![color(0, CLEAR)],
                ..Pass::engine("fill")
            },
            copy(1),
        ],
        ..FrameGraph::default()
    };
    compile(&graph).expect("an exact copy");
    graph.passes[1] = copy(2);
    assert_eq!(codes(&graph), ["E0212"]);
    // A copy naming a resource the graph lacks is E0107, not a panic.
    graph.passes[1] = copy(9);
    assert_eq!(codes(&graph), ["E0107"]);
}

/// A mip rounds an odd size down where a texture sized by the frame rounds
/// it up, so a copy between them isn't exact, whatever even frames say.
#[test]
fn a_mip_and_a_half_size_texture_differ() {
    let half = |e: SizeExpr| SizeExpr::Mul(Box::new(e), Box::new(SizeExpr::Const(0.5)));
    let graph = FrameGraph {
        resources: vec![
            texture(
                "scene",
                TextureDesc {
                    mips: Mips::Count(2),
                    ..TextureDesc::screen(Format::Rgba16Float)
                },
            ),
            texture(
                "half",
                TextureDesc {
                    size: Size {
                        width: half(SizeExpr::ScreenWidth),
                        height: half(SizeExpr::ScreenHeight),
                    },
                    ..TextureDesc::screen(Format::Rgba16Float)
                },
            ),
        ],
        ..FrameGraph::default()
    };
    let mip = |mip| Access {
        mip: Some(mip),
        ..Access::base(ResourceId(0))
    };
    let half = Access::base(ResourceId(1));
    assert_eq!(exact_copy(&graph, mip(1), half), Some(false));
    assert_eq!(exact_copy(&graph, mip(0), mip(0)), Some(true));
    assert_eq!(exact_copy(&graph, half, Access::base(ResourceId(9))), None);
}

/// Sizes that agree at common resolutions and not at every one don't copy
/// exactly, which would copy past the smaller one; fixed sizes compare as
/// they are, mips too.
#[test]
fn sizes_that_only_nearly_match_are_no_exact_copy() {
    let sized = |name: &str, size: Size, mips: u32| {
        texture(
            name,
            TextureDesc {
                size,
                mips: Mips::Count(mips),
                ..TextureDesc::screen(Format::Rgba16Float)
            },
        )
    };
    let scaled = |by: f64| {
        let axis = |e| SizeExpr::Mul(Box::new(e), Box::new(SizeExpr::Const(by)));
        Size {
            width: axis(SizeExpr::ScreenWidth),
            height: axis(SizeExpr::ScreenHeight),
        }
    };
    assert_eq!(
        scaled(0.9997).resolve([2560, 1440], [1, 1]),
        Size::screen().resolve([2560, 1440], [1, 1])
    );
    assert_ne!(
        scaled(0.9997).resolve([3840, 2160], [1, 1]),
        Size::screen().resolve([3840, 2160], [1, 1])
    );
    let graph = FrameGraph {
        resources: vec![
            sized("scene", Size::screen(), 1),
            sized("nearly", scaled(0.9997), 1),
            sized("nearly_too", scaled(0.9997), 1),
            sized("tiny", scaled(0.00039), 1),
            sized("one", Size::fixed(1, 1), 1),
            sized("wide", Size::fixed(64, 64), 2),
            sized("small", Size::fixed(32, 32), 1),
        ],
        ..FrameGraph::default()
    };
    let base = |id| Access::base(ResourceId(id));
    let exact = |from, to| exact_copy(&graph, from, to);
    assert_eq!(exact(base(0), base(1)), Some(false));
    assert_eq!(exact(base(1), base(0)), Some(false));
    assert_eq!(exact(base(1), base(2)), Some(true));
    assert_eq!(exact(base(3), base(4)), Some(false));
    let wide = |mip| Access {
        mip: Some(mip),
        ..base(5)
    };
    assert_eq!(exact(wide(1), base(6)), Some(true));
    assert_eq!(exact(wide(0), base(6)), Some(false));
}

fn carried(name: &str, lifetime: Lifetime) -> Resource {
    Resource {
        lifetime,
        ..texture(name, TextureDesc::screen(Format::Rgba16Float))
    }
}

const NOTHING: ClearValue = ClearValue::Color([0.0; 4]);

/// A frame that blends its light with the last frame's.
fn accumulating() -> FrameGraph {
    let mut graph = frame(vec![
        Pass {
            reads: vec![Access::whole(ResourceId(3))],
            color: vec![color(2, None)],
            ..Pass::engine("accumulate")
        },
        drawing("draw", CLEAR, CLEAR_DEPTH),
    ]);
    graph.resources.extend([
        carried("light", Lifetime::History { clear: NOTHING }),
        carried("light.previous", Lifetime::Previous(ResourceId(2))),
        carried("exposure", Lifetime::Persistent { clear: NOTHING }),
    ]);
    graph
}

/// A history texture starts the frame undefined, so its first write
/// discards, and is stored for the next frame though no pass reads it. Its
/// last frame is there before any pass writes, and is another texture.
#[test]
fn a_history_texture_is_kept_for_the_next_frame() {
    let compiled = compile(&accumulating()).expect("it compiles");
    let pass = &compiled.passes[0];
    assert_eq!(pass.color[0].load, LoadOp::Discard);
    assert_eq!(pass.color[0].store, StoreOp::Store);
    assert_eq!(
        compiled.final_uses[2..4],
        [Use::ColorAttachment, Use::ShaderRead]
    );
    assert!(pass.barriers.contains(&Barrier {
        subresource: Access::whole(ResourceId(3)),
        from: Use::Undefined,
        to: Use::ShaderRead,
    }));
}

/// A history texture holds nothing of this frame before a pass writes it,
/// and nothing writes the last frame's.
#[test]
fn history_is_written_before_it_is_read_and_the_past_is_read_only() {
    let mut early = accumulating();
    early.passes[0].reads = vec![Access::whole(ResourceId(2))];
    early.passes[0].color = vec![color(0, CLEAR)];
    let errors = compile(&early).expect_err("read before written");
    assert_eq!(errors[0].code, "E0207");
    assert!(
        errors[0]
            .notes
            .iter()
            .any(|n| n.message.contains("light.previous"))
    );

    let mut past = accumulating();
    past.passes[0].reads.clear();
    past.passes[0].color = vec![color(3, None)];
    assert_eq!(codes(&past), ["E0212"]);
}

/// A last frame is that of a history texture with its description.
#[test]
fn a_last_frame_needs_its_history() {
    for of in [1, 4, 99] {
        let mut graph = accumulating();
        graph.resources[3].lifetime = Lifetime::Previous(ResourceId(of));
        assert_eq!(codes(&graph), ["E0107"], "of resource {of}");
    }
}

/// A persistent texture is readable from the start, and a write keeps what
/// it doesn't cover.
#[test]
fn a_persistent_texture_goes_on() {
    let mut graph = accumulating();
    graph.passes[0].reads.push(Access::whole(ResourceId(4)));
    graph.passes.push(Pass {
        writes: vec![Access::base(ResourceId(4))],
        ..Pass::engine("adapt")
    });
    graph.passes.push(Pass {
        color: vec![color(4, None)],
        ..Pass::engine("mark")
    });
    let compiled = compile(&graph).expect("it compiles");
    let mark = &compiled.passes[3].color[0];
    assert_eq!((mark.load, mark.store), (LoadOp::Keep, StoreOp::Store));
}
