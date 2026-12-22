//! A compiled frame graph as plain text: its resources, then each pass
//! with what it reads, its attachments' load and store operations and the
//! barriers before it. Golden tests and the `pomme-shader` tool print it.

use std::fmt::Write as _;

use crate::graph::{self, CompiledGraph, LoadOp, StoreOp};
use crate::ir::*;

pub fn describe(graph: &FrameGraph, compiled: &CompiledGraph) -> String {
    let mut out = format!("graph {}\n\nresources\n", graph.label);
    let width = graph
        .resources
        .iter()
        .map(|r| r.name.len())
        .max()
        .unwrap_or(0);
    for (i, r) in graph.resources.iter().enumerate() {
        let d = graph::texture(r);
        let lifetime = match r.lifetime {
            Lifetime::Transient => "transient",
            Lifetime::External => "external",
            Lifetime::History { .. } => "history",
            Lifetime::Previous(_) => "previous",
            Lifetime::Persistent { .. } => "persistent",
        };
        let owner = match &r.kind {
            ResourceKind::Engine { .. } => " engine",
            ResourceKind::Texture(_) => "",
        };
        let _ = writeln!(
            out,
            "{i:>3}  {:width$}  {:<13} {:<12} {lifetime}{owner}",
            r.name,
            d.format.name(),
            size(&d.size),
        );
    }
    out.push_str("\npasses\n");
    let name = |a: &Access| {
        let mut s = graph.resource(a.resource).name.clone();
        match (a.mip, a.layer) {
            (Some(mip), Some(0) | None) => {
                let _ = write!(s, "[{mip}]");
            }
            (Some(mip), Some(layer)) => {
                let _ = write!(s, "[{mip}, layer {layer}]");
            }
            (None, Some(layer)) => {
                let _ = write!(s, "[layer {layer}]");
            }
            (None, None) => {}
        }
        s
    };
    for cp in &compiled.passes {
        let pass = &graph.passes[cp.pass];
        let kind = match &pass.kind {
            PassKind::Engine { name } => format!("engine {name}"),
            PassKind::Fullscreen { .. } => "fullscreen".to_owned(),
            PassKind::Compute { .. } => "compute".to_owned(),
            PassKind::Copy { from, to } => format!("copy {} → {}", name(from), name(to)),
            PassKind::Geometry { draws } => {
                let classes: Vec<&str> = draws.iter().map(|d| d.class.name()).collect();
                format!("geometry {}", classes.join(", "))
            }
        };
        let _ = writeln!(out, "{:>3}  {}  ({kind})", cp.pass, pass.name);
        for r in &pass.reads {
            let _ = writeln!(out, "       reads    {}", name(r));
        }
        for w in &pass.writes {
            let _ = writeln!(out, "       writes   {}", name(w));
        }
        for (c, ops) in pass.color.iter().zip(&cp.color) {
            let blend = if c.blends { " · blends" } else { "" };
            let _ = writeln!(
                out,
                "       color    {} {}{blend}",
                name(&c.target),
                operations(ops.load, ops.store)
            );
        }
        if let (Some(d), Some(ops)) = (&pass.depth, &cp.depth) {
            let mode = match (d.test, d.write) {
                (true, true) => " · test, write",
                (true, false) => " · test",
                (false, true) => " · write",
                (false, false) => "",
            };
            let _ = writeln!(
                out,
                "       depth    {} {}{mode}",
                name(&d.target),
                operations(ops.load, ops.store)
            );
        }
        for b in &cp.barriers {
            let _ = writeln!(
                out,
                "       barrier  {} {:?} → {:?}",
                name(&b.subresource),
                b.from,
                b.to
            );
        }
    }
    if !graph.exchanges.is_empty() {
        out.push_str("\nafter the frame\n");
    }
    for pair in &graph.exchanges {
        let [a, b] = pair.map(|id| &graph.resource(id).name);
        let _ = writeln!(out, "     {a} and {b} change places");
    }
    out
}

fn operations(load: LoadOp, store: StoreOp) -> String {
    let load = match load {
        LoadOp::Keep => "keep".to_owned(),
        LoadOp::Discard => "discard".to_owned(),
        LoadOp::Clear(ClearValue::Color(c)) => format!("clear {c:?}"),
        LoadOp::Clear(ClearValue::EngineFog) => "clear fog".to_owned(),
        LoadOp::Clear(ClearValue::Depth(d)) => format!("clear depth {d}"),
    };
    let store = match store {
        StoreOp::Store => "store",
        StoreOp::Discard => "discard",
    };
    format!("load {load} · store {store}")
}

fn size(s: &Size) -> String {
    let axis = |e: &SizeExpr| match e {
        SizeExpr::Const(v) => format!("{v}"),
        SizeExpr::ScreenWidth | SizeExpr::ScreenHeight => "screen".to_owned(),
        SizeExpr::OutputWidth | SizeExpr::OutputHeight => "output".to_owned(),
        other => format!("{other:?}"),
    };
    let (w, h) = (axis(&s.width), axis(&s.height));
    if w == h && !w.chars().next().is_some_and(|c| c.is_ascii_digit()) {
        w
    } else {
        format!("{w}×{h}")
    }
}
