//! naga: parsing and validating composed WGSL, explaining its errors at
//! pack locations, checking entry points against their passes, and emitting
//! SPIR-V with bounds checks.

use std::collections::BTreeMap;
use std::error::Error as _;

use naga::valid::{Capabilities, ModuleInfo, ValidationFlags, Validator};

use crate::diagnostic::{Diagnostic, Span};
use crate::ir::{Binding, BindingSource, EngineBinding, Format, ShaderModule, Stage};
use crate::wgsl::Composed;

/// A validated module.
pub struct Validated {
    pub module: naga::Module,
    pub info: ModuleInfo,
}

/// What a module is validated for: the pass and the names of the resources
/// it could declare, for E0402.
pub struct Context<'a> {
    pub pass: &'a str,
    /// `pack::pass` item names, with the name the manifest gives each.
    pub resources: &'a BTreeMap<String, String>,
}

/// Parses `composed`, for a look at its declarations before validating.
pub fn parse(composed: &Composed, context: &Context) -> Result<naga::Module, Diagnostic> {
    naga::front::wgsl::parse_str(&composed.text).map_err(|e| parse_error(composed, context, &e))
}

/// Parses and validates `composed`.
pub fn validate(composed: &Composed, context: &Context) -> Result<Validated, Diagnostic> {
    let module = parse(composed, context)?;
    let info = Validator::new(ValidationFlags::all(), Capabilities::IMMEDIATES)
        .validate(&module)
        .map_err(|e| {
            if let Some(diagnostic) =
                crate::shader_diagnostic::validation(composed, &module, e.as_inner())
            {
                return if diagnostic.span.is_none() {
                    diagnostic.at(e
                        .spans()
                        .filter_map(|(s, _)| s.to_range())
                        .find_map(|r| composed.span(r)))
                } else {
                    diagnostic
                };
            }
            let mut message = e.as_inner().to_string();
            let mut cause = e.as_inner().source();
            while let Some(c) = cause {
                message.push_str(": ");
                message.push_str(&c.to_string());
                cause = c.source();
            }
            let labels: Vec<_> = e
                .spans()
                .filter_map(|(span, label)| Some((span.to_range()?, label.clone())))
                .collect();
            let primary = labels
                .iter()
                .find_map(|(range, _)| {
                    composed
                        .span(range.clone())
                        .filter(|s| s.file.ends_with(".wgsl"))
                })
                .or_else(|| {
                    labels
                        .first()
                        .and_then(|(range, _)| composed.span(range.clone()))
                });
            let mut diagnostic = Diagnostic::new("E0302", composed.unmangle(&message)).at(primary);
            for (range, label) in labels.iter().skip(1) {
                if !label.is_empty() {
                    diagnostic =
                        diagnostic.note_at(composed.unmangle(label), composed.span(range.clone()));
                }
            }
            diagnostic
        })?;
    if let Some(diagnostic) =
        crate::shader_diagnostic::sampling_uniformity(composed, &module, &info)
    {
        return Err(diagnostic);
    }
    Ok(Validated { module, info })
}

fn parse_error(
    composed: &Composed,
    context: &Context,
    e: &naga::front::wgsl::ParseError,
) -> Diagnostic {
    let labels: Vec<_> = e
        .labels()
        .filter_map(|(span, label)| Some((span.to_range()?, label.to_owned())))
        .collect();
    let primary = labels
        .first()
        .and_then(|(range, _)| composed.span(range.clone()));
    if e.message()
        .starts_with("no definition in scope for identifier")
        && let Some((range, _)) = labels.first()
    {
        let name = composed.unmangle(&composed.text[range.clone()]);
        if let Some(declared) = context.resources.get(&name) {
            let pass = context.pass;
            return Diagnostic::new(
                "E0402",
                format!("pass `{pass}` uses resource `{name}` without declaring and importing it"),
            )
            .at(primary)
            .help(format!(
                "add `\"{declared}\"` to `reads` of pass `{pass}` and `#import pack::pass::{name}`"
            ));
        }
        return Diagnostic::new("E0301", format!("`{name}` is not defined"))
            .at(primary)
            .help("names from other modules, including the catalog and `pack::pass`, need an `#import`");
    }
    if let Some(types) = e
        .message()
        .strip_prefix("automatic conversions cannot convert elements of `")
        && let Some((found, expected)) = types.trim_end_matches('`').split_once("` to `")
        && let (Some((destination, _)), Some((value, _))) = (labels.first(), labels.get(1))
    {
        let name = composed.unmangle(&composed.text[destination.clone()]);
        let message = crate::shader_diagnostic::assignment_types(
            composed,
            destination.clone(),
            value.clone(),
        )
        .map_or_else(
            || {
                format!(
                    "cannot assign `{found}` to `{name}`: expected elements of type `{expected}`"
                )
            },
            |(expected, found)| {
                format!("cannot assign to `{name}`: expected `{expected}`, found `{found}`")
            },
        );
        return Diagnostic::new("E0301", message)
            .at(composed.span(value.clone()))
            .note_at(
                format!("assignment destination `{name}`"),
                composed.span(destination.clone()),
            );
    }
    if let Some(rest) = e.message().strip_prefix("wrong type passed as argument #")
        && let Some((index, function)) = rest.split_once(" to ")
        && let Some((argument, label)) = labels.get(1)
        && let Some(found) = label
            .split_once("has type ")
            .map(|(_, ty)| ty.trim_matches('`'))
        && let Some(allowed) = allowed_types(e.notes())
    {
        return Diagnostic::new(
            "E0302",
            format!(
                "argument {index} of {function} expects {allowed}, found `{}`",
                composed.unmangle(found)
            ),
        )
        .at(composed.span(argument.clone()));
    }
    let mut message = composed.unmangle(e.message());
    if let Some((range, _)) = labels.first() {
        if message.starts_with("invalid field accessor") {
            let before = composed.text[..range.start].trim_end_matches('.');
            let base = before
                .rsplit(|c: char| !c.is_alphanumeric() && c != '_')
                .next()
                .unwrap_or("value");
            message = format!(
                "`{}` has no member `{}`",
                composed.unmangle(base),
                &composed.text[range.clone()]
            );
        } else if message.starts_with("wrong number of arguments") {
            let call = &composed.text[range.clone()];
            let name = call.split('(').next().unwrap_or(call).trim();
            message = format!("call to `{}` has the {message}", composed.unmangle(name));
        }
    }
    let mut diagnostic = Diagnostic::new("E0301", message).at(primary);
    for (range, label) in labels.iter().skip(1) {
        diagnostic = diagnostic.note_at(composed.unmangle(label), composed.span(range.clone()));
    }
    for note in e.notes() {
        diagnostic = diagnostic.note(composed.unmangle(note));
    }
    diagnostic
}

/// The types naga lists one per note as `allowed type: …` for a built-in's
/// argument, in one phrase. Abstract types and `f64` are left out because
/// WGSL cannot name them; a full set of `vec2`–`vec4` forms of the listed
/// scalars becomes "a scalar or vector of …".
fn allowed_types<'a>(notes: impl Iterator<Item = &'a str>) -> Option<String> {
    let types: Vec<&str> = notes
        .filter_map(|note| note.strip_prefix("allowed type: "))
        .filter(|ty| !ty.contains('{') && !ty.contains("f64"))
        .collect();
    let (vectors, scalars): (Vec<&str>, Vec<&str>) = types.iter().partition(|ty| ty.contains('<'));
    let quoted = |names: &[&str]| {
        let names: Vec<String> = names.iter().map(|name| format!("`{name}`")).collect();
        match names.split_last()? {
            (last, []) => Some(last.clone()),
            (last, rest) => Some(format!("{} or {last}", rest.join(", "))),
        }
    };
    let every_vector = vectors.len() == scalars.len() * 3
        && scalars.iter().all(|scalar| {
            (2..=4).all(|width| vectors.contains(&format!("vec{width}<{scalar}>").as_str()))
        });
    if !scalars.is_empty() && every_vector {
        return Some(format!("a scalar or vector of {}", quoted(&scalars)?));
    }
    quoted(&types).map(|list| {
        if types.len() == 1 {
            list
        } else {
            format!("one of {list}")
        }
    })
}

fn naga_stage(stage: Stage) -> naga::ShaderStage {
    match stage {
        Stage::Vertex => naga::ShaderStage::Vertex,
        Stage::Fragment => naga::ShaderStage::Fragment,
        Stage::Compute => naga::ShaderStage::Compute,
    }
}

/// The index of entry point `name` of `stage`.
pub fn entry_index(module: &naga::Module, name: &str, stage: Stage) -> Option<usize> {
    module
        .entry_points
        .iter()
        .position(|e| e.name == name && e.stage == naga_stage(stage))
}

/// SPIR-V for entry point `entry`, renamed `main`, with the bindings it
/// uses: group 0 the engine's, the others from `bindings`.
pub fn emit(
    composed: &Composed,
    validated: &Validated,
    entry: usize,
    bindings_of: &[Binding],
    label: String,
    at: Option<Span>,
) -> Result<ShaderModule, Diagnostic> {
    let mut module = validated.module.clone();
    let usage = validated.info.get_entry_point(entry);
    let mut bindings = Vec::new();
    let mut push_constants = 0;
    for (handle, global) in module.global_variables.iter() {
        if usage[handle].is_empty() {
            continue;
        }
        if global.space == naga::AddressSpace::Immediate {
            push_constants = module.types[global.ty].inner.size(module.to_ctx());
        }
        let Some(resource) = &global.binding else {
            continue;
        };
        let source = match resource.group {
            0 => EngineBinding::ALL
                .get(resource.binding as usize)
                .map(|b| BindingSource::Engine(*b)),
            group => bindings_of
                .iter()
                .find(|b| b.group == group && b.binding == resource.binding)
                .map(|b| b.source.clone()),
        };
        let Some(source) = source else {
            return Err(Diagnostic::new(
                "E0302",
                format!(
                    "binding {} of group {} has no meaning",
                    resource.binding, resource.group
                ),
            )
            .at(at));
        };
        bindings.push(Binding {
            group: resource.group,
            binding: resource.binding,
            source,
        });
    }
    bindings.sort_by_key(|b| (b.group, b.binding));
    // The writer emits the first entry point of the stage named `main`, so
    // no other may keep that name; renaming in place keeps the indices
    // `validated.info` is keyed by.
    for (i, point) in module.entry_points.iter_mut().enumerate() {
        point.name = if i == entry {
            "main".to_owned()
        } else {
            format!("pomme_unused_{i}")
        };
    }
    let point = &module.entry_points[entry];
    let (stage, workgroup_size) = (point.stage, point.workgroup_size);
    let options = naga::back::spv::Options {
        flags: naga::back::spv::WriterFlags::LABEL_VARYINGS,
        fake_missing_bindings: false,
        binding_map: module
            .global_variables
            .iter()
            .filter_map(|(_, g)| g.binding.as_ref())
            .map(|b| {
                (
                    *b,
                    naga::back::spv::BindingInfo {
                        descriptor_set: b.group,
                        binding: b.binding,
                        binding_array_size: None,
                    },
                )
            })
            .collect(),
        bounds_check_policies: naga::proc::BoundsCheckPolicies {
            index: naga::proc::BoundsCheckPolicy::Restrict,
            buffer: naga::proc::BoundsCheckPolicy::ReadZeroSkipWrite,
            image_load: naga::proc::BoundsCheckPolicy::ReadZeroSkipWrite,
            ..Default::default()
        },
        force_loop_bounding: true,
        ..Default::default()
    };
    let pipeline = naga::back::spv::PipelineOptions {
        shader_stage: stage,
        entry_point: "main".to_owned(),
    };
    let spirv = naga::back::spv::write_vec(&module, &validated.info, &options, Some(&pipeline))
        .map_err(|e| {
            Diagnostic::new(
                "E0302",
                composed.unmangle(&format!("SPIR-V generation failed: {e}")),
            )
            .at(at)
        })?;
    Ok(ShaderModule {
        label,
        stage: match stage {
            naga::ShaderStage::Vertex => Stage::Vertex,
            naga::ShaderStage::Compute => Stage::Compute,
            _ => Stage::Fragment,
        },
        spirv: spirv.into(),
        bindings,
        push_constants,
        workgroup_size,
    })
}

/// The scalar kind and component count of a fragment output type.
fn shape(module: &naga::Module, ty: naga::Handle<naga::Type>) -> Option<(naga::ScalarKind, u32)> {
    match module.types[ty].inner {
        naga::TypeInner::Scalar(s) => Some((s.kind, 1)),
        naga::TypeInner::Vector { size, scalar } => Some((scalar.kind, size as u32)),
        _ => None,
    }
}

/// The `@location` outputs of a function result: (location, type).
fn outputs(
    module: &naga::Module,
    result: &naga::FunctionResult,
) -> Vec<(u32, naga::Handle<naga::Type>)> {
    if let Some(naga::Binding::Location { location, .. }) = result.binding {
        return vec![(location, result.ty)];
    }
    match &module.types[result.ty].inner {
        naga::TypeInner::Struct { members, .. } => members
            .iter()
            .filter_map(|m| match m.binding {
                Some(naga::Binding::Location { location, .. }) => Some((location, m.ty)),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    }
}

/// E0408: one `f32` output per color target, with as many components as
/// the target has channels, and no other. Returns the mismatches.
pub fn check_outputs(
    module: &naga::Module,
    result: Option<&naga::FunctionResult>,
    targets: &[(String, Format)],
) -> Vec<String> {
    let outputs: Vec<_> = result.map(|r| outputs(module, r)).unwrap_or_default();
    let mut problems = Vec::new();
    for (location, (name, format)) in targets.iter().enumerate() {
        let components = format.components();
        let expected = match components {
            1 => "f32".to_owned(),
            n => format!("vec{n}<f32>"),
        };
        match outputs.iter().find(|(l, _)| *l == location as u32) {
            None => problems.push(format!(
                "`@location({location})` is missing; target `{name}` ({}) takes {expected}",
                format.name()
            )),
            Some((_, ty)) => {
                let found = shape(module, *ty);
                // A shader may write more channels than the target keeps,
                // as `vec4f` into `r8unorm`.
                let fits = found
                    .is_some_and(|(kind, n)| kind == naga::ScalarKind::Float && n >= components);
                if !fits {
                    problems.push(format!(
                        "`@location({location})` is `{}`; target `{name}` ({}) takes {expected}",
                        crate::shader_diagnostic::type_name(module, *ty),
                        format.name()
                    ));
                }
            }
        }
    }
    for (location, _) in &outputs {
        if *location as usize >= targets.len() {
            problems.push(format!(
                "`@location({location})` has no color target; the pass has {}",
                targets.len()
            ));
        }
    }
    problems
}
