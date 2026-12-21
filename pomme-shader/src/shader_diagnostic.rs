//! Source-level descriptions of naga validation failures.
use naga::valid::{CallError, EntryPointError, ExpressionError, FunctionError, ValidationError};
use naga::{Expression, Function, Handle, Module, Type, TypeInner};

use crate::diagnostic::Diagnostic;
use crate::wgsl::Composed;

/// Spell a module type using WGSL names rather than arena handles.
pub(crate) fn type_name(module: &Module, ty: Handle<Type>) -> String {
    module.types[ty]
        .name
        .clone()
        .unwrap_or_else(|| inner_name(module, &module.types[ty].inner))
}

/// Spell structural types, including the pointee of assignment destinations.
fn inner_name(module: &Module, inner: &TypeInner) -> String {
    let scalar = |s: naga::Scalar| match (s.kind, s.width) {
        (naga::ScalarKind::Bool, _) => "bool",
        (naga::ScalarKind::Uint, 8) => "u64",
        (naga::ScalarKind::Uint, _) => "u32",
        (naga::ScalarKind::Sint, 8) => "i64",
        (naga::ScalarKind::Sint, _) => "i32",
        (naga::ScalarKind::Float, 2) => "f16",
        (naga::ScalarKind::Float, 8) => "f64",
        (naga::ScalarKind::Float, _) => "f32",
        (naga::ScalarKind::AbstractInt, _) => "abstract-int",
        (naga::ScalarKind::AbstractFloat, _) => "abstract-float",
    };
    match inner {
        TypeInner::Scalar(s) => scalar(*s).into(),
        TypeInner::Vector { size, scalar: s } => format!("vec{}<{}>", *size as u8, scalar(*s)),
        TypeInner::Matrix {
            columns,
            rows,
            scalar: s,
        } => format!("mat{}x{}<{}>", *columns as u8, *rows as u8, scalar(*s)),
        TypeInner::Pointer { base, .. } => type_name(module, *base),
        TypeInner::ValuePointer {
            size, scalar: s, ..
        } => size.map_or_else(
            || scalar(*s).into(),
            |n| format!("vec{}<{}>", n as u8, scalar(*s)),
        ),
        TypeInner::Array { base, size, .. } => match size {
            naga::ArraySize::Constant(n) => format!("array<{}, {}>", type_name(module, *base), n),
            _ => format!("array<{}>", type_name(module, *base)),
        },
        TypeInner::Atomic(s) => format!("atomic<{}>", scalar(*s)),
        TypeInner::Struct { .. } => "struct".into(),
        TypeInner::Sampler { comparison } => if *comparison {
            "sampler_comparison"
        } else {
            "sampler"
        }
        .into(),
        TypeInner::Image { .. } => "texture".into(),
        _ => "opaque type".into(),
    }
}

/// Resolve an expression even when the validator has rejected its statement.
fn expression_type(module: &Module, function: &Function, expression: Handle<Expression>) -> String {
    if let Expression::Splat { value, .. } = function.expressions[expression]
        && function.expressions.get_span(expression) == function.expressions.get_span(value)
    {
        return expression_type(module, function, value);
    }
    let mut types = naga::front::Typifier::new();
    let context = naga::proc::ResolveContext::with_locals(
        module,
        &function.local_variables,
        &function.arguments,
    );
    match types.grow(expression, &function.expressions, &context) {
        Ok(()) => inner_name(module, types.get(expression, &module.types)),
        Err(_) => "unresolved type".into(),
    }
}

/// Prefer the source expression, preserving variable and member spelling.
fn expression_name(
    composed: &Composed,
    function: &Function,
    expression: Handle<Expression>,
) -> String {
    if let Some(name) = function.named_expressions.get(&expression) {
        return composed.unmangle(name);
    }
    function
        .expressions
        .get_span(expression)
        .to_range()
        .and_then(|r| composed.text.get(r))
        .map(|s| composed.unmangle(s.trim()))
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "expression".into())
}

/// Rewrite supported validator errors without exposing naga indices.
pub(crate) fn validation(
    composed: &Composed,
    module: &Module,
    error: &ValidationError,
) -> Option<Diagnostic> {
    let (function, name, error) = match error {
        ValidationError::Function {
            handle,
            name,
            source,
        } => (&module.functions[*handle], name.as_str(), source),
        ValidationError::EntryPoint {
            name,
            stage,
            source: EntryPointError::Function(source),
        } => {
            let point = module
                .entry_points
                .iter()
                .find(|p| p.name == *name && p.stage == *stage)?;
            (&point.function, name.as_str(), source)
        }
        _ => return None,
    };
    let ty = |h| expression_type(module, function, h);
    let expr = |h| expression_name(composed, function, h);
    let (message, expression, help) = match error {
        FunctionError::InvalidReturnType {
            expression,
            expected_ty,
        } => (
            format!(
                "function `{name}` must return `{}`, but returns `{}`",
                expected_ty.map_or_else(|| "void".into(), |t| type_name(module, t)),
                expression.map_or_else(|| "void".into(), ty)
            ),
            *expression,
            None,
        ),
        FunctionError::InvalidStoreTypes { pointer, value } => (
            format!(
                "cannot assign `{}` to `{}`: expected `{}`, found `{}`",
                expr(*value),
                expr(*pointer),
                ty(*pointer),
                ty(*value)
            ),
            Some(*value),
            None,
        ),
        FunctionError::InvalidCall {
            function: callee,
            error:
                CallError::ArgumentType {
                    index,
                    required,
                    seen_expression,
                },
        } => {
            let callee = &module.functions[*callee];
            let parameter = callee
                .arguments
                .get(*index)
                .and_then(|a| a.name.as_deref())
                .unwrap_or("argument");
            (
                format!(
                    "argument {} (`{parameter}`) of `{}` expects `{}`, found `{}`",
                    index + 1,
                    callee.name.as_deref().unwrap_or("function"),
                    type_name(module, *required),
                    ty(*seen_expression)
                ),
                Some(*seen_expression),
                None,
            )
        }
        FunctionError::InvalidCall {
            function: callee,
            error: CallError::ArgumentCount { required, seen },
        } => {
            let callee = &module.functions[*callee];
            (
                format!(
                    "function `{}` expects {required} {}, found {seen}",
                    callee.name.as_deref().unwrap_or("function"),
                    if *required == 1 {
                        "argument"
                    } else {
                        "arguments"
                    }
                ),
                None,
                None,
            )
        }
        FunctionError::Expression {
            handle,
            source:
                ExpressionError::InvalidBinaryOperandTypes {
                    op,
                    lhs_expr,
                    rhs_expr,
                    ..
                },
        } => (
            format!(
                "operator `{}` cannot combine `{}` (`{}`) and `{}` (`{}`)",
                operator(*op),
                expr(*lhs_expr),
                ty(*lhs_expr),
                expr(*rhs_expr),
                ty(*rhs_expr)
            ),
            Some(*handle),
            None,
        ),
        FunctionError::NonUniformControlFlow(_, expression, _) => (
            format!(
                "`{}` in function `{name}` requires uniform control flow; this branch can differ between invocations",
                expr(*expression)
            ),
            Some(*expression),
            Some(
                "move implicit-derivative sampling outside the branch, or use `textureSampleLevel` with an explicit mip level",
            ),
        ),
        _ => return None,
    };
    let at = expression
        .and_then(|h| function.expressions.get_span(h).to_range())
        .and_then(|r| composed.span(r));
    let mut diagnostic = Diagnostic::new("E0302", composed.unmangle(&message)).at(at);
    if let Some(help) = help {
        diagnostic = diagnostic.help(help);
    }
    Some(diagnostic)
}

/// Use the WGSL operator spelling in binary operand failures.
fn operator(op: naga::BinaryOperator) -> &'static str {
    use naga::BinaryOperator as O;
    match op {
        O::Add => "+",
        O::Subtract => "-",
        O::Multiply => "*",
        O::Divide => "/",
        O::Modulo => "%",
        O::Equal => "==",
        O::NotEqual => "!=",
        O::Less => "<",
        O::LessEqual => "<=",
        O::Greater => ">",
        O::GreaterEqual => ">=",
        O::And => "&",
        O::ExclusiveOr => "^",
        O::InclusiveOr => "|",
        O::LogicalAnd => "&&",
        O::LogicalOr => "||",
        O::ShiftLeft => "<<",
        O::ShiftRight => ">>",
    }
}

/// Enforce derivative uniformity, disabled in naga 30's fragment analyzer.
pub(crate) fn sampling_uniformity(
    composed: &Composed,
    module: &Module,
    info: &naga::valid::ModuleInfo,
) -> Option<Diagnostic> {
    for (index, point) in module.entry_points.iter().enumerate() {
        if point.stage == naga::ShaderStage::Fragment {
            let check = UniformSampling {
                composed,
                module,
                info,
                followed: Default::default(),
            };
            if let Err(diagnostic) = check.block(
                &point.function,
                info.get_entry_point(index),
                &point.function.body,
                None,
                &[],
            ) {
                return Some(diagnostic);
            }
        }
    }
    None
}

/// Follow structured control flow and calls using naga's value uniformity.
struct UniformSampling<'a> {
    composed: &'a Composed,
    module: &'a Module,
    info: &'a naga::valid::ModuleInfo,
    /// Calls already followed: the callee, whether control flow had
    /// diverged, and which arguments were uniform. A call graph that
    /// reaches a function many ways is walked once per way it can differ.
    followed: std::cell::RefCell<std::collections::HashSet<Followed>>,
}

/// A call [`UniformSampling`] followed: the callee, whether control flow had
/// diverged, and which arguments were uniform.
type Followed = (Handle<Function>, bool, Vec<bool>);

/// Calls followed per argument pattern before every call is followed once
/// with all its arguments taken as varying. Patterns can multiply with each
/// call level; treating arguments as varying is conservative, never unsound.
const FOLLOWED_BUDGET: usize = 4096;

impl UniformSampling<'_> {
    /// Respect explicit WGSL diagnostic filters for derivative uniformity.
    fn uniformity_error_enabled(&self, function: &Function) -> bool {
        use naga::diagnostic_filter::{
            FilterableTriggeringRule, Severity, StandardFilterableTriggeringRule,
        };
        let mut next = function
            .diagnostic_filter_leaf
            .or(self.module.diagnostic_filter_leaf);
        while let Some(handle) = next {
            let node = &self.module.diagnostic_filters[handle];
            if node.inner.triggering_rule
                == FilterableTriggeringRule::Standard(
                    StandardFilterableTriggeringRule::DerivativeUniformity,
                )
            {
                return node.inner.new_severity == Severity::Error;
            }
            next = node.parent;
        }
        true
    }

    /// Carry divergence past conditional returns and discards into later
    /// sampling.
    fn block(
        &self,
        function: &Function,
        info: &naga::valid::FunctionInfo,
        block: &naga::Block,
        mut divergent: Option<naga::Span>,
        uniform_arguments: &[bool],
    ) -> Result<Option<naga::Span>, Diagnostic> {
        use naga::Statement as S;
        let mut exits = None;
        for statement in block.iter() {
            match statement {
                S::Emit(range) => {
                    for h in range.clone() {
                        if let Expression::ImageSample {
                            level: naga::SampleLevel::Auto | naga::SampleLevel::Bias(_),
                            ..
                        } = function.expressions[h]
                            && self.uniformity_error_enabled(function)
                            && let Some(branch) = divergent
                        {
                            return Err(Diagnostic::new("E0302", format!("`{}` requires uniform control flow; this branch can differ between invocations", expression_name(self.composed, function, h)))
                                .at(function.expressions.get_span(h).to_range().and_then(|r| self.composed.span(r)))
                                .note_at("non-uniform control flow starts here", branch.to_range().and_then(|r| self.composed.span(r)))
                                .help("move implicit-derivative sampling outside the branch, or use `textureSampleLevel` with an explicit mip level"));
                        }
                    }
                }
                S::If {
                    condition,
                    accept,
                    reject,
                } => {
                    let branch = divergent.or_else(|| {
                        varying(function, info, *condition, uniform_arguments)
                            .then(|| function.expressions.get_span(*condition))
                    });
                    let a = self.block(function, info, accept, branch, uniform_arguments)?;
                    let b = self.block(function, info, reject, branch, uniform_arguments)?;
                    divergent = divergent.or(a).or(b);
                    exits = exits.or(a).or(b);
                }
                S::Switch { selector, cases } => {
                    let branch = divergent.or_else(|| {
                        varying(function, info, *selector, uniform_arguments)
                            .then(|| function.expressions.get_span(*selector))
                    });
                    for case in cases {
                        let exit =
                            self.block(function, info, &case.body, branch, uniform_arguments)?;
                        divergent = divergent.or(exit);
                        exits = exits.or(exit);
                    }
                }
                S::Block(body) => {
                    let exit = self.block(function, info, body, divergent, uniform_arguments)?;
                    divergent = divergent.or(exit);
                    exits = exits.or(exit);
                }
                S::Loop {
                    body,
                    continuing,
                    break_if,
                } => {
                    let exit = self.block(function, info, body, divergent, uniform_arguments)?;
                    let branch = divergent.or(exit).or_else(|| {
                        break_if.and_then(|h| {
                            varying(function, info, h, uniform_arguments)
                                .then(|| function.expressions.get_span(h))
                        })
                    });
                    self.block(function, info, continuing, branch, uniform_arguments)?;
                    // A divergent loop exit also affects later iterations.
                    if branch != divergent {
                        self.block(function, info, body, branch, uniform_arguments)?;
                    }
                    exits = exits.or(exit);
                }
                S::Call {
                    function: callee,
                    arguments,
                    ..
                } => {
                    let mut followed = self.followed.borrow_mut();
                    // Missing arguments read as varying.
                    let arguments: Vec<_> = if followed.len() < FOLLOWED_BUDGET {
                        arguments
                            .iter()
                            .map(|h| !varying(function, info, *h, uniform_arguments))
                            .collect()
                    } else {
                        Vec::new()
                    };
                    let key = (*callee, divergent.is_some(), arguments.clone());
                    if !followed.insert(key) {
                        continue;
                    }
                    drop(followed);
                    self.block(
                        &self.module.functions[*callee],
                        &self.info[*callee],
                        &self.module.functions[*callee].body,
                        divergent,
                        &arguments,
                    )?;
                }
                S::Return { .. } | S::Kill | S::Break | S::Continue => {
                    exits = exits.or(divergent);
                }
                _ => {}
            }
        }
        Ok(exits)
    }
}

/// Recover complete assignment types after WGSL's implicit-conversion parser
/// error.
pub(crate) fn assignment_types(
    composed: &Composed,
    destination: std::ops::Range<usize>,
    value: std::ops::Range<usize>,
) -> Option<(String, String)> {
    if destination.start > value.end {
        return None;
    }
    let name = composed.text.get(destination.clone())?;
    let rhs = composed.text.get(value.clone())?;
    // Both ends are char boundaries: `get` checked them.
    let prefix = format!("let pomme_diagnostic_value = {rhs}; ");
    let replacement = format!("{prefix}{name} = {name}");
    let expected_start = destination.start + prefix.len();
    let mut recovered = composed.text.clone();
    recovered.replace_range(destination.start..value.end, &replacement);
    let module = naga::front::wgsl::parse_str(&recovered).ok()?;
    for function in module
        .functions
        .iter()
        .map(|(_, f)| f)
        .chain(module.entry_points.iter().map(|p| &p.function))
    {
        let found = function
            .named_expressions
            .iter()
            .find(|(_, n)| n.as_str() == "pomme_diagnostic_value")
            .map(|(h, _)| *h);
        let expected = assignment_pointer(&function.body, expected_start);
        if let (Some(found), Some(expected)) = (found, expected) {
            return Some((
                composed.unmangle(&expression_type(&module, function, expected)),
                composed.unmangle(&expression_type(&module, function, found)),
            ));
        }
    }
    None
}

/// Find the assignment preserved by diagnostic recovery, including nested
/// blocks.
fn assignment_pointer(block: &naga::Block, position: usize) -> Option<Handle<Expression>> {
    use naga::Statement as S;
    for (statement, span) in block.span_iter() {
        if let S::Store { pointer, .. } = statement
            && span.to_range().is_some_and(|r| r.contains(&position))
        {
            return Some(*pointer);
        }
        let found = match statement {
            S::Block(body) => assignment_pointer(body, position),
            S::If { accept, reject, .. } => assignment_pointer(accept, position)
                .or_else(|| assignment_pointer(reject, position)),
            S::Switch { cases, .. } => cases
                .iter()
                .find_map(|c| assignment_pointer(&c.body, position)),
            S::Loop {
                body, continuing, ..
            } => assignment_pointer(body, position)
                .or_else(|| assignment_pointer(continuing, position)),
            _ => None,
        };
        if found.is_some() {
            return found;
        }
    }
    None
}

/// Specialize value uniformity for a helper's actual call arguments.
fn varying(
    function: &Function,
    info: &naga::valid::FunctionInfo,
    expression: Handle<Expression>,
    uniform_arguments: &[bool],
) -> bool {
    let mut memo = vec![None; function.expressions.len()];
    varying_memo(function, info, expression, uniform_arguments, &mut memo)
}

/// [`varying`], each expression decided once: expressions form a DAG, and
/// `let x1 = x0 + x0;` chains would otherwise take exponential time.
fn varying_memo(
    function: &Function,
    info: &naga::valid::FunctionInfo,
    expression: Handle<Expression>,
    uniform_arguments: &[bool],
    memo: &mut Vec<Option<bool>>,
) -> bool {
    if let Some(known) = memo[expression.index()] {
        return known;
    }
    let mut varies = |h| varying_memo(function, info, h, uniform_arguments, memo);
    let result = match &function.expressions[expression] {
        Expression::FunctionArgument(index) => !uniform_arguments
            .get(*index as usize)
            .copied()
            .unwrap_or(false),
        Expression::Binary { left, right, .. } => varies(*left) || varies(*right),
        Expression::Unary { expr, .. }
        | Expression::As { expr, .. }
        | Expression::Swizzle { vector: expr, .. }
        | Expression::Splat { value: expr, .. } => varies(*expr),
        Expression::Access { base, index } => varies(*base) || varies(*index),
        Expression::AccessIndex { base, .. } => varies(*base),
        Expression::Compose { components, .. } => components.iter().any(|h| varies(*h)),
        Expression::Select {
            condition,
            accept,
            reject,
        } => varies(*condition) || varies(*accept) || varies(*reject),
        Expression::Math {
            arg,
            arg1,
            arg2,
            arg3,
            ..
        } => [Some(*arg), *arg1, *arg2, *arg3]
            .into_iter()
            .flatten()
            .any(varies),
        _ => info[expression].uniformity.non_uniform_result.is_some(),
    };
    memo[expression.index()] = Some(result);
    result
}
