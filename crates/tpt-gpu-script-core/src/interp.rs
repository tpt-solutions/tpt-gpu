//! CPU interpreter for `@test` functions (`tpt test`).
//!
//! TPT Script has no executable backend yet, so this module evaluates the AST
//! directly on the host. It covers the subset that unit-style tests need and
//! fails with an explicit "not supported" error for anything else. It never
//! guesses at semantics.
//!
//! Supported:
//! - literals (int, float, bool), `[..]` vector literals (1-D f32 tensors)
//! - `let`, `return`, expression statements
//! - arithmetic, comparison, logical operators; elementwise on vectors
//! - user function calls (positional arguments only)
//! - `tpt.add`, `tpt.sub`, `tpt.mul`, `tpt.div`, `tpt.mul_scalar`, `tpt.relu`,
//!   `tpt.zeros`; `.len()` and `.sum()` on vectors
//! - `assert(cond[, message])` and `assert_close(actual, expected, tolerance)`
//!
//! Not supported (reported as errors): `if`, `for`, `while`, `break`,
//! `continue`, strings, indexing, field access, named arguments, ranges.
//!
//! Functions annotated `@requires_gpu` are skipped, because they cannot be
//! verified without hardware.

use std::collections::HashMap;

use crate::ast::{
    Annotation, BinOp, Block, CallArg, Expr, ExprKind, FunctionDecl, Item, Program, Stmt, UnOp,
};

const MAX_CALL_DEPTH: usize = 256;

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Int(i64),
    Float(f64),
    Bool(bool),
    Vector(Vec<f64>),
    /// String literals, used for assertion messages.
    Str(String),
    Unit,
}

impl std::fmt::Display for Value {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Value::Int(i) => write!(f, "{i}"),
            Value::Float(x) => write!(f, "{x}"),
            Value::Bool(b) => write!(f, "{b}"),
            Value::Vector(v) => write!(f, "{v:?}"),
            Value::Str(s) => write!(f, "{s}"),
            Value::Unit => write!(f, "()"),
        }
    }
}

/// Outcome of one `@test` function.
#[derive(Debug, Clone, PartialEq)]
pub enum Outcome {
    Passed,
    Failed(String),
    Skipped(String),
}

#[derive(Debug, Clone, PartialEq)]
pub struct TestResult {
    pub name: String,
    pub outcome: Outcome,
}

/// Run every `@test` function in `program` and return one result per test, in
/// source order.
pub fn run_tests(program: &Program) -> Vec<TestResult> {
    let interp = Interp::new(program);
    program
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Function(f) if has_annotation(&f.annotations, "test") => Some(f),
            _ => None,
        })
        .map(|f| {
            let outcome = if has_annotation(&f.annotations, "requires_gpu") {
                Outcome::Skipped("requires GPU; cannot run on the host interpreter".into())
            } else {
                match interp.call_user(f, Vec::new(), 0) {
                    Ok(_) => Outcome::Passed,
                    Err(msg) => Outcome::Failed(msg),
                }
            };
            TestResult {
                name: f.name.clone(),
                outcome,
            }
        })
        .collect()
}

fn has_annotation(annotations: &[Annotation], name: &str) -> bool {
    annotations.iter().any(|a| a.name == name)
}

/// Result of evaluating a block: fell off the end, or hit `return`.
enum Flow {
    Normal,
    Return(Value),
}

struct Interp<'a> {
    functions: HashMap<&'a str, &'a FunctionDecl>,
}

impl<'a> Interp<'a> {
    fn new(program: &'a Program) -> Self {
        let functions = program
            .items
            .iter()
            .filter_map(|item| match item {
                Item::Function(f) => Some((f.name.as_str(), f)),
                _ => None,
            })
            .collect();
        Interp { functions }
    }

    fn call_user(&self, f: &FunctionDecl, args: Vec<Value>, depth: usize) -> Result<Value, String> {
        if depth > MAX_CALL_DEPTH {
            return Err(format!("call depth exceeded in `{}`", f.name));
        }
        if args.len() != f.params.len() {
            return Err(format!(
                "`{}` expects {} argument(s), got {}",
                f.name,
                f.params.len(),
                args.len()
            ));
        }
        let mut env: Vec<HashMap<String, Value>> = vec![HashMap::new()];
        for (param, value) in f.params.iter().zip(args) {
            env[0].insert(param.name.clone(), value);
        }
        match self.eval_block(&f.body, &mut env, depth)? {
            Flow::Return(v) => Ok(v),
            Flow::Normal => Ok(Value::Unit),
        }
    }

    fn eval_block(
        &self,
        block: &Block,
        env: &mut Vec<HashMap<String, Value>>,
        depth: usize,
    ) -> Result<Flow, String> {
        env.push(HashMap::new());
        let result = self.eval_stmts(block, env, depth);
        env.pop();
        result
    }

    fn eval_stmts(
        &self,
        block: &Block,
        env: &mut Vec<HashMap<String, Value>>,
        depth: usize,
    ) -> Result<Flow, String> {
        for stmt in &block.stmts {
            match stmt {
                Stmt::Let(l) => {
                    let v = self.eval(&l.value, env, depth)?;
                    env.last_mut()
                        .expect("scope stack is never empty")
                        .insert(l.name.clone(), v);
                }
                Stmt::Return(r) => {
                    let v = match &r.value {
                        Some(e) => self.eval(e, env, depth)?,
                        None => Value::Unit,
                    };
                    return Ok(Flow::Return(v));
                }
                Stmt::Expr(e) => {
                    self.eval(e, env, depth)?;
                }
                Stmt::Break(_) | Stmt::Continue(_) => {
                    return Err("`break`/`continue` are not supported by `tpt test`".into());
                }
            }
        }
        Ok(Flow::Normal)
    }

    fn lookup(&self, name: &str, env: &[HashMap<String, Value>]) -> Option<Value> {
        env.iter().rev().find_map(|scope| scope.get(name).cloned())
    }

    fn eval(
        &self,
        expr: &Expr,
        env: &mut Vec<HashMap<String, Value>>,
        depth: usize,
    ) -> Result<Value, String> {
        match &expr.kind {
            ExprKind::IntLit(i) => Ok(Value::Int(*i)),
            ExprKind::FloatLit(x) => Ok(Value::Float(*x)),
            ExprKind::BoolLit(b) => Ok(Value::Bool(*b)),
            ExprKind::StringLit(s) => Ok(Value::Str(s.clone())),
            ExprKind::Ident(name) => self
                .lookup(name, env)
                .ok_or_else(|| format!("unknown name `{name}`")),
            ExprKind::ArrayLit(items) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    out.push(as_f64(&self.eval(item, env, depth)?)?);
                }
                Ok(Value::Vector(out))
            }
            ExprKind::Paren(inner) => self.eval(inner, env, depth),
            ExprKind::BinaryOp { op, left, right } => {
                let l = self.eval(left, env, depth)?;
                let r = self.eval(right, env, depth)?;
                binary(op, &l, &r)
            }
            ExprKind::UnaryOp { op, operand } => {
                let v = self.eval(operand, env, depth)?;
                unary(op, v)
            }
            ExprKind::MethodCall {
                expr: receiver,
                method,
                args,
            } => {
                let values = self.eval_args(args, env, depth)?;
                if matches!(&receiver.kind, ExprKind::Ident(n) if n == "tpt") {
                    tpt_builtin(method, &values)
                } else {
                    let recv = self.eval(receiver, env, depth)?;
                    let mut all = vec![recv];
                    all.extend(values);
                    tpt_builtin(method, &all)
                }
            }
            ExprKind::Call { callee, args } => {
                let name = match &callee.kind {
                    ExprKind::Ident(n) => n.as_str(),
                    _ => return Err("only named function calls are supported".into()),
                };
                let values = self.eval_args(args, env, depth)?;
                match name {
                    "assert" => builtin_assert(&values),
                    "assert_close" => builtin_assert_close(&values),
                    _ => match self.functions.get(name) {
                        Some(f) => self.call_user(f, values, depth + 1),
                        None => Err(format!("unknown function `{name}`")),
                    },
                }
            }
            ExprKind::If { .. } => Err("`if` is not supported by `tpt test` yet".into()),
            ExprKind::For { .. } => Err("`for` is not supported by `tpt test` yet".into()),
            ExprKind::While { .. } => Err("`while` is not supported by `tpt test` yet".into()),
            ExprKind::Block(_) => Err("block expressions are not supported by `tpt test`".into()),
            ExprKind::Index { .. } => Err("indexing is not supported by `tpt test` yet".into()),
            ExprKind::FieldAccess { .. } => {
                Err("field access is not supported by `tpt test` yet".into())
            }
        }
    }

    fn eval_args(
        &self,
        args: &[CallArg],
        env: &mut Vec<HashMap<String, Value>>,
        depth: usize,
    ) -> Result<Vec<Value>, String> {
        args.iter()
            .map(|arg| match arg {
                CallArg::Positional(e) => self.eval(e, env, depth),
                CallArg::Named { name, .. } => Err(format!(
                    "named argument `{name}=` is not supported by `tpt test`"
                )),
            })
            .collect()
    }
}

fn as_f64(v: &Value) -> Result<f64, String> {
    match v {
        Value::Int(i) => Ok(*i as f64),
        Value::Float(x) => Ok(*x),
        other => Err(format!("expected a number, got {other}")),
    }
}

fn as_bool(v: &Value) -> Result<bool, String> {
    match v {
        Value::Bool(b) => Ok(*b),
        other => Err(format!("expected a bool, got {other}")),
    }
}

fn elementwise(l: &Value, r: &Value, f: impl Fn(f64, f64) -> f64) -> Result<Value, String> {
    match (l, r) {
        (Value::Vector(a), Value::Vector(b)) => {
            if a.len() != b.len() {
                return Err(format!(
                    "shape mismatch: vectors of length {} and {}",
                    a.len(),
                    b.len()
                ));
            }
            Ok(Value::Vector(
                a.iter().zip(b).map(|(x, y)| f(*x, *y)).collect(),
            ))
        }
        (Value::Vector(a), s) => {
            let s = as_f64(s)?;
            Ok(Value::Vector(a.iter().map(|x| f(*x, s)).collect()))
        }
        (s, Value::Vector(b)) => {
            let s = as_f64(s)?;
            Ok(Value::Vector(b.iter().map(|y| f(s, *y)).collect()))
        }
        _ => unreachable!("elementwise called without a vector operand"),
    }
}

fn is_vector(v: &Value) -> bool {
    matches!(v, Value::Vector(_))
}

fn binary(op: &BinOp, l: &Value, r: &Value) -> Result<Value, String> {
    match op {
        BinOp::And | BinOp::Or => {
            let (a, b) = (as_bool(l)?, as_bool(r)?);
            Ok(Value::Bool(if *op == BinOp::And { a && b } else { a || b }))
        }
        BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Gt | BinOp::Le | BinOp::Ge => {
            if is_vector(l) || is_vector(r) {
                return Err("comparison of vectors is not supported; use assert_close".into());
            }
            if let (Value::Bool(a), Value::Bool(b)) = (l, r) {
                return match op {
                    BinOp::Eq => Ok(Value::Bool(a == b)),
                    BinOp::Ne => Ok(Value::Bool(a != b)),
                    _ => Err("ordering of bools is not supported".into()),
                };
            }
            let (a, b) = (as_f64(l)?, as_f64(r)?);
            Ok(Value::Bool(match op {
                BinOp::Eq => a == b,
                BinOp::Ne => a != b,
                BinOp::Lt => a < b,
                BinOp::Gt => a > b,
                BinOp::Le => a <= b,
                _ => a >= b,
            }))
        }
        BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod => {
            if is_vector(l) || is_vector(r) {
                let f: fn(f64, f64) -> f64 = match op {
                    BinOp::Add => |a, b| a + b,
                    BinOp::Sub => |a, b| a - b,
                    BinOp::Mul => |a, b| a * b,
                    BinOp::Div => |a, b| a / b,
                    _ => return Err("`%` is not supported on vectors".into()),
                };
                return elementwise(l, r, f);
            }
            // Scalars: integer arithmetic stays integral, anything with a float becomes float.
            if let (Value::Int(a), Value::Int(b)) = (l, r) {
                return match op {
                    BinOp::Add => Ok(Value::Int(a.wrapping_add(*b))),
                    BinOp::Sub => Ok(Value::Int(a.wrapping_sub(*b))),
                    BinOp::Mul => Ok(Value::Int(a.wrapping_mul(*b))),
                    BinOp::Div | BinOp::Mod if *b == 0 => Err("integer division by zero".into()),
                    BinOp::Div => Ok(Value::Int(a / b)),
                    _ => Ok(Value::Int(a % b)),
                };
            }
            let (a, b) = (as_f64(l)?, as_f64(r)?);
            Ok(Value::Float(match op {
                BinOp::Add => a + b,
                BinOp::Sub => a - b,
                BinOp::Mul => a * b,
                BinOp::Div => a / b,
                _ => a % b,
            }))
        }
        BinOp::Range | BinOp::RangeEq => Err("ranges are not supported by `tpt test`".into()),
    }
}

fn unary(op: &UnOp, v: Value) -> Result<Value, String> {
    match (op, v) {
        (UnOp::Neg, Value::Int(i)) => Ok(Value::Int(-i)),
        (UnOp::Neg, Value::Float(x)) => Ok(Value::Float(-x)),
        (UnOp::Neg, Value::Vector(v)) => Ok(Value::Vector(v.into_iter().map(|x| -x).collect())),
        (UnOp::Not, Value::Bool(b)) => Ok(Value::Bool(!b)),
        (UnOp::Neg, other) => Err(format!("cannot negate {other}")),
        (UnOp::Not, other) => Err(format!("cannot apply `!` to {other}")),
    }
}

/// Built-in `tpt.*` functions. `args` are positional and already evaluated.
fn tpt_builtin(method: &str, args: &[Value]) -> Result<Value, String> {
    let arity = |n: usize| {
        if args.len() == n {
            Ok(())
        } else {
            Err(format!(
                "`tpt.{method}` expects {n} argument(s), got {}",
                args.len()
            ))
        }
    };
    match method {
        "add" | "sub" | "mul" | "div" => {
            arity(2)?;
            let f: fn(f64, f64) -> f64 = match method {
                "add" => |a, b| a + b,
                "sub" => |a, b| a - b,
                "mul" => |a, b| a * b,
                _ => |a, b| a / b,
            };
            elementwise(&args[0], &args[1], f)
        }
        "mul_scalar" => {
            arity(2)?;
            let s = as_f64(&args[1])?;
            match &args[0] {
                Value::Vector(v) => Ok(Value::Vector(v.iter().map(|x| x * s).collect())),
                other => Err(format!("`tpt.mul_scalar` expects a vector, got {other}")),
            }
        }
        "relu" => {
            arity(1)?;
            match &args[0] {
                Value::Vector(v) => Ok(Value::Vector(v.iter().map(|x| x.max(0.0)).collect())),
                Value::Float(x) => Ok(Value::Float(x.max(0.0))),
                Value::Int(i) => Ok(Value::Int((*i).max(0))),
                other => Err(format!(
                    "`tpt.relu` expects a number or vector, got {other}"
                )),
            }
        }
        "zeros" => {
            arity(1)?;
            let n = match &args[0] {
                Value::Int(n) if *n >= 0 => *n as usize,
                other => {
                    return Err(format!(
                        "`tpt.zeros` expects a non-negative int, got {other}"
                    ))
                }
            };
            Ok(Value::Vector(vec![0.0; n]))
        }
        "len" => {
            arity(1)?;
            match &args[0] {
                Value::Vector(v) => Ok(Value::Int(v.len() as i64)),
                other => Err(format!("`len` expects a vector, got {other}")),
            }
        }
        "sum" => {
            arity(1)?;
            match &args[0] {
                Value::Vector(v) => Ok(Value::Float(v.iter().sum())),
                other => Err(format!("`sum` expects a vector, got {other}")),
            }
        }
        other => Err(format!("unknown function `tpt.{other}`")),
    }
}

fn builtin_assert(args: &[Value]) -> Result<Value, String> {
    match args {
        [cond] | [cond, _] => {
            if as_bool(cond)? {
                Ok(Value::Unit)
            } else {
                let message = match args.get(1) {
                    Some(m) => m.to_string(),
                    None => "assertion failed".to_string(),
                };
                Err(message)
            }
        }
        _ => Err("`assert` expects 1 or 2 argument(s)".into()),
    }
}

fn builtin_assert_close(args: &[Value]) -> Result<Value, String> {
    let [actual, expected, tolerance] = args else {
        return Err("`assert_close` expects 3 arguments: actual, expected, tolerance".into());
    };
    let tol = as_f64(tolerance)?;
    let pairs: Vec<(f64, f64)> = match (actual, expected) {
        (Value::Vector(a), Value::Vector(b)) => {
            if a.len() != b.len() {
                return Err(format!(
                    "assert_close: length mismatch ({} vs {})",
                    a.len(),
                    b.len()
                ));
            }
            a.iter().copied().zip(b.iter().copied()).collect()
        }
        (a, b) => vec![(as_f64(a)?, as_f64(b)?)],
    };
    for (i, (a, b)) in pairs.iter().enumerate() {
        // Written so that NaN fails the check.
        let within = (a - b).abs() <= tol;
        if !within {
            return Err(format!(
                "assert_close failed at index {i}: actual {a}, expected {b}, tolerance {tol}"
            ));
        }
    }
    Ok(Value::Unit)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compile_str;

    fn run(src: &str) -> Vec<TestResult> {
        let program = compile_str(src).expect("test program should parse");
        run_tests(&program)
    }

    #[test]
    fn passing_vector_test() {
        let results = run("import tpt\n\
             @test\n\
             fn adds() {\n\
                 let a = [1.0, 2.0]\n\
                 let b = [3.0, 4.0]\n\
                 let c = tpt.add(a, b)\n\
                 assert_close(c, [4.0, 6.0], 0.0001)\n\
             }\n");
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].outcome, Outcome::Passed);
    }

    #[test]
    fn failing_assert_reports_message() {
        let results = run("@test\n\
             fn wrong() {\n\
                 assert(1 == 2, \"one is not two\")\n\
             }\n");
        assert!(matches!(&results[0].outcome, Outcome::Failed(m) if m.contains("one is not two")));
    }

    #[test]
    fn user_functions_and_return_are_evaluated() {
        let results = run("fn double(x: f32) -> f32 {\n\
                 return x * 2.0\n\
             }\n\
             @test\n\
             fn uses_helper() {\n\
                 assert(double(3.0) == 6.0)\n\
             }\n");
        assert_eq!(results[0].outcome, Outcome::Passed);
    }

    #[test]
    fn gpu_only_tests_are_skipped_not_run() {
        let results = run("@test\n\
             @requires_gpu(true)\n\
             fn needs_gpu() {\n\
                 assert(false)\n\
             }\n");
        assert!(matches!(results[0].outcome, Outcome::Skipped(_)));
    }

    #[test]
    fn unsupported_constructs_fail_explicitly() {
        let results = run("@test\n\
             fn loops() {\n\
                 for i in 0..3 {\n\
                     assert(true)\n\
                 }\n\
             }\n");
        assert!(matches!(&results[0].outcome, Outcome::Failed(m) if m.contains("not supported")));
    }

    #[test]
    fn assert_close_detects_mismatch() {
        let results = run("@test\n\
             fn off() {\n\
                 assert_close([1.0, 2.0], [1.0, 2.5], 0.01)\n\
             }\n");
        assert!(matches!(&results[0].outcome, Outcome::Failed(m) if m.contains("index 1")));
    }
}
