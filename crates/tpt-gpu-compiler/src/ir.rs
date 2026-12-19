use std::fmt;
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AddressSpace {
    Global,
    Shared,
    Local,
    Constant,
    Generic,
}
impl fmt::Display for AddressSpace {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Self::Global => write!(f, "global"),
            Self::Shared => write!(f, "shared"),
            Self::Local => write!(f, "local"),
            Self::Constant => write!(f, "constant"),
            Self::Generic => write!(f, "generic"),
        }
    }
}
#[derive(Debug, Clone, PartialEq)]
pub enum TypeKind {
    I1,
    I8,
    I16,
    I32,
    I64,
    F16,
    BF16,
    F32,
    F64,
    Index,
    Tensor(Vec<i64>, Box<Type>, AddressSpace),
    Vector(u32, Box<Type>),
    MemRef(Vec<i64>, Box<Type>, AddressSpace),
    Function(Vec<Type>, Vec<Type>),
    None,
}
#[derive(Debug, Clone, PartialEq)]
pub struct Type {
    pub kind: TypeKind,
}
impl Type {
    pub fn primitive(name: &str) -> Self {
        let kind = match name {
            "i1" => TypeKind::I1,
            "i8" => TypeKind::I8,
            "i16" => TypeKind::I16,
            "i32" => TypeKind::I32,
            "i64" => TypeKind::I64,
            "f16" => TypeKind::F16,
            "bf16" => TypeKind::BF16,
            "f32" => TypeKind::F32,
            "f64" => TypeKind::F64,
            "index" => TypeKind::Index,
            _ => TypeKind::None,
        };
        Type { kind }
    }
    pub fn tensor(shape: Vec<i64>, el: Type, addr: AddressSpace) -> Self {
        Type {
            kind: TypeKind::Tensor(shape, Box::new(el), addr),
        }
    }
    pub fn vector(lanes: u32, el: Type) -> Self {
        Type {
            kind: TypeKind::Vector(lanes, Box::new(el)),
        }
    }
    pub fn memref(shape: Vec<i64>, el: Type, addr: AddressSpace) -> Self {
        Type {
            kind: TypeKind::MemRef(shape, Box::new(el), addr),
        }
    }
}
impl fmt::Display for Type {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match &self.kind {
            TypeKind::I1 => write!(f, "i1"),
            TypeKind::I8 => write!(f, "i8"),
            TypeKind::I16 => write!(f, "i16"),
            TypeKind::I32 => write!(f, "i32"),
            TypeKind::I64 => write!(f, "i64"),
            TypeKind::F16 => write!(f, "f16"),
            TypeKind::BF16 => write!(f, "bf16"),
            TypeKind::F32 => write!(f, "f32"),
            TypeKind::F64 => write!(f, "f64"),
            TypeKind::Index => write!(f, "index"),
            TypeKind::Tensor(s, e, addr) => {
                let v: Vec<String> = s
                    .iter()
                    .map(|d| if *d < 0 { "*".into() } else { d.to_string() })
                    .collect();
                write!(f, "tensor<{}x{}", v.join("x"), e)?;
                if *addr != AddressSpace::Global {
                    write!(f, ", {}", addr)?;
                }
                write!(f, ">")
            }
            TypeKind::Vector(l, e) => write!(f, "vector<{}x{}>", l, e),
            TypeKind::MemRef(s, e, addr) => {
                let v: Vec<String> = s
                    .iter()
                    .map(|d| if *d < 0 { "*".into() } else { d.to_string() })
                    .collect();
                write!(f, "memref<{}x{}", v.join("x"), e)?;
                if *addr != AddressSpace::Global {
                    write!(f, ", {}", addr)?;
                }
                write!(f, ">")
            }
            TypeKind::Function(i, o) => {
                let a: Vec<String> = i.iter().map(|t| t.to_string()).collect();
                let b: Vec<String> = o.iter().map(|t| t.to_string()).collect();
                write!(f, "({}) -> ({})", a.join(", "), b.join(", "))
            }
            TypeKind::None => write!(f, "none"),
        }
    }
}
#[derive(Debug, Clone)]
pub enum OpKind {
    Addi,
    Subi,
    Muli,
    Addf,
    Subf,
    Mulf,
    And,
    Or,
    Xor,
    CmpEq,
    CmpLt,
    Load,
    Store,
    Branch,
    Return,
    Constant(String),
    Custom(String),
    Gemm,
    Quantize,
    Dequantize,
    QuantGemm,
    QuantAttention,
}

impl fmt::Display for OpKind {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            OpKind::Addi => write!(f, "addi"),
            OpKind::Subi => write!(f, "subi"),
            OpKind::Muli => write!(f, "muli"),
            OpKind::Addf => write!(f, "addf"),
            OpKind::Subf => write!(f, "subf"),
            OpKind::Mulf => write!(f, "mulf"),
            OpKind::And => write!(f, "andi"),
            OpKind::Or => write!(f, "ori"),
            OpKind::Xor => write!(f, "xori"),
            OpKind::CmpEq => write!(f, "cmpeq"),
            OpKind::CmpLt => write!(f, "cmplt"),
            OpKind::Load => write!(f, "load"),
            OpKind::Store => write!(f, "store"),
            OpKind::Branch => write!(f, "br"),
            OpKind::Return => write!(f, "return"),
            OpKind::Constant(v) => write!(f, "constant {}", v),
            OpKind::Custom(v) => write!(f, "custom {}", v),
            OpKind::Gemm => write!(f, "gemm"),
            OpKind::Quantize => write!(f, "quantize"),
            OpKind::Dequantize => write!(f, "dequantize"),
            OpKind::QuantGemm => write!(f, "quant_gemm"),
            OpKind::QuantAttention => write!(f, "quant_attention"),
        }
    }
}

/// Parse TPTIR text into a [`Region`].
///
/// Accepts the dialect written by [`emit_tptir`] (and printed by
/// `Region`'s `Display`), namely:
///
/// ```text
/// module {
///   func.func @name(%0: memref<*xf32>, %3: i32) attributes {tptir.kernel} {
///     ^entry:
///       %10 = tptir.mulf(%0, %1) : (f32, f32) -> f32
///       tptir.return %10
///   }
/// }
/// ```
///
/// The `module`/`func.func` wrapper is optional, and `#`/`;`/`//` lines are
/// comments. Every other line must be a recognised construct: an unknown
/// operation, a branch successor, or an unparseable type is an error that
/// names the line. Nothing is dropped silently.
pub fn parse_assembly(source: &str) -> Result<Region, String> {
    let mut region = Region::new();
    let mut current: Option<Block> = None;
    // Arguments declared on `func.func` attach to the first block.
    let mut pending_args: Vec<Value> = Vec::new();
    let mut names = SsaNames::new();

    for (idx, raw) in source.lines().enumerate() {
        let lineno = idx + 1;
        let line = raw.trim();
        if line.is_empty()
            || line.starts_with('#')
            || line.starts_with(';')
            || line.starts_with("//")
            || line == "module {"
            || line == "}"
        {
            continue;
        }
        let err = |msg: String| format!("line {lineno}: {msg}");

        if let Some(rest) = line.strip_prefix("func.func @") {
            if !region.blocks.is_empty() || current.is_some() {
                return Err(err("nested or repeated func.func is not supported".into()));
            }
            pending_args = parse_func_args(rest, &mut names).map_err(err)?;
            continue;
        }
        if line.starts_with('^') {
            let label = line
                .strip_suffix(':')
                .and_then(|l| l.strip_prefix('^'))
                .ok_or_else(|| err(format!("malformed block label '{line}'")))?;
            if let Some(b) = current.take() {
                region.blocks.push(b);
            }
            let mut b = Block::new(label);
            if region.blocks.is_empty() {
                b.arguments = std::mem::take(&mut pending_args);
            }
            current = Some(b);
            continue;
        }
        let op = parse_operation(line, &mut names).map_err(err)?;
        let block = current.get_or_insert_with(|| {
            let mut b = Block::new("entry");
            b.arguments = std::mem::take(&mut pending_args);
            b
        });
        block.operations.push(op);
    }
    if let Some(b) = current.take() {
        region.blocks.push(b);
    }
    if region.blocks.is_empty() {
        return Err("no blocks or operations found".into());
    }
    Ok(region)
}

/// Parse the part of a `func.func @` line after the `@`:
/// `name(%0: memref<*xf32>, %3: i32) attributes {...} {`.
fn parse_func_args(rest: &str, names: &mut SsaNames) -> Result<Vec<Value>, String> {
    let open = rest
        .find('(')
        .ok_or_else(|| "func.func is missing '('".to_string())?;
    if !rest.trim_end().ends_with('{') {
        return Err("func.func must end its header with '{'".into());
    }
    let close = find_matching(rest, open, '(', ')')
        .ok_or_else(|| "func.func argument list is not closed".to_string())?;
    let args = &rest[open + 1..close];
    if args.trim().is_empty() {
        return Ok(vec![]);
    }
    split_top_level(args)
        .iter()
        .map(|a| {
            let (id, ty) = a
                .trim()
                .split_once(':')
                .ok_or_else(|| format!("argument '{a}' is missing a type"))?;
            Ok(Value::new(names.id(id)?, parse_type(ty)?))
        })
        .collect()
}

/// Parse one operation line:
/// `[%N = ]tptir.name[(%a, %b)] [: signature]` (`tptir.br` may take bare
/// operands; `tptir.constant VALUE : TYPE` takes a literal).
fn parse_operation(line: &str, names: &mut SsaNames) -> Result<Operation, String> {
    let (result_id, body) = match line.strip_prefix('%') {
        Some(_) => {
            let (lhs, rhs) = line
                .split_once(" = ")
                .ok_or_else(|| format!("expected '%N = ...' in '{line}'"))?;
            (Some(names.id(lhs.trim())?), rhs.trim())
        }
        None => (None, line),
    };
    let body = body
        .strip_prefix("tptir.")
        .ok_or_else(|| format!("unrecognised line '{line}' (expected a tptir operation)"))?;
    let name_end = body
        .find(|c: char| c == '(' || c.is_whitespace())
        .unwrap_or(body.len());
    let name = &body[..name_end];
    let mut rest = body[name_end..].trim();

    if name == "constant" {
        let (value, ty) = rest
            .split_once(':')
            .ok_or_else(|| format!("tptir.constant needs ': TYPE' in '{line}'"))?;
        let mut op = Operation::new(OpKind::Constant(value.trim().to_string()));
        op.result_type = Some(parse_type(ty)?);
        op.result_id = result_id;
        return Ok(op);
    }

    let kind = match name {
        "addi" => OpKind::Addi,
        "subi" => OpKind::Subi,
        "muli" => OpKind::Muli,
        "addf" => OpKind::Addf,
        "subf" => OpKind::Subf,
        "mulf" => OpKind::Mulf,
        "andi" => OpKind::And,
        "ori" => OpKind::Or,
        "xori" => OpKind::Xor,
        "cmpeq" => OpKind::CmpEq,
        "cmplt" => OpKind::CmpLt,
        "load" => OpKind::Load,
        "store" => OpKind::Store,
        "br" => OpKind::Branch,
        "return" => OpKind::Return,
        "gemm" => OpKind::Gemm,
        "quantize" => OpKind::Quantize,
        "dequantize" => OpKind::Dequantize,
        "quant_gemm" => OpKind::QuantGemm,
        "quant_attention" => OpKind::QuantAttention,
        other => {
            return Err(format!(
                "unsupported operation 'tptir.{other}' (not in the TPTIR compiler's op set)"
            ))
        }
    };

    if kind_is_branch_successor(&kind, rest) {
        return Err("branch successors ('^label') are not supported yet".into());
    }

    let mut op = Operation::new(kind);
    if rest.starts_with('(') {
        let close = find_matching(rest, 0, '(', ')')
            .ok_or_else(|| format!("unclosed operand list in '{line}'"))?;
        op.operands = parse_operands(&rest[1..close], names)?;
        rest = rest[close + 1..].trim();
    } else if matches!(op.kind, OpKind::Branch | OpKind::Return)
        && !rest.is_empty()
        && !rest.starts_with(':')
    {
        let end = rest.find(':').unwrap_or(rest.len());
        op.operands = parse_operands(rest[..end].trim(), names)?;
        rest = rest[end..].trim();
    }

    if let Some(sig) = rest.strip_prefix(':') {
        let sig = sig.trim();
        let result = match sig.rfind("->") {
            Some(pos) => sig[pos + 2..].trim(),
            None => sig,
        };
        if result.is_empty() {
            return Err(format!("missing result type in '{line}'"));
        }
        if result != "()" {
            op.result_type = Some(parse_type(result)?);
        }
    } else if !rest.is_empty() {
        return Err(format!("unexpected text '{rest}' in '{line}'"));
    }
    op.result_id = result_id;
    Ok(op)
}

fn kind_is_branch_successor(kind: &OpKind, rest: &str) -> bool {
    matches!(kind, OpKind::Branch) && rest.trim_start().starts_with('^')
}

fn parse_operands(list: &str, names: &mut SsaNames) -> Result<Vec<Value>, String> {
    if list.trim().is_empty() {
        return Ok(vec![]);
    }
    list.split(',')
        .map(|s| {
            let id = names.id(s.trim())?;
            Ok(Value::new(id, Type::primitive("none")))
        })
        .collect()
}

/// First id handed out to named SSA values (`%in`). Numeric names (`%10`)
/// keep their own value, so the two ranges cannot collide in practice.
const NAMED_SSA_BASE: u64 = 1 << 32;

/// Symbol table for SSA names. `%N` maps to `N`; `%name` gets a fresh id the
/// first time it is seen, so every use of one name resolves to one value.
struct SsaNames {
    named: std::collections::HashMap<String, u64>,
    next: u64,
}

impl SsaNames {
    fn new() -> Self {
        SsaNames {
            named: std::collections::HashMap::new(),
            next: NAMED_SSA_BASE,
        }
    }

    fn id(&mut self, s: &str) -> Result<u64, String> {
        let name = s
            .trim()
            .strip_prefix('%')
            .ok_or_else(|| format!("expected an SSA value like '%0' or '%in', found '{s}'"))?;
        if name.is_empty()
            || !name
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.')
        {
            return Err(format!("invalid SSA value name '{}'", s.trim()));
        }
        if let Ok(n) = name.parse::<u64>() {
            return Ok(n);
        }
        if let Some(id) = self.named.get(name) {
            return Ok(*id);
        }
        let id = self.next;
        self.next += 1;
        self.named.insert(name.to_string(), id);
        Ok(id)
    }
}

/// Parse a TPTIR type: a primitive, `memref<...>`, `tensor<...>`, or
/// `vector<NxT>`.
pub fn parse_type(s: &str) -> Result<Type, String> {
    let s = s.trim();
    match s {
        "i1" | "i8" | "i16" | "i32" | "i64" | "f16" | "bf16" | "f32" | "f64" | "index" => {
            return Ok(Type::primitive(s))
        }
        "none" => {
            return Ok(Type {
                kind: TypeKind::None,
            })
        }
        _ => {}
    }
    if let Some(inner) = s.strip_prefix("vector<").and_then(|r| r.strip_suffix('>')) {
        let (lanes, elem) = inner
            .split_once('x')
            .ok_or_else(|| format!("malformed vector type '{s}'"))?;
        let lanes: u32 = lanes
            .trim()
            .parse()
            .map_err(|_| format!("malformed vector lane count in '{s}'"))?;
        return Ok(Type::vector(lanes, parse_type(elem)?));
    }
    for (prefix, is_memref) in [("memref<", true), ("tensor<", false)] {
        if let Some(inner) = s.strip_prefix(prefix).and_then(|r| r.strip_suffix('>')) {
            let (dims_and_elem, space) = match inner.rsplit_once(',') {
                Some((head, sp)) => (head.trim(), parse_address_space(sp.trim())?),
                None => (inner.trim(), AddressSpace::Global),
            };
            let (dims, elem) = parse_dims_and_elem(dims_and_elem)
                .ok_or_else(|| format!("malformed shape in type '{s}'"))?;
            let elem = parse_type(elem)?;
            return Ok(if is_memref {
                Type::memref(dims, elem, space)
            } else {
                Type::tensor(dims, elem, space)
            });
        }
    }
    Err(format!("unknown type '{s}'"))
}

/// Split `*x16x32xf32` into dims `[-1, 16, 32]` and element `f32`. Element
/// names may contain 'x' (`index`), so only leading digit or `*` segments are
/// consumed as dimensions.
fn parse_dims_and_elem(s: &str) -> Option<(Vec<i64>, &str)> {
    let mut dims = Vec::new();
    let mut rest = s;
    loop {
        if let Some(r) = rest.strip_prefix("*x") {
            dims.push(-1);
            rest = r;
            continue;
        }
        let n = rest.bytes().take_while(|b| b.is_ascii_digit()).count();
        if n > 0 && rest[n..].starts_with('x') {
            dims.push(rest[..n].parse().ok()?);
            rest = &rest[n + 1..];
            continue;
        }
        break;
    }
    if rest.is_empty() {
        None
    } else {
        Some((dims, rest))
    }
}

fn parse_address_space(s: &str) -> Result<AddressSpace, String> {
    match s {
        "global" => Ok(AddressSpace::Global),
        "shared" => Ok(AddressSpace::Shared),
        "local" => Ok(AddressSpace::Local),
        "constant" => Ok(AddressSpace::Constant),
        "generic" => Ok(AddressSpace::Generic),
        other => Err(format!("unknown address space '{other}'")),
    }
}

/// Index of the delimiter closing the one at `open`, respecting nesting.
fn find_matching(s: &str, open: usize, lo: char, hi: char) -> Option<usize> {
    let mut depth = 0usize;
    for (i, c) in s.char_indices().skip_while(|(i, _)| *i < open) {
        if c == lo {
            depth += 1;
        } else if c == hi {
            depth -= 1;
            if depth == 0 {
                return Some(i);
            }
        }
    }
    None
}

/// Split on commas that are not inside `<...>` or `(...)`.
fn split_top_level(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let (mut depth, mut start) = (0i32, 0usize);
    for (i, c) in s.char_indices() {
        match c {
            '<' | '(' => depth += 1,
            '>' | ')' => depth -= 1,
            ',' if depth == 0 => {
                out.push(&s[start..i]);
                start = i + 1;
            }
            _ => {}
        }
    }
    out.push(&s[start..]);
    out
}
#[derive(Debug, Clone)]
pub struct Value {
    pub id: u64,
    pub typ: Type,
}
impl Value {
    pub fn new(id: u64, typ: Type) -> Self {
        Value { id, typ }
    }
}
#[derive(Debug, Clone)]
pub struct Operation {
    pub kind: OpKind,
    pub operands: Vec<Value>,
    pub result_type: Option<Type>,
    pub result_id: Option<u64>,
}
impl Operation {
    pub fn new(kind: OpKind) -> Self {
        Operation {
            kind,
            operands: vec![],
            result_type: None,
            result_id: None,
        }
    }
    pub fn display(&self) -> String {
        match &self.kind {
            OpKind::Addi => "addi",
            OpKind::Subi => "subi",
            OpKind::Muli => "muli",
            OpKind::Addf => "addf",
            OpKind::Subf => "subf",
            OpKind::Mulf => "mulf",
            OpKind::And => "andi",
            OpKind::Or => "ori",
            OpKind::Xor => "xori",
            OpKind::CmpEq => "cmpeq",
            OpKind::CmpLt => "cmplt",
            OpKind::Load => "load",
            OpKind::Store => "store",
            OpKind::Branch => "br",
            OpKind::Return => "return",
            OpKind::Constant(v) => return format!("constant {}", v),
            OpKind::Gemm => "gemm",
            OpKind::Quantize => "quantize",
            OpKind::Dequantize => "dequantize",
            OpKind::QuantGemm => "quant_gemm",
            OpKind::QuantAttention => "quant_attention",
            _ => "custom",
        }
        .to_string()
    }
}
#[derive(Debug, Clone)]
pub struct Block {
    pub label: String,
    pub operations: Vec<Operation>,
    pub arguments: Vec<Value>,
}
impl Block {
    pub fn new(label: &str) -> Self {
        Block {
            label: label.to_string(),
            operations: vec![],
            arguments: vec![],
        }
    }
}
#[derive(Debug, Clone)]
pub struct Region {
    pub blocks: Vec<Block>,
}
impl Default for Region {
    fn default() -> Self {
        Self::new()
    }
}
impl Region {
    pub fn new() -> Self {
        Region { blocks: vec![] }
    }
}
impl fmt::Display for Region {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        for b in &self.blocks {
            writeln!(f, "^{}:", b.label)?;
            for op in &b.operations {
                writeln!(f, "  {}", format_operation(op))?;
            }
        }
        Ok(())
    }
}

/// Supported element types for kernel templates.
#[derive(Debug, Clone, Copy, PartialEq, Hash, Eq)]
pub enum ElemType {
    F32,
    F16,
    BF16,
    I32,
}

impl ElemType {
    pub fn name(self) -> &'static str {
        match self {
            ElemType::F32 => "f32",
            ElemType::F16 => "f16",
            ElemType::BF16 => "bf16",
            ElemType::I32 => "i32",
        }
    }
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "f32" => Some(ElemType::F32),
            "f16" => Some(ElemType::F16),
            "bf16" => Some(ElemType::BF16),
            "i32" => Some(ElemType::I32),
            _ => None,
        }
    }
    pub fn zero(self) -> String {
        match self {
            ElemType::F32 => "0.0".to_string(),
            ElemType::F16 => "0.0".to_string(),
            ElemType::BF16 => "0.0".to_string(),
            ElemType::I32 => "0".to_string(),
        }
    }
}

/// A kernel variant: template name + element type + shape parameters.
#[derive(Debug, Clone, PartialEq, Hash, Eq)]
pub struct KernelVariant {
    pub name: String,
    pub elem: ElemType,
    pub shape_params: Vec<i64>,
}

impl KernelVariant {
    pub fn dispatch_key(&self) -> String {
        let ss = self
            .shape_params
            .iter()
            .map(|s| s.to_string())
            .collect::<Vec<_>>()
            .join("x");
        format!("{}_{}_{}", self.name, self.elem.name(), ss)
    }
}

/// Generated variant record: the variant metadata and its TPTIR text.
#[derive(Debug, Clone)]
pub struct GeneratedKernel {
    pub variant: KernelVariant,
    pub tptir_text: String,
    pub entry_name: String,
}

/// TPTIR assembly operation kinds produced by the TPTIR text emitter.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TptirOp {
    Addi,
    Subi,
    Muli,
    Addf,
    Subf,
    Mulf,
    And,
    Or,
    Xor,
    CmpEq,
    CmpLt,
    Load,
    Store,
    Branch,
    Return,
    Constant,
    Custom,
    Gemm,
    Quantize,
    Dequantize,
    QuantGemm,
    QuantAttention,
}

impl TptirOp {
    pub fn name(self) -> &'static str {
        match self {
            TptirOp::Addi => "addi",
            TptirOp::Subi => "subi",
            TptirOp::Muli => "muli",
            TptirOp::Addf => "addf",
            TptirOp::Subf => "subf",
            TptirOp::Mulf => "mulf",
            TptirOp::And => "andi",
            TptirOp::Or => "ori",
            TptirOp::Xor => "xori",
            TptirOp::CmpEq => "cmpeq",
            TptirOp::CmpLt => "cmplt",
            TptirOp::Load => "load",
            TptirOp::Store => "store",
            TptirOp::Branch => "br",
            TptirOp::Return => "return",
            TptirOp::Constant => "constant",
            TptirOp::Custom => "custom",
            TptirOp::Gemm => "gemm",
            TptirOp::Quantize => "quantize",
            TptirOp::Dequantize => "dequantize",
            TptirOp::QuantGemm => "quant_gemm",
            TptirOp::QuantAttention => "quant_attention",
        }
    }
}

/// Map a Rust-IR `OpKind` to its TPTIR textual operation name.
pub fn opkind_to_tptir(op: &OpKind) -> TptirOp {
    match op {
        OpKind::Addi => TptirOp::Addi,
        OpKind::Subi => TptirOp::Subi,
        OpKind::Muli => TptirOp::Muli,
        OpKind::Addf => TptirOp::Addf,
        OpKind::Subf => TptirOp::Subf,
        OpKind::Mulf => TptirOp::Mulf,
        OpKind::And => TptirOp::And,
        OpKind::Or => TptirOp::Or,
        OpKind::Xor => TptirOp::Xor,
        OpKind::CmpEq => TptirOp::CmpEq,
        OpKind::CmpLt => TptirOp::CmpLt,
        OpKind::Load => TptirOp::Load,
        OpKind::Store => TptirOp::Store,
        OpKind::Branch => TptirOp::Branch,
        OpKind::Return => TptirOp::Return,
        OpKind::Constant(_) => TptirOp::Constant,
        OpKind::Custom(_) => TptirOp::Custom,
        OpKind::Gemm => TptirOp::Gemm,
        OpKind::Quantize => TptirOp::Quantize,
        OpKind::Dequantize => TptirOp::Dequantize,
        OpKind::QuantGemm => TptirOp::QuantGemm,
        OpKind::QuantAttention => TptirOp::QuantAttention,
    }
}

/// Canonical set of supported kernel template names.
pub const KERNEL_TEMPLATES: &[&str] = &[
    "vector_add",
    "matmul",
    "softmax",
    "flash_attention",
    "conv_bn_relu",
    "conv3d",
    "layer_norm",
    "batch_norm",
    "group_norm",
];

/// Emit TPTIR textual assembly from a Region (spec v1.0 section 7.1).
pub fn emit_tptir(region: &Region, entry_name: &str, kernel_attrs: &[(String, String)]) -> String {
    let mut out = String::new();
    out.push_str(&format!("module {{\n  func.func @{}", entry_name));
    if let Some(entry) = region.blocks.first() {
        if !entry.arguments.is_empty() {
            let args: Vec<String> = entry
                .arguments
                .iter()
                .map(|v| format!("%{}: {}", v.id, v.typ))
                .collect();
            out.push_str(&format!("({})", args.join(", ")));
        }
    }
    out.push_str(" attributes {tptir.kernel");
    for (k, v) in kernel_attrs {
        out.push_str(&format!(", {} = {}", k, v));
    }
    out.push_str("} {\n");
    for block in &region.blocks {
        out.push_str(&format!("    ^{}:\n", block.label));
        for op in &block.operations {
            out.push_str(&format!("      {}\n", format_operation(op)));
        }
    }
    out.push_str("  }\n}\n");
    out
}

/// Format one operation as TPTIR text: `[%N = ]tptir.name(%a, %b) : sig`.
/// This is the single source for both [`emit_tptir`] and `Region`'s
/// `Display`, and [`parse_assembly`] reads exactly this form back.
pub fn format_operation(op: &Operation) -> String {
    let lhs = match op.result_id {
        Some(id) => format!("%{} = ", id),
        None => String::new(),
    };
    let oo = op
        .operands
        .iter()
        .map(|v| format!("%{}", v.id))
        .collect::<Vec<_>>()
        .join(", ");
    let ty = op
        .result_type
        .as_ref()
        .map(|t| t.to_string())
        .unwrap_or_default();
    let to = opkind_to_tptir(&op.kind);
    let body = match &to {
        TptirOp::Addi
        | TptirOp::Subi
        | TptirOp::Muli
        | TptirOp::Addf
        | TptirOp::Subf
        | TptirOp::Mulf
        | TptirOp::And
        | TptirOp::Or
        | TptirOp::Xor => format!("tptir.{}({}) : (i32, i32) -> {}", to.name(), oo, ty),
        TptirOp::CmpEq | TptirOp::CmpLt => {
            format!("tptir.{}({}) : (i32, i32) -> i1", to.name(), oo)
        }
        TptirOp::Load => format!("tptir.load({})", oo),
        TptirOp::Store => format!("tptir.store({})", oo),
        TptirOp::Branch => format!("tptir.br {}", oo),
        TptirOp::Return => {
            if oo.is_empty() {
                String::from("tptir.return")
            } else {
                format!("tptir.return {}", oo)
            }
        }
        TptirOp::Constant => {
            let val = match &op.kind {
                OpKind::Constant(v) => v.clone(),
                _ => String::from("0"),
            };
            format!("tptir.constant {} : {}", val, ty)
        }
        TptirOp::Custom => {
            let name = match &op.kind {
                OpKind::Custom(n) => n.clone(),
                _ => String::from("custom"),
            };
            if ty.is_empty() {
                format!("tptir.{}({})", name, oo)
            } else {
                format!("tptir.{}({}) : {}", name, oo, ty)
            }
        }
        TptirOp::Gemm
        | TptirOp::Quantize
        | TptirOp::Dequantize
        | TptirOp::QuantGemm
        | TptirOp::QuantAttention => {
            if ty.is_empty() {
                format!("tptir.{}({})", to.name(), oo)
            } else {
                format!("tptir.{}({}) : {}", to.name(), oo, ty)
            }
        }
    };
    format!("{lhs}{body}")
}

/// Build a single-block `Region` from a high-level kernel description.
pub fn build_kernel_region(
    name: &str,
    elem: ElemType,
    _shape_params: &[i64],
) -> Result<Region, String> {
    let mut region = Region::new();
    let mut block = Block::new("entry");
    block.arguments.push(Value::new(
        0,
        Type::memref(vec![-1], Type::primitive(elem.name()), AddressSpace::Global),
    ));
    block.arguments.push(Value::new(
        1,
        Type::memref(vec![-1], Type::primitive(elem.name()), AddressSpace::Global),
    ));
    block.arguments.push(Value::new(
        2,
        Type::memref(vec![-1], Type::primitive(elem.name()), AddressSpace::Global),
    ));
    block.arguments.push(Value::new(3, Type::primitive("i32")));
    match name {
        "vector_add" => {
            let mut op = Operation::new(OpKind::Addf);
            op.operands.push(block.arguments[0].clone());
            op.operands.push(block.arguments[1].clone());
            op.result_type = Some(Type::primitive(elem.name()));
            op.result_id = Some(10);
            block.operations.push(op);
            let mut ret = Operation::new(OpKind::Return);
            ret.operands
                .push(Value::new(10, Type::primitive(elem.name())));
            block.operations.push(ret);
        }
        "softmax" | "flash_attention" | "conv_bn_relu" | "conv3d" | "layer_norm" | "batch_norm"
        | "group_norm" => {
            let mut op = Operation::new(OpKind::Mulf);
            op.operands.push(block.arguments[0].clone());
            op.operands.push(block.arguments[1].clone());
            op.result_type = Some(Type::primitive(elem.name()));
            op.result_id = Some(10);
            block.operations.push(op);
            let mut ret = Operation::new(OpKind::Return);
            ret.operands
                .push(Value::new(10, Type::primitive(elem.name())));
            block.operations.push(ret);
        }
        "matmul" => {
            let mut op = Operation::new(OpKind::Mulf);
            op.operands.push(block.arguments[0].clone());
            op.operands.push(block.arguments[1].clone());
            op.result_type = Some(Type::primitive(elem.name()));
            op.result_id = Some(10);
            block.operations.push(op);
            let mut acc = Operation::new(OpKind::Addf);
            acc.operands
                .push(Value::new(10, Type::primitive(elem.name())));
            acc.operands.push(block.arguments[2].clone());
            acc.result_type = Some(Type::primitive(elem.name()));
            acc.result_id = Some(11);
            block.operations.push(acc);
            let mut ret = Operation::new(OpKind::Return);
            ret.operands
                .push(Value::new(11, Type::primitive(elem.name())));
            block.operations.push(ret);
        }
        _ => return Err(format!("Unknown kernel template: {}", name)),
    }
    region.blocks.push(block);
    Ok(region)
}

#[cfg(test)]
mod parser_tests {
    use super::*;

    fn kinds(r: &Region) -> Vec<String> {
        r.blocks
            .iter()
            .flat_map(|b| b.operations.iter().map(|o| format!("{:?}", o.kind)))
            .collect()
    }

    #[test]
    fn emitted_templates_round_trip_without_dropping_ops() {
        for name in ["vector_add", "matmul", "softmax"] {
            let region = build_kernel_region(name, ElemType::F32, &[256]).unwrap();
            let text = emit_tptir(&region, name, &[]);
            let parsed = parse_assembly(&text).unwrap_or_else(|e| panic!("{name}: {e}\n{text}"));
            assert_eq!(parsed.blocks.len(), 1, "{name}");
            assert_eq!(parsed.blocks[0].arguments.len(), 4, "{name}");
            assert_eq!(
                kinds(&parsed),
                kinds(&region),
                "{name}: ops dropped or changed"
            );
        }
    }

    #[test]
    fn display_output_reparses_with_result_ids() {
        let region = build_kernel_region("matmul", ElemType::F32, &[64]).unwrap();
        let reparsed = parse_assembly(&region.to_string()).unwrap();
        assert_eq!(kinds(&reparsed), kinds(&region));
        let ids: Vec<Option<u64>> = reparsed.blocks[0]
            .operations
            .iter()
            .map(|o| o.result_id)
            .collect();
        assert_eq!(ids, vec![Some(10), Some(11), None]);
    }

    #[test]
    fn native_compile_output_keeps_operations() {
        let region = build_kernel_region("vector_add", ElemType::F32, &[8]).unwrap();
        let out = crate::compile_native(&emit_tptir(&region, "k", &[]), "tptisa").unwrap();
        assert!(out.contains("%10 = tptir.addf("), "{out}");
        assert!(out.contains("tptir.return %10"), "{out}");
    }

    #[test]
    fn unknown_operation_is_an_error_with_line_number() {
        let src = "^entry:\n  %1 = tptir.addi(%0, %0) : (i32, i32) -> i32\n  %2 = tptir.divf(%1, %1) : (f32, f32) -> f32\n";
        let err = parse_assembly(src).unwrap_err();
        assert!(err.starts_with("line 3:"), "{err}");
        assert!(err.contains("tptir.divf"), "{err}");
    }

    #[test]
    fn unrecognised_line_is_an_error() {
        let err = parse_assembly("^entry:\n  hello world\n").unwrap_err();
        assert!(err.starts_with("line 2:"), "{err}");
    }

    #[test]
    fn branch_successors_are_rejected_not_ignored() {
        let err = parse_assembly("^entry:\n  tptir.br ^bb1\n").unwrap_err();
        assert!(err.contains("successors"), "{err}");
    }

    #[test]
    fn func_arguments_attach_to_entry_block() {
        let src = "module {\n  func.func @k(%0: memref<*xf32, shared>, %1: i32) attributes {tptir.kernel} {\n    ^entry:\n      tptir.return\n  }\n}\n";
        let r = parse_assembly(src).unwrap();
        assert_eq!(r.blocks.len(), 1);
        assert_eq!(r.blocks[0].arguments.len(), 2);
        assert_eq!(
            r.blocks[0].arguments[0].typ.kind,
            TypeKind::MemRef(
                vec![-1],
                Box::new(Type::primitive("f32")),
                AddressSpace::Shared
            )
        );
    }

    #[test]
    fn named_ssa_values_resolve_consistently() {
        let src = "func.func @k(%in: memref<*xf32>) attributes {} {\n  ^entry:\n    %v = tptir.load(%in)\n    %w = tptir.mulf(%v, %v) : (f32, f32) -> f32\n    tptir.return %w\n}\n";
        let r = parse_assembly(src).unwrap();
        let ops = &r.blocks[0].operations;
        let arg = r.blocks[0].arguments[0].id;
        assert_eq!(ops[0].operands[0].id, arg);
        assert_eq!(ops[1].operands[0].id, ops[0].result_id.unwrap());
        assert_eq!(ops[2].operands[0].id, ops[1].result_id.unwrap());
    }

    #[test]
    fn parse_type_handles_shapes_and_names_containing_x() {
        assert_eq!(
            parse_type("tensor<16x16xf16>").unwrap(),
            Type::tensor(vec![16, 16], Type::primitive("f16"), AddressSpace::Global)
        );
        assert_eq!(
            parse_type("memref<*xindex>").unwrap(),
            Type::memref(vec![-1], Type::primitive("index"), AddressSpace::Global)
        );
        assert_eq!(
            parse_type("vector<32xf32>").unwrap(),
            Type::vector(32, Type::primitive("f32"))
        );
        assert!(parse_type("quux").is_err());
    }
}
