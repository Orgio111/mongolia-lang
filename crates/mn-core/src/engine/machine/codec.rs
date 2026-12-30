use super::*;
const MAGIC: &[u8; 6] = b"MNBC\x01\x00";
fn word(out: &mut Vec<u8>, n: usize) -> Result<(), Error> {
    out.extend_from_slice(
        &u32::try_from(n)
            .map_err(|_| invalid("operand exceeds u32"))?
            .to_le_bytes(),
    );
    Ok(())
}
fn put_type(out: &mut Vec<u8>, t: &Type) -> Result<(), Error> {
    out.push(match t {
        Type::Unit => 0,
        Type::I64 => 1,
        Type::F64 => 2,
        Type::Bool => 3,
        Type::String => 4,
        Type::Tensor(..) => 5,
        Type::Array(_) => 6,
        Type::VectorI64 => 7,
        Type::MapI64 => 8,
        Type::SetI64 => 9,
        Type::OptionI64 => 10,
        Type::ResultI64 => 11,
        Type::Data(_) => 12,
        Type::I8 => 13,
        Type::I16 => 14,
        Type::I32 => 15,
        Type::U8 => 16,
        Type::U16 => 17,
        Type::U32 => 18,
        Type::U64 => 19,
        Type::F16 => 20,
        Type::F32 => 21,
        Type::BF16 => 22,
        Type::TensorDyn => 23,
        Type::TensorBF16(..) => 24,
        Type::TensorFP16(..) => 25,
        Type::MapStrI64 => 26,
        Type::VectorU8 => 27,
        Type::Allocator => 28,
        Type::F8E4M3 => 29,
        Type::I4 => 30,
        Type::Trit => 31,
        Type::Simd(_) => 32,
        Type::ChannelI64 => 33,
        Type::Named(..) => return Err(invalid("unresolved nominal type")),
    });
    if let Type::Simd(lanes) = t {
        word(out, *lanes)?;
    }
    if let Type::Data(layout) = t {
        word(out, layout.word())?;
    }
    if let Type::Array(n) = t {
        word(out, *n)?;
    }
    if let Type::Tensor(r, c) = t {
        word(out, *r)?;
        word(out, *c)?;
    }
    if let Type::TensorBF16(r, c) = t {
        word(out, *r)?;
        word(out, *c)?;
    }
    if let Type::TensorFP16(r, c) = t {
        word(out, *r)?;
        word(out, *c)?;
    }
    Ok(())
}
struct Reader<'a> {
    bytes: &'a [u8],
    items: usize,
}
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], Error> {
        let (a, b) = self
            .bytes
            .split_at_checked(n)
            .ok_or_else(|| invalid("truncated bytecode"))?;
        self.bytes = b;
        Ok(a)
    }
    fn byte(&mut self) -> Result<u8, Error> {
        Ok(self.take(1)?[0])
    }
    fn word(&mut self) -> Result<usize, Error> {
        Ok(u32::from_le_bytes(
            self.take(4)?
                .try_into()
                .map_err(|_| invalid("invalid word"))?,
        ) as usize)
    }
    fn count(&mut self) -> Result<usize, Error> {
        let n = self.word()?;
        self.items = self
            .items
            .checked_sub(n)
            .filter(|_| n <= self.bytes.len())
            .ok_or_else(|| invalid("bytecode count exceeds limit"))?;
        Ok(n)
    }
    fn ty(&mut self) -> Result<Type, Error> {
        Ok(match self.byte()? {
            0 => Type::Unit,
            1 => Type::I64,
            2 => Type::F64,
            3 => Type::Bool,
            4 => Type::String,
            5 => Type::Tensor(self.word()?, self.word()?),
            6 => Type::Array(self.word()?),
            7 => Type::VectorI64,
            8 => Type::MapI64,
            9 => Type::SetI64,
            10 => Type::OptionI64,
            11 => Type::ResultI64,
            12 => Type::Data(
                crate::frontend::DataType::decode(self.word()?)
                    .ok_or_else(|| invalid("invalid nominal type"))?,
            ),
            13 => Type::I8,
            14 => Type::I16,
            15 => Type::I32,
            16 => Type::U8,
            17 => Type::U16,
            18 => Type::U32,
            19 => Type::U64,
            20 => Type::F16,
            21 => Type::F32,
            22 => Type::BF16,
            23 => Type::TensorDyn,
            24 => Type::TensorBF16(self.word()?, self.word()?),
            25 => Type::TensorFP16(self.word()?, self.word()?),
            26 => Type::MapStrI64,
            27 => Type::VectorU8,
            28 => Type::Allocator,
            29 => Type::F8E4M3,
            30 => Type::I4,
            31 => Type::Trit,
            32 => {
                let lanes = self.word()?;
                if !matches!(lanes, 2 | 4 | 8 | 16) {
                    return Err(invalid("invalid SIMD lane count"));
                }
                Type::Simd(lanes)
            }
            33 => Type::ChannelI64,
            _ => return Err(invalid("unknown type")),
        })
    }
}
macro_rules! opcodes{
    ($($tag:literal => $op:ident $(($($arg:ident),+))?),+ $(,)?)=>{
        fn put_basic_op(out:&mut Vec<u8>,op:Op)->Result<(),Error>{match op{$(Op::$op $(($($arg),+))?=>{out.push($tag);$($(word(out,$arg)?;)+)?}),+, Op::Data(..)=>return Err(invalid("data opcode must use versioned encoder"))}Ok(())}
        fn get_basic_op(r:&mut Reader<'_>, tag:u8)->Result<Op,Error>{Ok(match tag{$($tag=>Op::$op $(($({let $arg=r.word()?;$arg}),+))?),+, _=>return Err(invalid("unknown opcode"))})}
    }
}
opcodes! {
0=>Statement,1=>Enter(depth),2=>Const(index),3=>Local(slot),4=>Bind,5=>Drop,6=>Print,7=>Neg,8=>I64,9=>F64,10=>Add,11=>Sub,12=>Mul,13=>Div,14=>Matmul,15=>Tensor(rows,cols),16=>Call(function,depth),17=>Eq,18=>Lt,19=>Not,20=>And,21=>Jump(target),22=>Branch(yes,no),23=>Return,24=>UnitReturn,25=>EnterConst(depth,index),26=>Builtin(id,arity),28=>Case(left,right,depth),29=>TryBind,30=>Each(callback),31=>ForEnter(binder,body,exit),32=>ForNext(binder,body,exit),33=>ClearIter,34=>BindAt(slot),35=>TryBindAt(slot),36=>Unreachable,37=>Take(slot),38=>U8,39=>U16,40=>U32,41=>U64,42=>F16,43=>F32,44=>BF16,45=>I8,46=>I16,47=>I32,48=>AssignAt(slot),49=>Le,50=>Gt,51=>Ge,52=>Ne,53=>Or,54=>F8E4M3,55=>I4,56=>Trit,57=>Spawn(function,depth),
}
fn put_op(out: &mut Vec<u8>, op: Op, version: u8) -> Result<(), Error> {
    if let Op::Data(operation, layout, arity) = op {
        out.push(27);
        word(out, operation)?;
        word(out, layout)?;
        if version >= 5 {
            word(out, arity)?;
        } else if arity != 1
            || operation >= 5
            || crate::frontend::DataType::decode(layout).is_some_and(|d| d.fields > 1)
        {
            return Err(invalid("multi-field nominal operation requires MNBC 5"));
        }
        return Ok(());
    }
    put_basic_op(out, op)
}
fn get_op(r: &mut Reader<'_>, version: u8) -> Result<Op, Error> {
    let tag = r.byte()?;
    if tag == 27 {
        let operation = r.word()?;
        let layout = r.word()?;
        let arity = if version >= 5 { r.word()? } else { 1 };
        return Ok(Op::Data(operation, layout, arity));
    }
    get_basic_op(r, tag)
}
pub(super) fn format_version(m: &Module<Inst>) -> u8 {
    let mut version = 1;
    for f in &m.functions {
        if f.params.iter().chain([&f.result]).any(|t| {
            matches!(
                t,
                Type::TensorDyn | Type::TensorBF16(..) | Type::TensorFP16(..)
            )
        }) {
            version = version.max(11);
        }
        if f.params.iter().chain([&f.result]).any(|t| {
            matches!(
                t,
                Type::I8
                    | Type::I16
                    | Type::I32
                    | Type::U8
                    | Type::U16
                    | Type::U32
                    | Type::U64
                    | Type::F16
                    | Type::F32
                    | Type::BF16
            )
        }) {
            version = version.max(7);
        }
        if f.params.iter().chain([&f.result]).any(|t| {
            matches!(
                t,
                Type::Data(_)
                    | Type::Array(_)
                    | Type::VectorI64
                    | Type::MapI64
                    | Type::SetI64
                    | Type::OptionI64
                    | Type::ResultI64
            )
        }) {
            version = version.max(2);
        }
        if f.params
            .iter()
            .chain([&f.result])
            .any(|t| matches!(t, Type::Data(layout) if layout.fields > 1))
        {
            version = version.max(5);
        }
        if f.params
            .iter()
            .chain([&f.result])
            .any(|t| matches!(t, Type::MapStrI64))
        {
            version = version.max(14);
        }
        if f.params
            .iter()
            .chain([&f.result])
            .any(|t| matches!(t, Type::VectorU8))
        {
            version = version.max(15);
        }
        if f.params.iter().chain([&f.result]).any(|t| {
            matches!(
                t,
                Type::Allocator
                    | Type::F8E4M3
                    | Type::I4
                    | Type::Trit
                    | Type::Simd(_)
                    | Type::ChannelI64
            )
        }) {
            version = version.max(18);
        }
        for inst in f.blocks.iter().flatten() {
            if let Op::Builtin(id, _) = inst.op {
                use crate::frontend::Builtin::*;
                version = version.max(match crate::frontend::Builtin::from_id(id) {
                    Some(StrMap) => 14,
                    Some(ByteVec | ToBytes | FromBytes) => 15,
                    Some(Args | Exit) => 16,
                    Some(ReadFile | WriteFile) => 17,
                    Some(
                        SetAt | Append | Slice | FileExists | RemoveFile | MakeDir | MonotonicNs
                        | UnixMs | OsRandom | BitExtract | BitSliceTail | MemStack | MemArena
                        | MemHeap | MemGpu | MemRam | MemAllocVec | SimdSplat4 | SimdVec4 | SimdDot
                        | SimdSum | SimdFma | ChanNew | ChanSend | ChanRecv | ChanClose
                        | JsonValidate | JsonGetI64 | JsonGetStr | AiRenderPrompt | StopGrad,
                    ) => 18,
                    _ => 1,
                });
            }
            if matches!(inst.op, Op::F8E4M3 | Op::I4 | Op::Trit) {
                version = version.max(18);
            }
            if matches!(inst.op, Op::Spawn(..)) {
                version = version.max(19);
            }
            match inst.op {
                Op::Builtin(id, _)
                    if matches!(
                        crate::frontend::Builtin::from_id(id),
                        Some(crate::frontend::Builtin::ByteAt)
                    ) =>
                {
                    version = version.max(12);
                }
                Op::Builtin(id, _)
                    if matches!(
                        crate::frontend::Builtin::from_id(id),
                        Some(
                            crate::frontend::Builtin::Rank
                                | crate::frontend::Builtin::Dim
                                | crate::frontend::Builtin::Reshape
                                | crate::frontend::Builtin::View
                                | crate::frontend::Builtin::TensorGet
                                | crate::frontend::Builtin::Set
                                | crate::frontend::Builtin::Numel
                                | crate::frontend::Builtin::Dyn
                        )
                    ) =>
                {
                    version = version.max(11);
                }
                Op::Builtin(id, _)
                    if matches!(
                        crate::frontend::Builtin::from_id(id),
                        Some(crate::frontend::Builtin::AdFill | crate::frontend::Builtin::AdCell)
                    ) =>
                {
                    version = version.max(3);
                }
                Op::Builtin(id, _)
                    if matches!(
                        crate::frontend::Builtin::from_id(id),
                        Some(
                            crate::frontend::Builtin::Exp
                                | crate::frontend::Builtin::Log
                                | crate::frontend::Builtin::Sqrt
                        )
                    ) =>
                {
                    version = version.max(8);
                }
                Op::Builtin(id, _)
                    if matches!(
                        crate::frontend::Builtin::from_id(id),
                        Some(
                            crate::frontend::Builtin::HwAvx2
                                | crate::frontend::Builtin::HwFma
                                | crate::frontend::Builtin::HwAvxVnni
                                | crate::frontend::Builtin::HwCores
                                | crate::frontend::Builtin::HwGpuName
                                | crate::frontend::Builtin::HwNvcc
                        )
                    ) =>
                {
                    version = version.max(9);
                }
                Op::ForEnter(..)
                | Op::ForNext(..)
                | Op::ClearIter
                | Op::BindAt(..)
                | Op::TryBindAt(..)
                | Op::Unreachable => {
                    version = version.max(4);
                }
                Op::AssignAt(..) => {
                    version = version.max(10);
                }
                Op::Le | Op::Gt | Op::Ge | Op::Ne | Op::Or => {
                    version = version.max(13);
                }
                Op::Data(id, layout, arity) => {
                    version = version.max(2);
                    if arity > 1
                        || id >= 5
                        || crate::frontend::DataType::decode(layout).is_some_and(|d| d.fields > 1)
                    {
                        version = version.max(5);
                    }
                }
                Op::Builtin(..) | Op::Case(..) | Op::TryBind | Op::Each(_) => {
                    version = version.max(2);
                }
                Op::Take(_) => {
                    version = version.max(6);
                }
                Op::U8
                | Op::U16
                | Op::U32
                | Op::U64
                | Op::F16
                | Op::F32
                | Op::BF16
                | Op::I8
                | Op::I16
                | Op::I32 => {
                    version = version.max(7);
                }
                _ => {}
            }
        }
    }
    version
}
impl Executable {
    pub fn encode(&self) -> Result<Vec<u8>, Error> {
        let m = &self.0;
        let mut out = MAGIC.to_vec();
        let version = format_version(m);
        *out.get_mut(4)
            .ok_or_else(|| invalid("bytecode header is truncated"))? = version;
        word(&mut out, m.entry)?;
        word(&mut out, m.constants.len())?;
        let mut items = m
            .constants
            .len()
            .checked_add(m.functions.len())
            .ok_or_else(|| invalid("bytecode item count overflow"))?;
        for k in &m.constants {
            match k {
                Literal::Int(x) => {
                    out.push(1);
                    out.extend_from_slice(&x.to_le_bytes());
                }
                Literal::Float(x) => {
                    out.push(2);
                    out.extend_from_slice(&x.to_le_bytes());
                }
                Literal::Bool(true) => out.extend_from_slice(&[3, 1]),
                Literal::Bool(false) => out.extend_from_slice(&[3, 0]),
                Literal::Text(x) => {
                    out.push(4);
                    word(&mut out, x.len())?;
                    out.extend_from_slice(x.as_bytes());
                }
            }
        }
        word(&mut out, m.functions.len())?;
        for f in &m.functions {
            items = items
                .checked_add(f.params.len())
                .and_then(|items| items.checked_add(f.blocks.len()))
                .ok_or_else(|| invalid("bytecode item count overflow"))?;
            word(&mut out, f.params.len())?;
            for ty in &f.params {
                put_type(&mut out, ty)?;
            }
            put_type(&mut out, &f.result)?;
            word(&mut out, f.blocks.len())?;
            for b in &f.blocks {
                items = items
                    .checked_add(b.len())
                    .ok_or_else(|| invalid("bytecode item count overflow"))?;
                word(&mut out, b.len())?;
                for i in b {
                    word(&mut out, i.span.start)?;
                    word(&mut out, i.span.end)?;
                    put_op(&mut out, i.op, version)?;
                }
            }
        }
        if items > MAX_ITEMS || out.len() > MAX_BYTES {
            return Err(invalid("bytecode exceeds format limit"));
        }
        Ok(out)
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, Error> {
        if bytes.len() > MAX_BYTES {
            return Err(invalid("bytecode exceeds format limit"));
        }
        let mut r = Reader {
            bytes,
            items: MAX_ITEMS,
        };
        let header = r.take(6)?;
        let version = match header {
            b"MNBC\x01\x00" => 1,
            b"MNBC\x02\x00" => 2,
            b"MNBC\x03\x00" => 3,
            b"MNBC\x04\x00" => 4,
            b"MNBC\x05\x00" => 5,
            b"MNBC\x06\x00" => 6,
            b"MNBC\x07\x00" => 7,
            b"MNBC\x08\x00" => 8,
            b"MNBC\x09\x00" => 9,
            b"MNBC\x0a\x00" => 10,
            b"MNBC\x0b\x00" => 11,
            b"MNBC\x0c\x00" => 12,
            b"MNBC\x0d\x00" => 13,
            b"MNBC\x0e\x00" => 14,
            b"MNBC\x0f\x00" => 15,
            b"MNBC\x10\x00" => 16,
            b"MNBC\x11\x00" => 17,
            b"MNBC\x12\x00" => 18,
            b"MNBC\x13\x00" => 19,
            _ => return Err(invalid("unknown bytecode magic or version")),
        };
        let entry = r.word()?;
        let mut constants = Vec::new();
        for _ in 0..r.count()? {
            constants.push(match r.byte()? {
                1 => Literal::Int(i64::from_le_bytes(
                    r.take(8)?
                        .try_into()
                        .map_err(|_| invalid("invalid integer"))?,
                )),
                2 => Literal::Float(u64::from_le_bytes(
                    r.take(8)?
                        .try_into()
                        .map_err(|_| invalid("invalid float"))?,
                )),
                3 => Literal::Bool(match r.byte()? {
                    0 => false,
                    1 => true,
                    _ => return Err(invalid("invalid boolean")),
                }),
                4 => {
                    let n = r.word()?;
                    Literal::Text(
                        std::str::from_utf8(r.take(n)?)
                            .map_err(|_| invalid("invalid UTF-8 constant"))?
                            .to_owned(),
                    )
                }
                _ => return Err(invalid("unknown constant type")),
            });
        }
        let mut functions = Vec::new();
        for _ in 0..r.count()? {
            let mut params = Vec::new();
            for _ in 0..r.count()? {
                params.push(r.ty()?);
            }
            let result = r.ty()?;
            let mut blocks = Vec::new();
            for _ in 0..r.count()? {
                let mut b = Vec::new();
                for _ in 0..r.count()? {
                    let span = Span {
                        start: r.word()?,
                        end: r.word()?,
                    };
                    b.push(Inst {
                        op: get_op(&mut r, version)?,
                        span,
                    });
                }
                blocks.push(b);
            }
            functions.push(Function {
                params,
                result,
                blocks,
            });
        }
        if !r.bytes.is_empty() {
            return Err(invalid("trailing bytecode"));
        }
        let module = Module {
            entry,
            constants,
            functions,
        };
        let required = format_version(&module);
        if version == 3 && required < 3 {
            return Err(invalid("MNBC 3 requires a derivative primitive"));
        }
        if version == 4 && required < 4 {
            return Err(invalid("MNBC 4 requires a control flow primitive"));
        }
        if version == 5 && required < 5 {
            return Err(invalid("MNBC 5 requires a multi-field nominal primitive"));
        }
        if version == 6 && required < 6 {
            return Err(invalid("MNBC 6 requires immutable move semantics"));
        }
        if version == 7 && required < 7 {
            return Err(invalid("MNBC 7 requires an extended numeric primitive"));
        }
        if version == 8 && required < 8 {
            return Err(invalid("MNBC 8 requires a math primitive"));
        }
        if version == 9 && required < 9 {
            return Err(invalid("MNBC 9 requires a hardware primitive"));
        }
        if version == 10 && required < 10 {
            return Err(invalid("MNBC 10 requires a mutable assignment primitive"));
        }
        if version == 11 && required < 11 {
            return Err(invalid("MNBC 11 requires a dynamic tensor primitive"));
        }
        if version == 12 && required < 12 {
            return Err(invalid("MNBC 12 requires a string byte access primitive"));
        }
        if version == 13 && required < 13 {
            return Err(invalid("MNBC 13 requires an extended comparison primitive"));
        }
        if version == 14 && required < 14 {
            return Err(invalid("MNBC 14 requires a string-key map primitive"));
        }
        if version == 15 && required < 15 {
            return Err(invalid("MNBC 15 requires a byte vector primitive"));
        }
        if version == 16 && required < 16 {
            return Err(invalid("MNBC 16 requires a host IO primitive"));
        }
        if version == 17 && required < 17 {
            return Err(invalid("MNBC 17 requires a host file IO primitive"));
        }
        if version == 18 && required < 18 {
            return Err(invalid(
                "MNBC 18 requires a universal or self-host runtime primitive",
            ));
        }
        if version == 19 && required < 19 {
            return Err(invalid("MNBC 19 requires a spawn concurrency primitive"));
        }
        if required > version {
            return Err(invalid("instruction or type requires newer MNBC format"));
        }
        Self::new(module)
    }
}
