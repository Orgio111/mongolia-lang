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
    });
    if let Type::Tensor(r, c) = t {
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
            _ => return Err(invalid("unknown type")),
        })
    }
}
macro_rules! opcodes{
    ($($tag:literal => $op:ident $(($($arg:ident),+))?),+ $(,)?)=>{
        fn put_op(out:&mut Vec<u8>,op:Op)->Result<(),Error>{match op{$(Op::$op $(($($arg),+))?=>{out.push($tag);$($(word(out,$arg)?;)+)?}),+}Ok(())}
        fn get_op(r:&mut Reader<'_>)->Result<Op,Error>{Ok(match r.byte()?{$($tag=>Op::$op $(($({let $arg=r.word()?;$arg}),+))?),+, _=>return Err(invalid("unknown opcode"))})}
    }
}
opcodes! {
0=>Statement,1=>Enter(depth),2=>Const(index),3=>Local(slot),4=>Bind,5=>Drop,6=>Print,7=>Neg,8=>I64,9=>F64,10=>Add,11=>Sub,12=>Mul,13=>Div,14=>Matmul,15=>Tensor(rows,cols),16=>Call(function,depth),17=>Eq,18=>Lt,19=>Not,20=>And,21=>Jump(target),22=>Branch(yes,no),23=>Return,24=>UnitReturn,25=>EnterConst(depth,index),
}
impl Executable {
    pub fn encode(&self) -> Result<Vec<u8>, Error> {
        let m = &self.0;
        let mut out = MAGIC.to_vec();
        word(&mut out, m.entry)?;
        word(&mut out, m.constants.len())?;
        let mut items = m.constants.len() + m.functions.len();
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
                Literal::Bool(x) => out.extend_from_slice(&[3, u8::from(*x)]),
                Literal::Text(x) => {
                    out.push(4);
                    word(&mut out, x.len())?;
                    out.extend_from_slice(x.as_bytes());
                }
            }
        }
        word(&mut out, m.functions.len())?;
        for f in &m.functions {
            items += f.params.len() + f.blocks.len();
            word(&mut out, f.params.len())?;
            for ty in &f.params {
                put_type(&mut out, ty)?;
            }
            put_type(&mut out, &f.result)?;
            word(&mut out, f.blocks.len())?;
            for b in &f.blocks {
                items += b.len();
                word(&mut out, b.len())?;
                for i in b {
                    word(&mut out, i.span.start)?;
                    word(&mut out, i.span.end)?;
                    put_op(&mut out, i.op)?;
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
        if r.take(6)? != MAGIC {
            return Err(invalid("unknown bytecode magic or version"));
        }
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
                        op: get_op(&mut r)?,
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
        Self::new(Module {
            entry,
            constants,
            functions,
        })
    }
}
