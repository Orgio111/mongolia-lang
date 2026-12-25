//! Stable standard operation identifiers and type signatures, shared by the verifier and frontend.
use super::{error, Error, Span, Type};
use Type::*;
pub const COLLECTION_LIMIT: usize = 4096;
macro_rules! operations {
    ($( $id:literal $op:ident $($name:literal)? ($n:literal) ),+ $(,)?)=>{
        #[derive(Clone,Copy,Debug,PartialEq,Eq)]
        #[repr(u8)]
        pub enum Builtin { $($op=$id),+ }
        impl Builtin {
            pub fn from_id(id:usize)->Option<Self>{Some(match id{$($id=>Self::$op,)+ _=>return None})}
            pub fn named(name:&str)->Option<Self>{Some(match name{$($($name=>Self::$op,)?)+ _=>return None})}
            pub fn arity(self)->usize{match self{$(Self::$op=>$n,)+}}
        }
    }
}
operations! {
0 ArrayLiteral "" (0),
1 Vector "std::collections::vector" (1),
2 Push "std::collections::push" (2),
3 Get "std::collections::get" (2),
4 Length "std::collections::len" (1),
5 Range "std::collections::range" (1),
6 Fold "std::collections::sum" (1),
7 MapNew "std::collections::map" (0),
8 Put "std::collections::put" (3),
9 Lookup "std::collections::lookup" (2),
10 SetNew "std::collections::set" (0),
11 Insert "std::collections::insert" (2),
12 Contains "std::collections::contains" (2),
13 SomeInt "std::error::some" (1),
14 NoneInt "std::error::none" (0),
15 Unwrap "std::error::unwrap_or" (2),
16 OkInt "std::error::ok" (1),
17 ErrInt "std::error::err" (1),
18 IsOk "std::error::is_ok" (1),
19 Recover "std::error::recover" (2),
20 Chars "std::string::chars" (1),
21 Bytes "std::string::bytes" (1),
22 Transpose "std::tensor::transpose" (1),
23 Sum "std::tensor::sum" (1),
24 Rows "std::tensor::rows" (1),
25 Cols "std::tensor::cols" (1),
26 IsSome "std::error::is_some" (1),
27 CheckedDiv "std::error::checked_div" (2),
28 ErrorCode "std::error::code" (1),
29 Assert "std::core::assert" (1),
30 AdFill (2),
31 AdCell (2),
32 Exp "std::math::exp" (1),
33 Log "std::math::log" (1),
34 Sqrt "std::math::sqrt" (1),
35 HwAvx2 "std::hardware::avx2" (0),
36 HwFma "std::hardware::fma" (0),
37 HwAvxVnni "std::hardware::avx_vnni" (0),
38 HwCores "std::hardware::cores" (0),
39 HwGpuName "std::hardware::gpu_name" (0),
40 HwNvcc "std::hardware::nvcc" (0),
41 Rank "std::tensor::rank" (1),
42 Dim "std::tensor::dim" (2),
43 Reshape "std::tensor::reshape" (2),
44 View "std::tensor::view" (3),
45 TensorGet "std::tensor::get" (2),
46 Set "std::tensor::set" (3),
47 Numel "std::tensor::numel" (1),
48 Dyn "std::tensor::dyn" (1),
49 ByteAt "std::string::byte_at" (2),
50 StrMap "std::collections::str_map" (0),
51 ByteVec "std::collections::byte_vec" (0),
52 ToBytes "std::collections::bytes" (1),
53 FromBytes "std::string::from_bytes" (1),
54 Args "std::process::args" (0),
55 Exit "std::process::exit" (1),
56 ReadFile "std::io::read_file" (1),
57 WriteFile "std::io::write_file" (2),
58 SetAt "std::collections::set_at" (3),
59 Append "std::collections::append" (2),
60 Slice "std::collections::slice" (3),
61 FileExists "std::fs::exists" (1),
62 RemoveFile "std::fs::remove" (1),
63 MakeDir "std::fs::mkdir" (1),
64 MonotonicNs "std::time::monotonic_ns" (0),
65 UnixMs "std::time::unix_ms" (0),
66 OsRandom "std::random::entropy_i64" (0),
67 BitExtract "std::bits::extract" (3),
68 BitSliceTail "std::bits::slice_from" (2),
69 MemStack "std::mem::stack" (0),
70 MemArena "std::mem::arena" (0),
71 MemHeap "std::mem::heap" (0),
72 MemGpu "std::mem::gpu" (0),
73 MemRam "std::mem::ram" (0),
74 MemAllocVec "std::mem::alloc_vec" (2),
75 SimdSplat4 "std::simd::splat4" (1),
76 SimdVec4 "std::simd::vec4" (4),
77 SimdDot "std::simd::dot" (2),
78 SimdSum "std::simd::sum" (1),
79 SimdFma "std::simd::fma" (3),
80 ChanNew "std::sync::channel" (0),
81 ChanSend "std::sync::send" (2),
82 ChanRecv "std::sync::recv" (1),
83 ChanClose "std::sync::close" (1),
84 JsonValidate "std::json::validate" (1),
85 JsonGetI64 "std::json::get_i64" (2),
86 JsonGetStr "std::json::get_str" (2),
87 AiRenderPrompt "std::ai::render_prompt" (3),
88 StopGrad "std::ad::freeze" (1),
89 Sha256 "std::crypto::sha256" (1),
90 Sha512 "std::crypto::sha512" (1),
91 HmacSha256 "std::crypto::hmac_sha256" (2),
92 Ed25519Sign "std::crypto::ed25519_sign" (2),
93 Ed25519Verify "std::crypto::ed25519_verify" (3),
94 Ed25519Pubkey "std::crypto::ed25519_pubkey" (1)
}
impl Builtin {
    pub fn result(self, args: &[Type], span: Span) -> Result<Type, Error> {
        use Builtin::*;
        let ty = match (self, args) {
            (Assert, [Bool]) | (Exit, [I64]) | (ChanClose, [ChannelI64]) => Unit,
            (MemStack | MemArena | MemHeap | MemGpu | MemRam, []) => Allocator,
            (MemAllocVec, [Allocator, I64]) => VectorI64,
            (SimdSplat4, [F64]) | (SimdVec4, [F64, F64, F64, F64]) => Simd(4),
            (SimdDot, [Simd(a), Simd(b)]) if a == b => F64,
            (SimdSum, [Simd(_)]) => F64,
            (SimdFma, [Simd(a), Simd(b), Simd(c)]) if a == b && b == c => Simd(*a),
            (ChanNew, []) => ChannelI64,
            (ChanSend, [ChannelI64, I64])
            | (JsonValidate, [String])
            | (Ed25519Verify, [String, String, String]) => Bool,
            (ChanRecv, [ChannelI64]) | (JsonGetI64, [String, String]) => OptionI64,
            (JsonGetStr, [String, String])
            | (AiRenderPrompt, [String, String, String])
            | (Sha256 | Sha512 | Ed25519Pubkey, [String])
            | (HmacSha256 | Ed25519Sign, [String, String]) => String,
            (StopGrad, [F64]) => F64,
            (StopGrad, [Tensor(r, c)]) => Tensor(*r, *c),
            (StopGrad, [TensorDyn]) => TensorDyn,
            (StrMap, []) | (Put, [MapStrI64, String, I64]) => MapStrI64,
            (Lookup, [MapStrI64, String])
            | (Get, [VectorU8, I64])
            | (BitExtract, [VectorU8, I64, I64]) => OptionI64,
            (BitSliceTail, [VectorU8, I64]) => VectorU8,
            (Length, [MapStrI64 | VectorU8]) => I64,
            (ByteVec | Args, [])
            | (ToBytes, [VectorI64])
            | (Push, [VectorU8, I64])
            | (SetAt, [VectorU8, I64, I64])
            | (Append, [VectorU8, VectorU8])
            | (Slice, [VectorU8, I64, I64])
            | (ReadFile, [String]) => VectorU8,
            (FromBytes, [VectorU8]) => String,
            (WriteFile, [String, VectorU8]) | (FileExists | RemoveFile | MakeDir, [String]) => Bool,
            (MonotonicNs | UnixMs | OsRandom, []) => I64,
            (ArrayLiteral, x) if x.len() <= COLLECTION_LIMIT && x.iter().all(|t| *t == I64) => {
                Array(x.len())
            }
            (Vector, [Array(_)])
            | (Push, [VectorI64, I64])
            | (SetAt, [VectorI64, I64, I64])
            | (Append, [VectorI64, VectorI64])
            | (Slice, [VectorI64, I64, I64])
            | (Range, [I64]) => VectorI64,
            (Get, [VectorI64 | Array(_), I64])
            | (Lookup, [MapI64, I64])
            | (ByteAt, [String, I64])
            | (SomeInt, [I64])
            | (NoneInt, []) => OptionI64,
            (Length, [Array(_) | VectorI64 | MapI64 | SetI64])
            | (Fold, [VectorI64 | Array(_)])
            | (Recover, [ResultI64, I64])
            | (Unwrap, [OptionI64, I64])
            | (Bytes | Chars, [String])
            | (Rows | Cols, [Tensor(..) | TensorDyn]) => I64,
            (Rank | Numel, [TensorDyn]) => I64,
            (Dim, [TensorDyn, I64]) => I64,
            (Reshape, [TensorDyn, TensorDyn]) => TensorDyn,
            (View, [TensorDyn, I64, I64]) => TensorDyn,
            (TensorGet, [TensorDyn, I64]) => F64,
            (Set, [TensorDyn, I64, F64]) => TensorDyn,
            (Dyn, [Tensor(..)]) => TensorDyn,
            (MapNew, []) | (Put, [MapI64, I64, I64]) => MapI64,
            (SetNew, []) | (Insert, [SetI64, I64]) => SetI64,
            (Contains, [SetI64, I64])
            | (IsOk, [ResultI64])
            | (IsSome, [OptionI64])
            | (HwAvx2 | HwFma | HwAvxVnni | HwNvcc, []) => Bool,
            (CheckedDiv, [I64, I64]) | (OkInt | ErrInt, [I64]) => ResultI64,
            (ErrorCode, [ResultI64]) => OptionI64,
            (Transpose, [Tensor(r, c)]) => Tensor(*c, *r),
            (Transpose, [TensorDyn]) => TensorDyn,
            (Exp | Log | Sqrt, [F64]) => F64,
            (Sum, [Tensor(..) | TensorDyn]) | (AdCell, [Tensor(..) | TensorDyn, I64]) => F64,
            (HwCores, []) => I64,
            (HwGpuName, []) => String,
            (AdFill, [Tensor(r, c), F64]) => Tensor(*r, *c),
            (AdFill, [TensorDyn, F64]) => TensorDyn,
            _ => {
                return Err(error(
                    span,
                    "E_TYPE",
                    format!("invalid argument types for {self:?}"),
                ))
            }
        };
        Ok(ty)
    }
}
