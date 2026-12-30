//! Pure safe-Rust FIPS 180-4 SHA-512 and RFC 8032 Ed25519 signing/verification.
//! Zero external dependencies and zero `unsafe` code.

const SHA512_K: [u64; 80] = [
    0x428a2f98d728ae22,
    0x7137449123ef65cd,
    0xb5c0fbcfec4d3b2f,
    0xe9b5dba58189dbbc,
    0x3956c25bf348b538,
    0x59f111f1b605d019,
    0x923f82a4af194f9b,
    0xab1c5ed5da6d8118,
    0xd807aa98a3030242,
    0x12835b0145706fbe,
    0x243185be4ee4b28c,
    0x550c7dc3d5ffb4e2,
    0x72be5d74f27b896f,
    0x80deb1fe3b1696b1,
    0x9bdc06a725c71235,
    0xc19bf174cf692694,
    0xe49b69c19ef14ad2,
    0xefbe4786384f25e3,
    0x0fc19dc68b8cd5b5,
    0x240ca1cc77ac9c65,
    0x2de92c6f592b0275,
    0x4a7484aa6ea6e483,
    0x5cb0a9dcbd41fbd4,
    0x76f988da831153b5,
    0x983e5152ee66dfab,
    0xa831c66d2db43210,
    0xb00327c898fb213f,
    0xbf597fc7beef0ee4,
    0xc6e00bf33da88fc2,
    0xd5a79147930aa725,
    0x06ca6351e003826f,
    0x142929670a0e6e70,
    0x27b70a8546d22ffc,
    0x2e1b21385c26c926,
    0x4d2c6dfc5ac42aed,
    0x53380d139d95b3df,
    0x650a73548baf63de,
    0x766a0abb3c77b2a8,
    0x81c2c92e47edaee6,
    0x92722c851482353b,
    0xa2bfe8a14cf10364,
    0xa81a664bbc423001,
    0xc24b8b70d0f89791,
    0xc76c51a30654be30,
    0xd192e819d6ef5218,
    0xd69906245565a910,
    0xf40e35855771202a,
    0x106aa07032bbd1b8,
    0x19a4c116b8d2d0c8,
    0x1e376c085141ab53,
    0x2748774cdf8eeb99,
    0x34b0bcb5e19b48a8,
    0x391c0cb3c5c95a63,
    0x4ed8aa4ae3418acb,
    0x5b9cca4f7763e373,
    0x682e6ff3d6b2b8a3,
    0x748f82ee5defb2fc,
    0x78a5636f43172f60,
    0x84c87814a1f0ab72,
    0x8cc702081a6439ec,
    0x90befffa23631e28,
    0xa4506cebde82bde9,
    0xbef9a3f7b2c67915,
    0xc67178f2e372532b,
    0xca273eceea26619c,
    0xd186b8c721c0c207,
    0xeada7dd6cde0eb1e,
    0xf57d4f7fee6ed178,
    0x06f067aa72176fba,
    0x0a637dc5a2c898a6,
    0x113f9804bef90dae,
    0x1b710b35131c471b,
    0x28db77f523047d84,
    0x32caab7b40c72493,
    0x3c9ebe0a15c9bebc,
    0x431d67c49c100d4c,
    0x4cc5d4becb3e42b6,
    0x597f299cfc657e2a,
    0x5fcb6fab3ad6faec,
    0x6c44198c4a475817,
];

/// FIPS 180-4 SHA-512 over concatenated byte slices.
pub fn sha512_slices(parts: &[&[u8]]) -> [u8; 64] {
    let mut h: [u64; 8] = [
        0x6a09e667f3bcc908,
        0xbb67ae8584caa73b,
        0x3c6ef372fe94f82b,
        0xa54ff53a5f1d36f1,
        0x510e527fade682d1,
        0x9b05688c2b3e6c1f,
        0x1f83d9abfb41bd6b,
        0x5be0cd19137e2179,
    ];
    let total_len: usize = parts.iter().map(|p| p.len()).sum();
    let mut buf = Vec::with_capacity(total_len + 144);
    for p in parts {
        buf.extend_from_slice(p);
    }
    buf.push(0x80);
    while buf.len() % 128 != 112 {
        buf.push(0);
    }
    let bit_len = (total_len as u128) * 8;
    buf.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0u64; 80];
    for chunk in buf.as_chunks::<128>().0 {
        for i in 0..16 {
            let b = &chunk[i * 8..(i + 1) * 8];
            w[i] = u64::from_be_bytes(b.try_into().unwrap());
        }
        for i in 16..80 {
            let s0 = w[i - 15].rotate_right(1) ^ w[i - 15].rotate_right(8) ^ (w[i - 15] >> 7);
            let s1 = w[i - 2].rotate_right(19) ^ w[i - 2].rotate_right(61) ^ (w[i - 2] >> 6);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..80 {
            let s1 = e.rotate_right(14) ^ e.rotate_right(18) ^ e.rotate_right(41);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA512_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(28) ^ a.rotate_right(34) ^ a.rotate_right(39);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    let mut out = [0u8; 64];
    for i in 0..8 {
        out[i * 8..(i + 1) * 8].copy_from_slice(&h[i].to_be_bytes());
    }
    out
}

pub fn sha512_bytes(data: &[u8]) -> [u8; 64] {
    sha512_slices(&[data])
}

// --- GF(2^255 - 19) radix-2^16 field elements (TweetNaCl 16-limb layout) ---

#[derive(Clone, Copy, Debug)]
struct Fe([i64; 16]);

const FE_ZERO: Fe = Fe([0; 16]);
const FE_ONE: Fe = Fe([1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);

fn fe_u64(x: u64) -> Fe {
    Fe([
        (x & 0xffff) as i64,
        ((x >> 16) & 0xffff) as i64,
        ((x >> 32) & 0xffff) as i64,
        ((x >> 48) & 0xffff) as i64,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    ])
}

fn fe_add(a: &Fe, b: &Fe) -> Fe {
    let mut o = [0i64; 16];
    for i in 0..16 {
        o[i] = a.0[i] + b.0[i];
    }
    Fe(o)
}

fn fe_sub(a: &Fe, b: &Fe) -> Fe {
    let mut o = [0i64; 16];
    for i in 0..16 {
        o[i] = a.0[i] - b.0[i];
    }
    Fe(o)
}

fn fe_carry(o: &mut [i64; 16]) {
    for i in 0..16 {
        o[i] += 1i64 << 16;
        let c = o[i] >> 16;
        if i < 15 {
            o[i + 1] += c - 1;
        } else {
            o[0] += 38 * (c - 1);
        }
        o[i] -= c << 16;
    }
}

fn fe_mul(a: &Fe, b: &Fe) -> Fe {
    let mut t = [0i64; 31];
    for i in 0..16 {
        for j in 0..16 {
            t[i + j] += a.0[i] * b.0[j];
        }
    }
    for i in 0..15 {
        t[i] += 38 * t[i + 16];
    }
    let mut o = [0i64; 16];
    o.copy_from_slice(&t[..16]);
    fe_carry(&mut o);
    fe_carry(&mut o);
    Fe(o)
}

fn fe_sq(a: &Fe) -> Fe {
    fe_mul(a, a)
}

fn fe_sel(p: &mut Fe, q: &mut Fe, b: i64) {
    let c = !(b - 1);
    for i in 0..16 {
        let t = c & (p.0[i] ^ q.0[i]);
        p.0[i] ^= t;
        q.0[i] ^= t;
    }
}

fn fe_pack(n: &Fe) -> [u8; 32] {
    let mut t = n.0;
    fe_carry(&mut t);
    fe_carry(&mut t);
    fe_carry(&mut t);
    let mut m = [0i64; 16];
    for _ in 0..2 {
        m[0] = t[0] - 0xffed;
        for i in 1..15 {
            m[i] = t[i] - 0xffff - ((m[i - 1] >> 16) & 1);
            m[i - 1] &= 0xffff;
        }
        m[15] = t[15] - 0x7fff - ((m[14] >> 16) & 1);
        let b = (m[15] >> 16) & 1;
        m[14] &= 0xffff;
        let mut ft = Fe(t);
        let mut fm = Fe(m);
        fe_sel(&mut ft, &mut fm, 1 - b);
        t = ft.0;
    }
    let mut o = [0u8; 32];
    for i in 0..16 {
        o[2 * i] = (t[i] & 0xff) as u8;
        o[2 * i + 1] = (t[i] >> 8) as u8;
    }
    o
}

fn fe_unpack(s: &[u8; 32]) -> Fe {
    let mut o = [0i64; 16];
    for i in 0..16 {
        o[i] = i64::from(s[2 * i]) + (i64::from(s[2 * i + 1]) << 8);
    }
    o[15] &= 0x7fff;
    Fe(o)
}

fn fe_inv(i: &Fe) -> Fe {
    let mut c = *i;
    for a in (0..=253).rev() {
        c = fe_sq(&c);
        if a != 2 && a != 4 {
            c = fe_mul(&c, i);
        }
    }
    c
}

fn fe_pow2523(i: &Fe) -> Fe {
    let mut c = *i;
    for a in (0..=250).rev() {
        c = fe_sq(&c);
        if a != 1 {
            c = fe_mul(&c, i);
        }
    }
    c
}

fn fe_pow_sqrt_m1() -> Fe {
    // 2^((p-1)/4) mod p where (p-1)/4 = 2^253 - 5.
    // 2^253 - 5 in binary: bits 252..=0 are all 1 except bits 2 (value 4).
    let two = fe_u64(2);
    let mut c = two;
    for a in (0..=251).rev() {
        c = fe_sq(&c);
        if a != 2 {
            c = fe_mul(&c, &two);
        }
    }
    c
}

fn fe_d() -> Fe {
    // d = -121665 / 121666 mod p
    let neg_num = fe_sub(&FE_ZERO, &fe_u64(121665));
    let den_inv = fe_inv(&fe_u64(121666));
    fe_mul(&neg_num, &den_inv)
}

fn fe_base_point() -> Point {
    // y = 4/5 mod p, x = positive (even) root of (y^2 - 1) / (d*y^2 + 1).
    let y = fe_mul(&fe_u64(4), &fe_inv(&fe_u64(5)));
    let d = fe_d();
    let y2 = fe_sq(&y);
    let num = fe_sub(&y2, &FE_ONE);
    let den = fe_add(&fe_mul(&d, &y2), &FE_ONE);
    let u = num;
    let v = den;
    let v3 = fe_mul(&fe_sq(&v), &v);
    let v7 = fe_mul(&fe_sq(&v3), &v);
    let mut x = fe_mul(&fe_mul(&u, &v3), &fe_pow2523(&fe_mul(&u, &v7)));
    let check = fe_mul(&v, &fe_sq(&x));
    if fe_pack(&check) != fe_pack(&u) {
        x = fe_mul(&x, &fe_pow_sqrt_m1());
    }
    if (fe_pack(&x)[0] & 1) == 1 {
        x = fe_sub(&FE_ZERO, &x);
    }
    Point {
        x,
        y,
        z: FE_ONE,
        t: fe_mul(&x, &y),
    }
}

#[derive(Clone, Copy, Debug)]
struct Point {
    x: Fe,
    y: Fe,
    z: Fe,
    t: Fe,
}

const POINT_ID: Point = Point {
    x: FE_ZERO,
    y: FE_ONE,
    z: FE_ONE,
    t: FE_ZERO,
};

fn pt_add(p: &Point, q: &Point, d2: &Fe) -> Point {
    let a = fe_mul(&fe_sub(&p.y, &p.x), &fe_sub(&q.y, &q.x));
    let b = fe_mul(&fe_add(&p.y, &p.x), &fe_add(&q.y, &q.x));
    let c = fe_mul(&fe_mul(&p.t, d2), &q.t);
    let d = fe_mul(&fe_add(&p.z, &p.z), &q.z);
    let e = fe_sub(&b, &a);
    let f = fe_sub(&d, &c);
    let g = fe_add(&d, &c);
    let h = fe_add(&b, &a);
    Point {
        x: fe_mul(&e, &f),
        y: fe_mul(&g, &h),
        z: fe_mul(&f, &g),
        t: fe_mul(&e, &h),
    }
}

fn pt_scalarmult(p: &Point, s: &[u8; 32]) -> Point {
    let d = fe_d();
    let d2 = fe_add(&d, &d);
    let mut acc = POINT_ID;
    for i in (0..=255).rev() {
        acc = pt_add(&acc, &acc, &d2);
        if ((s[i / 8] >> (i % 8)) & 1) == 1 {
            acc = pt_add(&acc, p, &d2);
        }
    }
    acc
}

fn pt_pack(p: &Point) -> [u8; 32] {
    let zi = fe_inv(&p.z);
    let tx = fe_mul(&p.x, &zi);
    let ty = fe_mul(&p.y, &zi);
    let mut r = fe_pack(&ty);
    r[31] ^= (fe_pack(&tx)[0] & 1) << 7;
    r
}

fn pt_unpack(s: &[u8; 32]) -> Option<Point> {
    let sign = s[31] >> 7;
    let mut y_bytes = *s;
    y_bytes[31] &= 0x7f;
    let y = fe_unpack(&y_bytes);
    // Reject non-canonical y >= p.
    if fe_pack(&y) != y_bytes {
        return None;
    }
    let d = fe_d();
    let y2 = fe_sq(&y);
    let u = fe_sub(&y2, &FE_ONE);
    let v = fe_add(&fe_mul(&d, &y2), &FE_ONE);
    let v3 = fe_mul(&fe_sq(&v), &v);
    let v7 = fe_mul(&fe_sq(&v3), &v);
    let mut x = fe_mul(&fe_mul(&u, &v3), &fe_pow2523(&fe_mul(&u, &v7)));
    let vx2 = fe_mul(&v, &fe_sq(&x));
    let u_pack = fe_pack(&u);
    if fe_pack(&vx2) != u_pack {
        x = fe_mul(&x, &fe_pow_sqrt_m1());
        let vx2_alt = fe_mul(&v, &fe_sq(&x));
        if fe_pack(&vx2_alt) != u_pack {
            return None;
        }
    }
    let x_pack = fe_pack(&x);
    if x_pack == [0u8; 32] && sign == 1 {
        return None;
    }
    if (x_pack[0] & 1) != sign {
        x = fe_sub(&FE_ZERO, &x);
    }
    Some(Point {
        x,
        y,
        z: FE_ONE,
        t: fe_mul(&x, &y),
    })
}

// Group order L = 2^252 + 27742317777372353535851937790883648493 (little-endian).
const L: [u8; 32] = [
    0xed, 0xd3, 0xf5, 0x5c, 0x1a, 0x63, 0x12, 0x58, 0xd6, 0x9c, 0xf7, 0xa2, 0xde, 0xf9, 0xde, 0x14,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10,
];

fn lt_l(s: &[u8; 32]) -> bool {
    for i in (0..32).rev() {
        if s[i] < L[i] {
            return true;
        }
        if s[i] > L[i] {
            return false;
        }
    }
    false
}

fn mod_l(x: &mut [i64; 64]) -> [u8; 32] {
    for i in (32..64).rev() {
        let mut carry = 0i64;
        for j in (i - 32)..(i - 12) {
            x[j] += carry - 16 * x[i] * i64::from(L[j - (i - 32)]);
            carry = (x[j] + 128) >> 8;
            x[j] -= carry << 8;
        }
        x[i - 12] += carry;
        x[i] = 0;
    }
    let mut carry = 0i64;
    for j in 0..32 {
        x[j] += carry - (x[31] >> 4) * i64::from(L[j]);
        carry = x[j] >> 8;
        x[j] &= 255;
    }
    for j in 0..32 {
        x[j] -= carry * i64::from(L[j]);
    }
    let mut r = [0u8; 32];
    for i in 0..32 {
        x[i + 1] += x[i] >> 8;
        r[i] = (x[i] & 255) as u8;
    }
    r
}

fn reduce_64(h: &[u8; 64]) -> [u8; 32] {
    let mut x = [0i64; 64];
    for i in 0..64 {
        x[i] = i64::from(h[i]);
    }
    mod_l(&mut x)
}

fn clamp_scalar(h_lo: &[u8]) -> [u8; 32] {
    let mut s = [0u8; 32];
    s.copy_from_slice(&h_lo[..32]);
    s[0] &= 248;
    s[31] &= 63;
    s[31] |= 64;
    s
}

/// Ed25519 signing key (32-byte RFC 8032 secret seed).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SigningKey {
    seed: [u8; 32],
    public: [u8; 32],
}

/// Ed25519 verifying (public) key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VerifyingKey {
    bytes: [u8; 32],
}

impl SigningKey {
    pub fn from_seed(seed: [u8; 32]) -> Self {
        let h = sha512_bytes(&seed);
        let a = clamp_scalar(&h[..32]);
        let base = fe_base_point();
        let public = pt_pack(&pt_scalarmult(&base, &a));
        Self { seed, public }
    }

    /// Derive a deterministic signing key from arbitrary seed material using SHA-512.
    pub fn from_passphrase(material: &[u8]) -> Self {
        let h = sha512_bytes(material);
        let mut seed = [0u8; 32];
        seed.copy_from_slice(&h[..32]);
        Self::from_seed(seed)
    }

    pub fn seed_bytes(&self) -> &[u8; 32] {
        &self.seed
    }

    pub fn verifying_key(&self) -> VerifyingKey {
        VerifyingKey { bytes: self.public }
    }

    /// Produce a deterministic 64-byte RFC 8032 Ed25519 signature.
    pub fn sign(&self, msg: &[u8]) -> [u8; 64] {
        let h = sha512_bytes(&self.seed);
        let a = clamp_scalar(&h[..32]);
        let prefix = &h[32..64];
        let r_hash = sha512_slices(&[prefix, msg]);
        let r = reduce_64(&r_hash);
        let base = fe_base_point();
        let r_enc = pt_pack(&pt_scalarmult(&base, &r));
        let k_hash = sha512_slices(&[&r_enc, &self.public, msg]);
        let k = reduce_64(&k_hash);

        let mut x = [0i64; 64];
        for i in 0..32 {
            x[i] = i64::from(r[i]);
        }
        for i in 0..32 {
            for j in 0..32 {
                x[i + j] += i64::from(k[i]) * i64::from(a[j]);
            }
        }
        let s = mod_l(&mut x);
        let mut sig = [0u8; 64];
        sig[..32].copy_from_slice(&r_enc);
        sig[32..64].copy_from_slice(&s);
        sig
    }
}

impl VerifyingKey {
    pub fn from_bytes(bytes: [u8; 32]) -> Self {
        Self { bytes }
    }

    pub fn to_bytes(&self) -> [u8; 32] {
        self.bytes
    }

    /// Strictly verify an RFC 8032 Ed25519 signature (`[S]B == R + [k]A`, `S < L`).
    pub fn verify(&self, msg: &[u8], sig: &[u8; 64]) -> bool {
        let mut r_enc = [0u8; 32];
        let mut s = [0u8; 32];
        r_enc.copy_from_slice(&sig[..32]);
        s.copy_from_slice(&sig[32..64]);
        if !lt_l(&s) {
            return false;
        }
        let Some(a_pt) = pt_unpack(&self.bytes) else {
            return false;
        };
        let Some(r_pt) = pt_unpack(&r_enc) else {
            return false;
        };
        let k_hash = sha512_slices(&[&r_enc, &self.bytes, msg]);
        let k = reduce_64(&k_hash);
        let base = fe_base_point();
        let d = fe_d();
        let d2 = fe_add(&d, &d);
        let lhs = pt_scalarmult(&base, &s);
        let rhs = pt_add(&r_pt, &pt_scalarmult(&a_pt, &k), &d2);
        pt_pack(&lhs) == pt_pack(&rhs)
    }
}

pub fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

pub fn hex_decode(s: &str) -> Result<Vec<u8>, String> {
    let s = s.trim();
    if !s.len().is_multiple_of(2) {
        return Err("odd hex string length".into());
    }
    let val = |b: u8| -> Result<u8, String> {
        match b {
            b'0'..=b'9' => Ok(b - b'0'),
            b'a'..=b'f' => Ok(b - b'a' + 10),
            b'A'..=b'F' => Ok(b - b'A' + 10),
            _ => Err(format!("invalid hex byte: {}", b as char)),
        }
    };
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.as_chunks::<2>().0 {
        out.push((val(pair[0])? << 4) | val(pair[1])?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode_32(h: &str) -> [u8; 32] {
        hex_decode(h).unwrap().try_into().unwrap()
    }

    fn decode_64(h: &str) -> [u8; 64] {
        hex_decode(h).unwrap().try_into().unwrap()
    }

    #[test]
    fn rfc8032_section_7_1_test_vector_1_and_2() {
        // Test Vector 1 (empty message).
        let seed1 = decode_32("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60");
        let pub1 = decode_32("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a");
        let sig1 = decode_64(
            "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155\
             5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b",
        );
        let sk1 = SigningKey::from_seed(seed1);
        assert_eq!(sk1.verifying_key().to_bytes(), pub1);
        assert_eq!(sk1.sign(b""), sig1);
        assert!(sk1.verifying_key().verify(b"", &sig1));

        // 1-byte message and signature tamper must fail.
        assert!(!sk1.verifying_key().verify(b"x", &sig1));
        let mut bad_sig = sig1;
        bad_sig[10] ^= 0x01;
        assert!(!sk1.verifying_key().verify(b"", &bad_sig));

        // Test Vector 2 (message = 0x72).
        let seed2 = decode_32("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb");
        let pub2 = decode_32("3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c");
        let sig2 = decode_64(
            "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da\
             085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00",
        );
        let sk2 = SigningKey::from_seed(seed2);
        assert_eq!(sk2.verifying_key().to_bytes(), pub2);
        assert_eq!(sk2.sign(&[0x72]), sig2);
        assert!(sk2.verifying_key().verify(&[0x72], &sig2));
        assert!(!sk2.verifying_key().verify(&[0x73], &sig2));
    }
}
