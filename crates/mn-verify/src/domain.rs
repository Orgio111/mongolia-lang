//! Sound `i128` interval abstract domain for static contract and bounds verification.

pub const I64_MIN: i128 = i64::MIN as i128;
pub const I64_MAX: i128 = i64::MAX as i128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Interval {
    pub lo: i128,
    pub hi: i128,
}

impl Interval {
    pub const TOP_I64: Self = Self {
        lo: I64_MIN,
        hi: I64_MAX,
    };
    pub const EMPTY: Self = Self { lo: 1, hi: 0 };

    pub fn point(v: i64) -> Self {
        Self {
            lo: v as i128,
            hi: v as i128,
        }
    }

    pub fn is_empty(self) -> bool {
        self.lo > self.hi
    }

    pub fn contains_zero(self) -> bool {
        !self.is_empty() && self.lo <= 0 && self.hi >= 0
    }

    pub fn fits_i64(self) -> bool {
        !self.is_empty() && self.lo >= I64_MIN && self.hi <= I64_MAX
    }

    pub fn join(self, other: Self) -> Self {
        if self.is_empty() {
            return other;
        }
        if other.is_empty() {
            return self;
        }
        Self {
            lo: self.lo.min(other.lo),
            hi: self.hi.max(other.hi),
        }
    }

    pub fn intersect(self, other: Self) -> Self {
        let lo = self.lo.max(other.lo);
        let hi = self.hi.min(other.hi);
        if lo > hi {
            Self::EMPTY
        } else {
            Self { lo, hi }
        }
    }

    pub fn iv_neg(self) -> Self {
        if self.is_empty() {
            return self;
        }
        Self {
            lo: self.hi.saturating_neg(),
            hi: self.lo.saturating_neg(),
        }
    }

    pub fn iv_add(self, other: Self) -> Self {
        if self.is_empty() || other.is_empty() {
            return Self::EMPTY;
        }
        Self {
            lo: self.lo.saturating_add(other.lo),
            hi: self.hi.saturating_add(other.hi),
        }
    }

    pub fn iv_sub(self, other: Self) -> Self {
        if self.is_empty() || other.is_empty() {
            return Self::EMPTY;
        }
        Self {
            lo: self.lo.saturating_sub(other.hi),
            hi: self.hi.saturating_sub(other.lo),
        }
    }

    pub fn iv_mul(self, other: Self) -> Self {
        if self.is_empty() || other.is_empty() {
            return Self::EMPTY;
        }
        let products = [
            self.lo.saturating_mul(other.lo),
            self.lo.saturating_mul(other.hi),
            self.hi.saturating_mul(other.lo),
            self.hi.saturating_mul(other.hi),
        ];
        let lo = products.into_iter().min().unwrap_or(I64_MIN);
        let hi = products.into_iter().max().unwrap_or(I64_MAX);
        Self { lo, hi }
    }

    /// Sound integer division over intervals. Assumes caller checked `contains_zero`.
    pub fn iv_div(self, other: Self) -> Self {
        if self.is_empty() || other.is_empty() || other.contains_zero() {
            return Self::TOP_I64;
        }
        let quotients = [
            self.lo / other.lo,
            self.lo / other.hi,
            self.hi / other.lo,
            self.hi / other.hi,
        ];
        let lo = quotients.into_iter().min().unwrap_or(I64_MIN);
        let hi = quotients.into_iter().max().unwrap_or(I64_MAX);
        Self { lo, hi }
    }

    /// Refine `self` under the assumption `self <op> rhs`.
    /// Operators use parser canonical chars: '=', 'n', '<', 'l' (<=), '>', 'g' (>=).
    pub fn refine(self, op: char, rhs: Self) -> Self {
        if self.is_empty() || rhs.is_empty() {
            return self;
        }
        match op {
            '=' => self.intersect(rhs),
            'n' => {
                if rhs.lo == rhs.hi {
                    let k = rhs.lo;
                    if self.lo == k && self.hi == k {
                        Self::EMPTY
                    } else if self.lo == k {
                        Self {
                            lo: k.saturating_add(1),
                            hi: self.hi,
                        }
                    } else if self.hi == k {
                        Self {
                            lo: self.lo,
                            hi: k.saturating_sub(1),
                        }
                    } else {
                        self
                    }
                } else {
                    self
                }
            }
            '<' => self.intersect(Self {
                lo: i128::MIN,
                hi: rhs.hi.saturating_sub(1),
            }),
            'l' => self.intersect(Self {
                lo: i128::MIN,
                hi: rhs.hi,
            }),
            '>' => self.intersect(Self {
                lo: rhs.lo.saturating_add(1),
                hi: i128::MAX,
            }),
            'g' => self.intersect(Self {
                lo: rhs.lo,
                hi: i128::MAX,
            }),
            _ => self,
        }
    }

    /// Returns true only if `lhs <op> rhs` is guaranteed for ALL `(a, b) in lhs x rhs`.
    pub fn definitely_holds(op: char, lhs: Self, rhs: Self) -> bool {
        if lhs.is_empty() || rhs.is_empty() {
            return true;
        }
        match op {
            '=' => lhs.lo == lhs.hi && rhs.lo == rhs.hi && lhs.lo == rhs.lo,
            'n' => lhs.hi < rhs.lo || rhs.hi < lhs.lo,
            '<' => lhs.hi < rhs.lo,
            'l' => lhs.hi <= rhs.lo,
            '>' => lhs.lo > rhs.hi,
            'g' => lhs.lo >= rhs.hi,
            _ => false,
        }
    }
}

pub fn negate_cmp(op: char) -> Option<char> {
    Some(match op {
        '=' => 'n',
        'n' => '=',
        '<' => 'g',
        'l' => '>',
        '>' => 'l',
        'g' => '<',
        _ => return None,
    })
}

pub fn flip_cmp(op: char) -> Option<char> {
    Some(match op {
        '=' => '=',
        'n' => 'n',
        '<' => '>',
        'l' => 'g',
        '>' => '<',
        'g' => 'l',
        _ => return None,
    })
}
