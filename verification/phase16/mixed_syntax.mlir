module {
  func.func private @mn_i(i64)
  func.func private @mn_f(f64)
  func.func private @mn_mark(i64)
  func.func private @mn_fail(i64, i64, i64)
  func.func private @mn_commit()
  func.func private @f0() -> i1 {
    %v0 = arith.constant 10 : i64 loc("mixed_syntax.mn":2:24)
    %v1 = arith.constant 20 : i64 loc("mixed_syntax.mn":2:41)
    %v2 = arith.extsi %v0 : i64 to i128 loc("mixed_syntax.mn":2:51)
    %v3 = arith.extsi %v1 : i64 to i128 loc("mixed_syntax.mn":2:51)
    %v4 = arith.addi %v2, %v3 : i128 loc("mixed_syntax.mn":2:51)
    %v5 = arith.trunci %v4 : i128 to i64 loc("mixed_syntax.mn":2:51)
    %v6 = arith.extsi %v5 : i64 to i128 loc("mixed_syntax.mn":2:51)
    %v7 = arith.cmpi ne, %v4, %v6 : i128 loc("mixed_syntax.mn":2:51)
    scf.if %v7 {
    %v8 = arith.constant 2 : i64 loc("mixed_syntax.mn":2:51)
    %v9 = arith.constant 109 : i64 loc("mixed_syntax.mn":2:51)
    %v10 = arith.constant 114 : i64 loc("mixed_syntax.mn":2:51)
    func.call @mn_fail(%v8, %v9, %v10) : (i64, i64, i64) -> () loc("mixed_syntax.mn":2:51)
    } loc("mixed_syntax.mn":2:51)
    func.call @mn_i(%v5) : (i64) -> () loc("mixed_syntax.mn":2:51)
    %v11 = arith.constant 0 : i64 loc("mixed_syntax.mn":2:51)
    func.call @mn_mark(%v11) : (i64) -> () loc("mixed_syntax.mn":2:51)
    %v12 = arith.constant false loc("mixed_syntax.mn":2:1)
    return %v12 : i1 loc("mixed_syntax.mn":2:1)
  }
  func.func @mn_entry() {
    %unit = func.call @f0() : () -> i1
    func.call @mn_commit() : () -> ()
    return
  }
}
