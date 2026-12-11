//! Single-threaded conformance adapter for Phase 16 compiler-generated IR.
use std::{cell::RefCell, fmt::Write as _, io::Write as _, process};

thread_local! {
    static OUTPUT: RefCell<String> = const { RefCell::new(String::new()) };
}

#[no_mangle]
pub extern "C" fn mn_f(x: f64) {
    OUTPUT.with_borrow_mut(|s| {
        let _ = write!(s, "{x:?}");
    });
}
#[no_mangle]
pub extern "C" fn mn_i(x: i64) {
    OUTPUT.with_borrow_mut(|s| {
        let _ = write!(s, "{x}");
    });
}
#[no_mangle]
pub extern "C" fn mn_mark(token: i64) {
    let text = match token {
        0 => "\n",
        1 => "[",
        2 => "]",
        3 => ", ",
        4 => "false",
        5 => "true",
        6 => "()",
        _ => process::exit(2),
    };
    OUTPUT.with_borrow_mut(|s| s.push_str(text));
}
#[no_mangle]
pub extern "C" fn mn_fail(code: i64, start: i64, end: i64) {
    let code = match code {
        1 => "E_DIV_ZERO",
        2 => "E_OVERFLOW",
        _ => process::exit(2),
    };
    eprintln!("{code} @{start}..{end}");
    process::exit(1);
}
#[no_mangle]
pub extern "C" fn mn_commit() {
    OUTPUT.with_borrow_mut(|s| {
        if std::io::stdout().lock().write_all(s.as_bytes()).is_err() {
            process::exit(2);
        }
        s.clear();
    });
}
