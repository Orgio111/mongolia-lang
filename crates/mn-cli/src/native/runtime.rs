// This standalone crate is linked to generated code by the native build driver.
use std::{
    cell::RefCell,
    fmt::{self, Write as _},
    io::{self, Write as _},
    process::ExitCode,
};

#[derive(Default)]
struct Output {
    text: String,
    failed: bool,
}

impl fmt::Write for Output {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        if self.failed || self.text.try_reserve(s.len()).is_err() {
            self.failed = true;
            return Err(fmt::Error);
        }
        self.text.push_str(s);
        Ok(())
    }
}

thread_local! {
    static OUTPUT: RefCell<Output> = const { RefCell::new(Output { text: String::new(), failed: false }) };
}

#[no_mangle]
pub extern "C" fn mn_i(x: i64) {
    OUTPUT.with_borrow_mut(|out| {
        let _ = write!(out, "{x}");
    });
}
#[no_mangle]
pub extern "C" fn mn_f(x: f64) {
    OUTPUT.with_borrow_mut(|out| {
        let _ = write!(out, "{x:?}");
    });
}
#[no_mangle]
pub extern "C" fn mn_mark(token: i64) {
    const MARKS: [&str; 7] = ["\n", "[", "]", ", ", "false", "true", "()"];
    OUTPUT.with_borrow_mut(|out| match MARKS.get(token as usize) {
        Some(mark) => {
            let _ = out.write_str(mark);
        }
        None => out.failed = true,
    });
}
#[repr(i32)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum NativeStatus {
    Ok = 0,
    Trap = 1,
    AbiError = 2,
}

extern "C" {
    fn mn_native_run_v1(trap: *mut i64) -> i32;
}

fn main() -> ExitCode {
    let mut trap = [0_i64; 3];
    // SAFETY: the static bridge borrows exactly three writable i64s for this
    // synchronous invocation. Its recovery point is inside the called C frame.
    let status = unsafe { mn_native_run_v1(trap.as_mut_ptr()) };
    let out = OUTPUT.with_borrow_mut(std::mem::take);
    match status {
        value if value == NativeStatus::Ok as i32 => {}
        value if value == NativeStatus::Trap as i32 => {
            let _ = writeln!(io::stderr().lock(), "{}", trap_message(trap));
            return ExitCode::from(1);
        }
        _ => {
            let _ = writeln!(io::stderr().lock(), "Native ABI error");
            return ExitCode::from(2);
        }
    }
    if out.failed {
        let _ = writeln!(io::stderr().lock(), "Native output failed");
        return ExitCode::from(2);
    }
    if let Err(error) = io::stdout().lock().write_all(out.text.as_bytes()) {
        let _ = writeln!(io::stderr().lock(), "{error}");
        return ExitCode::from(2);
    }
    ExitCode::SUCCESS
}
include!("sites.rs");
