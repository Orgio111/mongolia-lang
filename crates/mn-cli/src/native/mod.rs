//! Linux x86-64 AOT driver. Only validated compiler output reaches LLVM.
use std::{
    env,
    ffi::OsString,
    fs, io,
    os::unix::fs::DirBuilderExt,
    path::{Path, PathBuf},
    process::Command,
};

const TARGET: &str = "x86_64-unknown-linux-gnu";
const LAYOUT: &str =
    "--data-layout=e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128";

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Profile {
    O0,
    O1,
    O2,
    O3,
}

pub(super) struct BuildOptions {
    level: Profile,
    fuse_matmul: bool,
}

pub(super) fn parse_build(args: &mut Vec<OsString>) -> Result<Option<BuildOptions>, (u8, String)> {
    if args.first().is_none_or(|a| a != "build") || !args.iter().any(|a| a == "--target") {
        return Ok(None);
    }
    let invalid = || {
        (
            2,
            "Unsupported native target or invalid arguments. Expected mn build FILE_OR_DIRECTORY --target cpu [--profile debug|release | --opt-level 0|1|2|3] [--fast-math contract-matmul]".to_owned(),
        )
    };
    let mut fuse_matmul = false;
    let mut target = false;
    let mut profile = None;
    let mut entry = None;
    let mut it = args.iter().skip(1);
    while let Some(arg) = it.next() {
        match arg.to_str() {
            Some("--target") if !target && it.next().is_some_and(|x| x == "cpu") => target = true,
            Some("--profile") if profile.is_none() => {
                profile = Some(match it.next().and_then(|x| x.to_str()) {
                    Some("debug") => Profile::O0,
                    Some("release") => Profile::O2,
                    _ => return Err(invalid()),
                })
            }
            Some("--opt-level") if profile.is_none() => {
                profile = Some(match it.next().and_then(|x| x.to_str()) {
                    Some("0") => Profile::O0,
                    Some("1") => Profile::O1,
                    Some("2") => Profile::O2,
                    Some("3") => Profile::O3,
                    _ => return Err(invalid()),
                });
            }
            Some("--fast-math") if !fuse_matmul => {
                if it.next().is_none_or(|value| value != "contract-matmul") {
                    return Err(invalid());
                }
                fuse_matmul = true;
            }
            _ if entry.is_none() && !arg.as_encoded_bytes().starts_with(b"-") => {
                entry = Some(arg.clone())
            }
            _ => return Err(invalid()),
        }
    }
    let file = entry.ok_or_else(invalid)?;
    args.truncate(1);
    args.push(file);
    Ok(Some(BuildOptions {
        level: profile.unwrap_or(Profile::O2),
        fuse_matmul,
    }))
}

struct Stage(PathBuf);
impl Stage {
    fn create(parent: &Path) -> io::Result<Self> {
        for n in 0..128 {
            let dir = parent.join(format!(".mn-native-{}-{n}", std::process::id()));
            match fs::DirBuilder::new().mode(0o700).create(&dir) {
                Ok(()) => return Ok(Self(dir)),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e),
            }
        }
        Err(io::Error::other("cannot reserve native staging directory"))
    }
}
impl Drop for Stage {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn run(command: &mut Command) -> io::Result<()> {
    let tool = command.get_program().to_string_lossy().into_owned();
    let result = command
        .output()
        .map_err(|e| io::Error::other(format!("{tool}: {e}")))?;
    if !result.status.success() {
        return Err(io::Error::other(format!(
            "{tool} failed ({}): {}",
            result.status,
            String::from_utf8_lossy(&result.stderr)
        )));
    }
    Ok(())
}

fn tool(name: &str) -> io::Result<PathBuf> {
    let path = if name == "mlir-opt" {
        match env::var_os("MN_MLIR_OPT") {
            Some(path) => fs::canonicalize(path).map_err(|e| {
                io::Error::other(format!("MN_MLIR_OPT: LLVM 19.1.7 required ({e})"))
            })?,
            None => match env::var_os("MN_MLIR_TOOLS") {
                Some(dir) => fs::canonicalize(dir)?.join(name),
                None => PathBuf::from(format!("{name}-19")),
            },
        }
    } else {
        match env::var_os("MN_MLIR_TOOLS") {
            Some(dir) => fs::canonicalize(dir)?.join(name),
            None => PathBuf::from(format!("{name}-19")),
        }
    };
    let v = Command::new(&path)
        .arg("--version")
        .output()
        .map_err(|e| io::Error::other(format!("{}: LLVM 19.1.7 required ({e})", path.display())))?;
    if !v.status.success()
        || !String::from_utf8_lossy(&v.stdout).lines().any(|l| {
            l.split_whitespace()
                .collect::<Vec<_>>()
                .ends_with(&["LLVM", "version", "19.1.7"])
        })
    {
        return Err(io::Error::other(format!(
            "{}: LLVM 19.1.7 required",
            path.display()
        )));
    }
    Ok(path)
}

pub(super) fn build(
    entry: &Path,
    module: &str,
    sites: &str,
    options: BuildOptions,
) -> io::Result<()> {
    let output = entry.with_extension("native");
    if output.try_exists()? {
        return Err(io::Error::other(format!(
            "output exists: {}",
            output.display()
        )));
    }
    let stage = Stage::create(output.parent().unwrap_or(Path::new(".")))?;
    let dir = &stage.0;
    let cmd = |program: PathBuf| {
        let mut c = Command::new(program);
        // The source project cannot select a different Rust runtime toolchain.
        c.current_dir(dir).env("RUSTUP_TOOLCHAIN", "1.100.0");
        c
    };
    fs::write(dir.join("input.mlir"), module)?;
    run(cmd(tool("mlir-opt")?).args([
        "input.mlir",
        "--verify-each",
        "--convert-scf-to-cf",
        "--convert-vector-to-llvm",
        "--convert-arith-to-llvm",
        "--convert-func-to-llvm",
        "--convert-cf-to-llvm",
        "--reconcile-unrealized-casts",
        "--ensure-debug-info-scope-on-llvm-func",
        "--mlir-print-debuginfo",
        "-o",
        "lowered.mlir",
    ]))?;
    run(cmd(tool("mlir-translate")?).args([
        "--mlir-to-llvmir",
        "lowered.mlir",
        "-o",
        "module.ll",
    ]))?;
    let triple = format!("--mtriple={TARGET}");
    let digit = match options.level {
        Profile::O0 => "0",
        Profile::O1 => "1",
        Profile::O2 => "2",
        Profile::O3 => "3",
    };
    let level = format!("-O{digit}");
    let passes = format!("-passes=verify,default<O{digit}>,verify");
    run(cmd(tool("opt")?).args([&passes, &triple, LAYOUT, "module.ll", "-o", "verified.bc"]))?;
    run(cmd(tool("llc")?).args([
        &level,
        &triple,
        "-mcpu=x86-64",
        "--fp-contract=off",
        "-relocation-model=pic",
        "-filetype=obj",
        "verified.bc",
        "-o",
        "module.o",
    ]))?;
    fs::write(dir.join("bridge.c"), include_bytes!("bridge.c"))?;
    fs::write(
        dir.join("native_abi_v1.h"),
        include_bytes!("native_abi_v1.h"),
    )?;
    fs::write(dir.join("runtime.rs"), include_bytes!("runtime.rs"))?;
    fs::write(dir.join("sites.rs"), sites)?;
    let cc = env::var_os("MN_NATIVE_CC").unwrap_or_else(|| "cc".into());
    let mut compile_bridge = cmd(cc.clone().into());
    if options.fuse_matmul {
        compile_bridge.arg("-DMN_FUSED_MATMUL");
    }
    run(compile_bridge.args([
        "-std=c11",
        "-fno-fast-math",
        "-ffp-contract=off",
        &level,
        "-fPIC",
        "-fvisibility=hidden",
        "-c",
        "bridge.c",
        "-o",
        "bridge.o",
    ]))?;
    let rust = cmd("rustc".into()).arg("-vV").output()?;
    let version = String::from_utf8_lossy(&rust.stdout);
    if !rust.status.success() || !version.lines().any(|s| s == "release: 1.100.0") {
        return Err(io::Error::other("native runtime requires rustc 1.100.0"));
    }
    let mut link = cmd("rustc".into());
    link.args([
        "--edition=2021",
        "--crate-name",
        "mn_native_v1",
        "--target",
        TARGET,
        "-Cpanic=abort",
        "-Crelocation-model=pic",
        "-Clink-arg=-pie",
        "-Clink-arg=-Wl,-z,relro,-z,now,-z,noexecstack",
        "-Clink-arg=bridge.o",
        "-Clink-arg=module.o",
        // The CPU feature builtin in the C bridge needs the GNU runtime table.
        "-Clink-arg=-lgcc",
    ]);
    // Keep the trusted linker path as one OS argument, including non-UTF-8 paths.
    if options.fuse_matmul {
        link.arg("-Clink-arg=-lm");
    }
    let mut linker = OsString::from("linker=");
    linker.push(cc);
    link.arg("-C").arg(linker);
    link.arg(format!("-Copt-level={digit}"));
    link.arg(format!(
        "--remap-path-prefix={}=/mn",
        dir.canonicalize()?.display()
    ));
    run(link.args(["runtime.rs", "-o", "program"]))?;
    // Publish atomically without replacing an existing file, even on concurrent builds.
    fs::hard_link(dir.join("program"), output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_profile_preserves_the_project_argument() {
        let mut args = [
            "build",
            "--profile",
            "debug",
            "my project",
            "--target",
            "cpu",
        ]
        .map(OsString::from)
        .to_vec();
        assert!(matches!(
            parse_build(&mut args),
            Ok(Some(BuildOptions {
                level: Profile::O0,
                fuse_matmul: false
            }))
        ));
        assert_eq!(args, ["build", "my project"].map(OsString::from));
    }

    #[test]
    fn ambiguous_native_flags_are_errors() {
        for flags in [
            "--target cpu --no-opt",
            "--target cpu --target cpu",
            "--target cuda",
            "--target cpu --fast-math",
            "--target cpu --fast-math all",
            "--target cpu --fast-math contract-matmul --fast-math contract-matmul",
            "--target cpu --opt-level 4",
            "--target cpu --opt-level 1 --profile debug",
            "--target cpu --opt-level 2 --opt-level 3",
            "--target cpu --profile",
            "--target cpu --profile release --profile debug",
        ] {
            let mut args = vec![OsString::from("build"), OsString::from("file.mn")];
            args.extend(flags.split_whitespace().map(OsString::from));
            assert!(parse_build(&mut args).is_err());
        }
    }
}
