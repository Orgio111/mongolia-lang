use mn_core::crypto::{ed25519_pubkey, hex_decode, hex_encode};
use mn_pkg::{
    pkg_add, pkg_build, pkg_init, pkg_publish_local, pkg_remove, pkg_update, pkg_verify,
    resolve_best, DepSpec, Manifest, Version, VersionReq,
};
use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn tmp(label: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("mn-pkg-test-{}-{label}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn semver_matching_and_conflict_detection() {
    let avail = [
        Version::parse("1.0.0").unwrap(),
        Version::parse("1.2.3").unwrap(),
        Version::parse("1.5.0").unwrap(),
        Version::parse("2.0.0").unwrap(),
    ];
    let r1 = VersionReq::parse("^1.2.0").unwrap();
    let r2 = VersionReq::parse("~1.2.1").unwrap();
    assert_eq!(
        resolve_best("mathx", &avail, std::slice::from_ref(&r1)).unwrap(),
        Version::parse("1.5.0").unwrap()
    );
    assert_eq!(
        resolve_best("mathx", &avail, &[r1, r2]).unwrap(),
        Version::parse("1.2.3").unwrap()
    );
    let conflict = VersionReq::parse(">=2.0.0").unwrap();
    assert!(resolve_best(
        "mathx",
        &avail,
        &[VersionReq::parse("^1.0.0").unwrap(), conflict]
    )
    .is_err());
}

#[test]
fn registry_publish_ed25519_verify_tamper_and_workspace_build() {
    let root = tmp("ws");
    let reg = root.join("registry");
    let lib_dir = root.join("util");
    pkg_init(&lib_dir, "util").unwrap();
    fs::write(
        lib_dir.join("src/lib.mn"),
        "module util;\npub fn answer() -> i64 { return 42; }\n",
    )
    .unwrap();
    fs::write(lib_dir.join("src/main.mn"), "fn main() { print(42); }\n").unwrap();

    // RFC 8032 test seed 1
    let seed_hex = "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60";
    let seed: [u8; 32] = hex_decode(seed_hex).unwrap().try_into().unwrap();
    let pub_hex = hex_encode(&ed25519_pubkey(&seed));

    let entry = pkg_publish_local(&lib_dir, &reg, Some(seed_hex)).unwrap();
    assert!(entry.signature.is_some());

    // App using registry dep
    let app = root.join("app");
    pkg_init(&app, "app").unwrap();
    pkg_add(
        &app,
        "util",
        DepSpec::Registry {
            version: "^0.1.0".into(),
            registry: Some(reg.to_string_lossy().into_owned()),
        },
    )
    .unwrap();
    fs::write(
        app.join("src/main.mn"),
        "import util as u;\nfn main() { print(u::answer()); }\n",
    )
    .unwrap();
    let lock = pkg_update(&app, Some(&reg)).unwrap();
    assert!(lock.packages.contains_key("util"));
    assert_eq!(pkg_verify(&app, Some(&reg), Some(&pub_hex)).unwrap(), 1);
    let outs = pkg_build(&app, Some(&reg), false).unwrap();
    assert_eq!(outs.len(), 1);
    assert!(outs[0].is_file());

    // Workspace build
    let ws = root.join("workspace");
    fs::create_dir_all(&ws).unwrap();
    Manifest {
        package: None,
        dependencies: Default::default(),
        workspace_members: vec!["../util".into(), "../app".into()],
    }
    .save(&ws.join("mn.toml"))
    .unwrap();
    let ws_outs = pkg_build(&ws, Some(&reg), true).unwrap();
    assert_eq!(ws_outs.len(), 2);

    // Local git dependency
    let git_dep = root.join("gitlib");
    pkg_init(&git_dep, "gitlib").unwrap();
    fs::write(
        git_dep.join("src/lib.mn"),
        "module gitlib;\npub fn seven() -> i64 { return 7; }\n",
    )
    .unwrap();
    assert!(Command::new("git")
        .args(["init", "-q"])
        .current_dir(&git_dep)
        .status()
        .unwrap()
        .success());
    assert!(Command::new("git")
        .args(["config", "user.email", "t@mn.local"])
        .current_dir(&git_dep)
        .status()
        .unwrap()
        .success());
    assert!(Command::new("git")
        .args(["config", "user.name", "Test"])
        .current_dir(&git_dep)
        .status()
        .unwrap()
        .success());
    assert!(Command::new("git")
        .args(["add", "."])
        .current_dir(&git_dep)
        .status()
        .unwrap()
        .success());
    assert!(Command::new("git")
        .args(["commit", "-q", "-m", "init"])
        .current_dir(&git_dep)
        .status()
        .unwrap()
        .success());
    pkg_add(
        &app,
        "gitlib",
        DepSpec::Git {
            git: git_dep.to_string_lossy().into_owned(),
            rev: None,
        },
    )
    .unwrap();
    pkg_update(&app, Some(&reg)).unwrap();
    assert!(pkg_verify(&app, Some(&reg), Some(&pub_hex)).is_ok());
    assert!(pkg_remove(&app, "gitlib").unwrap());

    // Tamper detection on published registry file
    let reg_file = reg.join("util/0.1.0/pkg/src/lib.mn");
    fs::write(
        &reg_file,
        "module util;\npub fn answer() -> i64 { return 999; }\n",
    )
    .unwrap();
    assert!(pkg_verify(&app, Some(&reg), Some(&pub_hex)).is_err());

    let _ = fs::remove_dir_all(&root);
}
