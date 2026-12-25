#![forbid(unsafe_code)]
//! Mongolia (`.mn`) package manager: `mn.toml`, `mn.lock`, SemVer resolution,
//! workspaces, offline/local registry, and Ed25519 package signing & verification.

pub mod lockfile;
pub mod manifest;
pub mod ops;
pub mod registry;
pub mod semver;

pub use lockfile::{hash_package_dir, LockedPackage, Lockfile};
pub use manifest::{DepSpec, Manifest, PackageMeta};
pub use ops::{
    pkg_add, pkg_build, pkg_init, pkg_publish_local, pkg_remove, pkg_update, pkg_verify,
};
pub use registry::RegistryEntry;
pub use semver::{resolve_all, resolve_best, Version, VersionReq};
