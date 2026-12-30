//! Optional OpenVINO C API adapter.
//! SDK-free builds contain zero unsafe FFI bindings and expose explicit
//! diagnostics instructing users how to enable `OPENVINO_ROOT`.

#[cfg(feature = "sdk")]
mod runtime;
#[cfg(feature = "sdk")]
pub use runtime::{
    devices, infer, infer_with_options, submit, submit_with_options, CancellationToken, Tensor,
};

/// Clean diagnostic error for SDK-less OpenVINO builds and missing `OPENVINO_ROOT`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OpenVinoError {
    SdkNotConfigured {
        openvino_root_set: bool,
        detail: String,
    },
}

impl std::fmt::Display for OpenVinoError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::SdkNotConfigured {
                openvino_root_set,
                detail,
            } => write!(
                f,
                "E_OPENVINO_SDK: {detail} (OPENVINO_ROOT configured: {openvino_root_set})"
            ),
        }
    }
}

impl std::error::Error for OpenVinoError {}

/// Probe whether OpenVINO SDK bindings are compiled and `OPENVINO_ROOT` is configured.
pub fn probe_status() -> Result<&'static str, OpenVinoError> {
    let root_set = std::env::var("OPENVINO_ROOT")
        .map(|v| !v.trim().is_empty())
        .unwrap_or(false);
    #[cfg(feature = "sdk")]
    {
        if !root_set {
            return Err(OpenVinoError::SdkNotConfigured {
                openvino_root_set: false,
                detail: "set OPENVINO_ROOT to an installed OpenVINO C API SDK".into(),
            });
        }
        return Ok("openvino-sdk-enabled");
    }
    #[cfg(not(feature = "sdk"))]
    {
        Err(OpenVinoError::SdkNotConfigured {
            openvino_root_set: root_set,
            detail: "built without --features sdk; install OpenVINO and set OPENVINO_ROOT".into(),
        })
    }
}

#[cfg(not(feature = "sdk"))]
pub fn devices() -> Result<Vec<String>, OpenVinoError> {
    probe_status()?;
    Ok(Vec::new())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sdk_less_probe_returns_clean_diagnostic_without_panic() {
        #[cfg(not(feature = "sdk"))]
        {
            let err = devices().unwrap_err();
            let msg = err.to_string();
            assert!(msg.contains("E_OPENVINO_SDK"), "{msg}");
            assert!(msg.contains("OPENVINO_ROOT"), "{msg}");
        }
    }
}
