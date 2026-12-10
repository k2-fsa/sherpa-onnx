use crate::utils::to_c_ptr;
use serde::{Deserialize, Serialize};
use std::ffi::CString;

use sherpa_onnx_sys as sys;

/// Exported Vosk/Kaldi ONNX model directory, including graph and feature files.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct KaldiModelConfig {
    pub model_dir: Option<String>,
}

impl KaldiModelConfig {
    pub(crate) fn to_sys(&self, cstrings: &mut Vec<CString>) -> sys::KaldiModelConfig {
        sys::KaldiModelConfig {
            model_dir: to_c_ptr(&self.model_dir, cstrings),
        }
    }
}
