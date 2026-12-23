use std::os::raw::c_char;

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct KaldiModelConfig {
    pub model_dir: *const c_char,
}
