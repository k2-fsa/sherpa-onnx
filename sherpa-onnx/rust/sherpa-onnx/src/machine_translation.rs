//! Offline machine translation with VoxNexus MT.
//!
//! The translator is created once from an [`OfflineMachineTranslationConfig`]
//! and can then translate any number of texts. Each request uses an
//! [`OfflineTextStream`], which holds the source text, the per-request options,
//! and the result of the last translation. Reuse a stream by calling
//! [`OfflineTextStream::set_source_text`] again.
//!
//! See
//! [`rust-api-examples/examples/offline_machine_translation.rs`](https://github.com/k2-fsa/sherpa-onnx/blob/master/rust-api-examples/examples/offline_machine_translation.rs)
//! for a complete example.
//!
//! The model weights are not covered by sherpa-onnx's Apache-2.0 license. Read
//! the `LICENSE`, `GEMMA_TERMS`, and `NOTICE` files that ship with the model
//! package before you use or redistribute it.
//!
//! # Example
//!
//! ```no_run
//! use sherpa_onnx::{
//!     OfflineMachineTranslation, OfflineMachineTranslationConfig,
//!     OfflineMachineTranslationModelConfig, OfflineMachineTranslationVoxNexusModelConfig,
//! };
//!
//! let config = OfflineMachineTranslationConfig {
//!     model: OfflineMachineTranslationModelConfig {
//!         voxnexus: OfflineMachineTranslationVoxNexusModelConfig {
//!             encoder: Some("./sherpa-onnx-voxnexus-mt-0.6b-int4/encoder.onnx".into()),
//!             decoder: Some("./sherpa-onnx-voxnexus-mt-0.6b-int4/decoder.onnx".into()),
//!             tokenizer: Some("./sherpa-onnx-voxnexus-mt-0.6b-int4/tokenizer.json".into()),
//!         },
//!         ..Default::default()
//!     },
//!     source_language: Some("en".into()),
//!     target_language: Some("zh".into()),
//!     ..Default::default()
//! };
//!
//! let translator = OfflineMachineTranslation::create(&config).expect("create translator");
//! let stream = translator.create_stream().expect("create stream");
//!
//! stream.set_source_text("Most of us take life for granted.");
//! translator.translate_stream(&stream, |chunk, progress| {
//!     println!("{:.0}% {}", progress * 100.0, chunk.text);
//!     true
//! });
//!
//! let result = stream.get_result().expect("result");
//! println!("{}", result.text);
//! ```

use crate::utils::to_c_ptr;
use serde::{Deserialize, Serialize};
use sherpa_onnx_sys as sys;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_void};
use std::slice;

/// Copy a C string that the library owns. A null pointer becomes an empty
/// string.
unsafe fn cstr_to_string(p: *const c_char) -> String {
    if p.is_null() {
        String::new()
    } else {
        CStr::from_ptr(p)
            .to_string_lossy()
            .into_owned()
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
/// VoxNexus model files used by offline machine translation.
///
/// The three files must come from the same model package, and the package must
/// stay together because the graphs read `shared_weights.data` from the
/// directory that holds them.
pub struct OfflineMachineTranslationVoxNexusModelConfig {
    pub encoder: Option<String>,
    pub decoder: Option<String>,
    pub tokenizer: Option<String>,
}

impl OfflineMachineTranslationVoxNexusModelConfig {
    fn to_sys(
        &self,
        cstrings: &mut Vec<CString>,
    ) -> sys::OfflineMachineTranslationVoxNexusModelConfig {
        sys::OfflineMachineTranslationVoxNexusModelConfig {
            encoder: to_c_ptr(&self.encoder, cstrings),
            decoder: to_c_ptr(&self.decoder, cstrings),
            tokenizer: to_c_ptr(&self.tokenizer, cstrings),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
/// Model and ONNX Runtime settings for offline machine translation.
pub struct OfflineMachineTranslationModelConfig {
    pub voxnexus: OfflineMachineTranslationVoxNexusModelConfig,
    pub num_threads: i32,
    pub provider: Option<String>,
    pub debug: bool,
}

impl Default for OfflineMachineTranslationModelConfig {
    fn default() -> Self {
        Self {
            voxnexus: Default::default(),
            num_threads: 1,
            provider: Some("cpu".to_string()),
            debug: false,
        }
    }
}

impl OfflineMachineTranslationModelConfig {
    fn to_sys(&self, cstrings: &mut Vec<CString>) -> sys::OfflineMachineTranslationModelConfig {
        sys::OfflineMachineTranslationModelConfig {
            voxnexus: self
                .voxnexus
                .to_sys(cstrings),
            num_threads: self.num_threads,
            provider: to_c_ptr(&self.provider, cstrings),
            debug: self.debug as i32,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
/// Top-level configuration for [`OfflineMachineTranslation`].
pub struct OfflineMachineTranslationConfig {
    pub model: OfflineMachineTranslationModelConfig,
    /// Source language alias or model tag.
    ///
    /// It may be omitted here when every stream sets the `source_language`
    /// option instead.
    pub source_language: Option<String>,
    /// Target language alias or model tag.
    ///
    /// It may be omitted here when every stream sets the `target_language`
    /// option instead.
    pub target_language: Option<String>,
    /// Maximum number of source tokens per chunk. Zero uses the default of 64.
    pub max_source_tokens: i32,
    /// Maximum number of generated tokens per chunk. Zero uses the default of
    /// 128.
    pub max_new_tokens: i32,
    /// Split long source text into chunks. Zero uses the default, which is to
    /// split; a negative value rejects source text longer than
    /// `max_source_tokens`.
    pub split_text: i32,
}

impl OfflineMachineTranslationConfig {
    fn to_sys(&self, cstrings: &mut Vec<CString>) -> sys::OfflineMachineTranslationConfig {
        sys::OfflineMachineTranslationConfig {
            model: self
                .model
                .to_sys(cstrings),
            source_language: to_c_ptr(&self.source_language, cstrings),
            target_language: to_c_ptr(&self.target_language, cstrings),
            max_source_tokens: self.max_source_tokens,
            max_new_tokens: self.max_new_tokens,
            split_text: self.split_text,
        }
    }
}

#[derive(Clone, Debug, Default)]
/// One decoded source chunk of a translation request.
pub struct OfflineTranslationChunk {
    /// Inclusive UTF-8 byte offset in the original source text.
    pub source_begin: i64,
    /// Exclusive UTF-8 byte offset in the original source text.
    pub source_end: i64,
    /// Source text of this chunk.
    pub source_text: String,
    /// Translated text of this chunk.
    pub text: String,
    /// Generated decoder token IDs.
    pub token_ids: Vec<i64>,
    /// Number of encoder input tokens.
    pub input_tokens: i64,
    /// Number of generated decoder tokens.
    pub generated_tokens: i64,
    /// Either `eos` or `max_new_tokens`.
    pub finish_reason: String,
}

impl OfflineTranslationChunk {
    unsafe fn from_sys(chunk: *const sys::OfflineTranslationChunkResult) -> Self {
        let c = &*chunk;
        let token_ids = if c.num_token_ids > 0
            && !c
                .token_ids
                .is_null()
        {
            slice::from_raw_parts(c.token_ids, c.num_token_ids as usize).to_vec()
        } else {
            Vec::new()
        };

        Self {
            source_begin: c.source_begin,
            source_end: c.source_end,
            source_text: cstr_to_string(c.source_text),
            text: cstr_to_string(c.text),
            token_ids,
            input_tokens: c.input_tokens,
            generated_tokens: c.generated_tokens,
            finish_reason: cstr_to_string(c.finish_reason),
        }
    }
}

#[derive(Clone, Debug, Default)]
/// Result of one translation request.
///
/// It is a snapshot copied out of the stream, so it stays valid after the
/// stream is reused or dropped.
pub struct OfflineTranslationResult {
    /// Combined translated text.
    pub text: String,
    /// Resolved source language tag.
    pub source_language: String,
    /// Resolved target language tag.
    pub target_language: String,
    /// Per-chunk results.
    pub chunks: Vec<OfflineTranslationChunk>,
    /// Sum of encoder input tokens.
    pub input_tokens: i64,
    /// Sum of generated decoder tokens.
    pub generated_tokens: i64,
    /// True when the complete source text was translated.
    pub complete: bool,
    /// True when a callback cancelled the translation.
    pub cancelled: bool,
    /// Error description, or an empty string when there was no error.
    pub error: String,
}

impl OfflineTranslationResult {
    unsafe fn from_sys(ptr: *const sys::OfflineTranslationResult) -> Self {
        let r = &*ptr;
        let chunks = if r.num_chunks > 0
            && !r
                .chunks
                .is_null()
        {
            slice::from_raw_parts(r.chunks, r.num_chunks as usize)
                .iter()
                .map(|chunk| OfflineTranslationChunk::from_sys(chunk))
                .collect()
        } else {
            Vec::new()
        };

        Self {
            text: cstr_to_string(r.text),
            source_language: cstr_to_string(r.source_language),
            target_language: cstr_to_string(r.target_language),
            chunks,
            input_tokens: r.input_tokens,
            generated_tokens: r.generated_tokens,
            complete: r.complete != 0,
            cancelled: r.cancelled != 0,
            error: cstr_to_string(r.error),
        }
    }
}

/// Offline machine translation engine.
pub struct OfflineMachineTranslation {
    ptr: *const sys::OfflineMachineTranslation,
}

// SAFETY: The sherpa-onnx C library is thread-safe for single-object usage.
unsafe impl Send for OfflineMachineTranslation {}
unsafe impl Sync for OfflineMachineTranslation {}

impl OfflineMachineTranslation {
    /// Create a translator from [`OfflineMachineTranslationConfig`].
    pub fn create(config: &OfflineMachineTranslationConfig) -> Option<Self> {
        let mut cstrings = Vec::new();
        let sys_config = config.to_sys(&mut cstrings);
        let ptr = unsafe { sys::SherpaOnnxCreateOfflineMachineTranslation(&sys_config) };
        if ptr.is_null() {
            None
        } else {
            Some(Self { ptr })
        }
    }

    /// Create a stream for one translation request.
    ///
    /// The returned stream must not outlive the translator that created it.
    pub fn create_stream(&self) -> Option<OfflineTextStream> {
        let ptr = unsafe { sys::SherpaOnnxOfflineMachineTranslationCreateStream(self.ptr) };
        if ptr.is_null() {
            None
        } else {
            Some(OfflineTextStream { ptr })
        }
    }

    /// Translate the source text of `stream` without a progress callback.
    pub fn translate(&self, stream: &OfflineTextStream) {
        unsafe {
            sys::SherpaOnnxOfflineMachineTranslationTranslateStream(
                self.ptr,
                stream.ptr,
                None,
                std::ptr::null_mut(),
            )
        }
    }

    /// Translate the source text of `stream`, calling `callback` after each
    /// decoded source chunk.
    ///
    /// `callback` receives the finished chunk and its progress in `[0, 1]`.
    /// Return `true` to continue and `false` to stop before the next chunk; the
    /// result then has `cancelled` set. The chunk is a copy, so it can be kept
    /// after the callback returns.
    pub fn translate_stream<F>(&self, stream: &OfflineTextStream, mut callback: F)
    where
        F: FnMut(&OfflineTranslationChunk, f32) -> bool,
    {
        unsafe {
            sys::SherpaOnnxOfflineMachineTranslationTranslateStream(
                self.ptr,
                stream.ptr,
                Some(chunk_callback_trampoline::<F>),
                &mut callback as *mut F as *mut c_void,
            )
        }
    }
}

unsafe extern "C" fn chunk_callback_trampoline<F>(
    chunk: *const sys::OfflineTranslationChunkResult,
    progress: f32,
    arg: *mut c_void,
) -> i32
where
    F: FnMut(&OfflineTranslationChunk, f32) -> bool,
{
    // The C function invokes the callback synchronously and does not retain this pointer.
    let cb = &mut *(arg as *mut F);
    // The chunk and its pointers are only valid during the callback.
    let chunk = OfflineTranslationChunk::from_sys(chunk);
    // The C function stops when the callback returns zero and continues on a
    // non-zero value, so `true` must reach it as a non-zero integer.
    i32::from(cb(&chunk, progress))
}

impl Drop for OfflineMachineTranslation {
    fn drop(&mut self) {
        unsafe {
            if !self
                .ptr
                .is_null()
            {
                sys::SherpaOnnxDestroyOfflineMachineTranslation(self.ptr);
            }
        }
    }
}

/// One translation request.
///
/// Set the source text with [`set_source_text`](Self::set_source_text), adjust
/// per-request options with [`set_option`](Self::set_option), translate it
/// through the translator, then read the result with
/// [`get_result`](Self::get_result) or
/// [`result_as_json`](Self::result_as_json).
///
/// A stream can be moved to another thread (`Send`), but cannot be shared
/// across threads without synchronization (`!Sync`): its methods mutate native
/// state even through shared references. To share a stream, use
/// [`Mutex`](std::sync::Mutex) and hold the lock for the entire translation,
/// including its callback.
///
/// ```compile_fail
/// use sherpa_onnx::OfflineTextStream;
///
/// fn require_sync<T: Sync>() {}
/// require_sync::<OfflineTextStream>();
/// ```
pub struct OfflineTextStream {
    ptr: *const sys::OfflineTextStream,
}

// SAFETY: The stream exclusively owns its native text, options, and result,
// with no thread-affine resources. Moving ownership does not allow concurrent
// access; the raw pointer keeps the stream !Sync.
unsafe impl Send for OfflineTextStream {}

impl OfflineTextStream {
    /// Set the source UTF-8 text and clear the previous result.
    pub fn set_source_text(&self, text: &str) {
        let text = CString::new(text).unwrap();
        unsafe { sys::SherpaOnnxOfflineTextStreamSetSourceText(self.ptr, text.as_ptr()) }
    }

    /// Set a per-request option.
    ///
    /// VoxNexus recognizes the string options `source_language` and
    /// `target_language` and the integer options `max_source_tokens`,
    /// `max_new_tokens`, and `split_text`, which are passed as strings.
    pub fn set_option(&self, key: &str, value: &str) {
        let key = CString::new(key).unwrap();
        let value = CString::new(value).unwrap();
        unsafe { sys::SherpaOnnxOfflineTextStreamSetOption(self.ptr, key.as_ptr(), value.as_ptr()) }
    }

    /// Return true when a per-request option has been assigned.
    pub fn has_option(&self, key: &str) -> bool {
        let key = CString::new(key).unwrap();
        unsafe { sys::SherpaOnnxOfflineTextStreamHasOption(self.ptr, key.as_ptr()) != 0 }
    }

    /// Return a per-request option, or an empty string when it is absent.
    pub fn get_option(&self, key: &str) -> String {
        let key = CString::new(key).unwrap();
        unsafe {
            cstr_to_string(sys::SherpaOnnxOfflineTextStreamGetOption(
                self.ptr,
                key.as_ptr(),
            ))
        }
    }

    /// Return the result of the last translation as an indented JSON string.
    pub fn result_as_json(&self) -> Option<String> {
        unsafe {
            let p = sys::SherpaOnnxOfflineMachineTranslationGetResultAsJson(self.ptr);
            if p.is_null() {
                return None;
            }

            let json = cstr_to_string(p);
            sys::SherpaOnnxOfflineMachineTranslationFreeText(p);
            Some(json)
        }
    }

    /// Return the result of the last translation.
    pub fn get_result(&self) -> Option<OfflineTranslationResult> {
        unsafe {
            let ptr = sys::SherpaOnnxOfflineMachineTranslationGetResult(self.ptr);
            if ptr.is_null() {
                return None;
            }

            let result = OfflineTranslationResult::from_sys(ptr);
            sys::SherpaOnnxOfflineMachineTranslationDestroyResult(ptr);
            Some(result)
        }
    }
}

impl Drop for OfflineTextStream {
    fn drop(&mut self) {
        unsafe {
            if !self
                .ptr
                .is_null()
            {
                sys::SherpaOnnxOfflineMachineTranslationDestroyStream(self.ptr);
            }
        }
    }
}

#[cfg(test)]
mod callback_tests {
    use super::*;

    struct Fixture {
        source_text: CString,
        text: CString,
        finish_reason: CString,
        token_ids: Vec<i64>,
    }

    impl Fixture {
        fn new() -> Self {
            Self {
                source_text: CString::new("hello").unwrap(),
                text: CString::new("ni hao").unwrap(),
                finish_reason: CString::new("eos").unwrap(),
                token_ids: vec![11, 22, 33],
            }
        }

        fn chunk(&self) -> sys::OfflineTranslationChunkResult {
            sys::OfflineTranslationChunkResult {
                source_begin: 0,
                source_end: 5,
                source_text: self
                    .source_text
                    .as_ptr(),
                text: self
                    .text
                    .as_ptr(),
                token_ids: self
                    .token_ids
                    .as_ptr(),
                num_token_ids: self
                    .token_ids
                    .len() as i32,
                input_tokens: 4,
                generated_tokens: 3,
                finish_reason: self
                    .finish_reason
                    .as_ptr(),
            }
        }
    }

    fn invoke<F>(callback: &mut F, chunk: *const sys::OfflineTranslationChunkResult) -> i32
    where
        F: FnMut(&OfflineTranslationChunk, f32) -> bool,
    {
        let arg = callback as *mut F as *mut c_void;
        unsafe { chunk_callback_trampoline::<F>(chunk, 0.5, arg) }
    }

    #[test]
    fn trampoline_copies_the_chunk() {
        let fixture = Fixture::new();
        let chunk = fixture.chunk();

        let mut seen = Vec::new();
        let mut callback = |c: &OfflineTranslationChunk, progress: f32| {
            seen.push((
                c.text
                    .clone(),
                c.token_ids
                    .clone(),
                progress,
            ));
            true
        };
        invoke(&mut callback, &chunk);

        assert_eq!(seen, [("ni hao".to_string(), vec![11, 22, 33], 0.5_f32)]);
    }

    // The native side cancels when the callback returns zero and continues on
    // any other value, so `true` must map to a non-zero integer.
    #[test]
    fn trampoline_maps_true_to_continue_and_false_to_cancel() {
        let fixture = Fixture::new();
        let chunk = fixture.chunk();

        let mut keep_going = |_: &OfflineTranslationChunk, _: f32| true;
        assert_ne!(invoke(&mut keep_going, &chunk), 0);

        let mut stop = |_: &OfflineTranslationChunk, _: f32| false;
        assert_eq!(invoke(&mut stop, &chunk), 0);
    }
}
