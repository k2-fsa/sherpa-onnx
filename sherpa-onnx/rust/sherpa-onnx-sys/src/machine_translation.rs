#![allow(non_camel_case_types)]
#![allow(non_snake_case)]
#![allow(non_upper_case_globals)]

use std::os::raw::{c_char, c_float, c_void};

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OfflineMachineTranslationVoxNexusModelConfig {
    pub encoder: *const c_char,
    pub decoder: *const c_char,
    pub tokenizer: *const c_char,
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OfflineMachineTranslationModelConfig {
    pub voxnexus: OfflineMachineTranslationVoxNexusModelConfig,
    pub num_threads: i32,
    pub provider: *const c_char,
    pub debug: i32,
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OfflineMachineTranslationConfig {
    pub model: OfflineMachineTranslationModelConfig,
    pub source_language: *const c_char,
    pub target_language: *const c_char,
    pub max_source_tokens: i32,
    pub max_new_tokens: i32,
    pub split_text: i32,
}

#[repr(C)]
pub struct OfflineMachineTranslation {
    _private: [u8; 0],
}

#[repr(C)]
pub struct OfflineTextStream {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OfflineTranslationChunkResult {
    pub source_begin: i64,
    pub source_end: i64,
    pub source_text: *const c_char,
    pub text: *const c_char,
    pub token_ids: *const i64,
    pub num_token_ids: i32,
    pub input_tokens: i64,
    pub generated_tokens: i64,
    pub finish_reason: *const c_char,
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OfflineTranslationResult {
    pub text: *const c_char,
    pub source_language: *const c_char,
    pub target_language: *const c_char,
    pub chunks: *const OfflineTranslationChunkResult,
    pub num_chunks: i32,
    pub input_tokens: i64,
    pub generated_tokens: i64,
    pub complete: i32,
    pub cancelled: i32,
    pub error: *const c_char,
}

pub type SherpaOnnxOfflineMachineTranslationCallback = Option<
    unsafe extern "C" fn(
        chunk: *const OfflineTranslationChunkResult,
        progress: c_float,
        user_data: *mut c_void,
    ) -> i32,
>;

extern "C" {
    pub fn SherpaOnnxCreateOfflineMachineTranslation(
        config: *const OfflineMachineTranslationConfig,
    ) -> *const OfflineMachineTranslation;

    pub fn SherpaOnnxDestroyOfflineMachineTranslation(translator: *const OfflineMachineTranslation);

    pub fn SherpaOnnxOfflineMachineTranslationCreateStream(
        translator: *const OfflineMachineTranslation,
    ) -> *const OfflineTextStream;

    pub fn SherpaOnnxOfflineMachineTranslationDestroyStream(stream: *const OfflineTextStream);

    pub fn SherpaOnnxOfflineTextStreamSetSourceText(
        stream: *const OfflineTextStream,
        text: *const c_char,
    );

    pub fn SherpaOnnxOfflineTextStreamSetOption(
        stream: *const OfflineTextStream,
        key: *const c_char,
        value: *const c_char,
    );

    pub fn SherpaOnnxOfflineTextStreamHasOption(
        stream: *const OfflineTextStream,
        key: *const c_char,
    ) -> i32;

    pub fn SherpaOnnxOfflineTextStreamGetOption(
        stream: *const OfflineTextStream,
        key: *const c_char,
    ) -> *const c_char;

    pub fn SherpaOnnxOfflineMachineTranslationTranslateStream(
        translator: *const OfflineMachineTranslation,
        stream: *const OfflineTextStream,
        callback: SherpaOnnxOfflineMachineTranslationCallback,
        user_data: *mut c_void,
    );

    pub fn SherpaOnnxOfflineMachineTranslationGetResultAsJson(
        stream: *const OfflineTextStream,
    ) -> *const c_char;

    pub fn SherpaOnnxOfflineMachineTranslationGetResult(
        stream: *const OfflineTextStream,
    ) -> *const OfflineTranslationResult;

    pub fn SherpaOnnxOfflineMachineTranslationDestroyResult(
        result: *const OfflineTranslationResult,
    );

    pub fn SherpaOnnxOfflineMachineTranslationFreeText(text: *const c_char);
}
