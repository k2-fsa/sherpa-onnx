//! Voice activity detection and buffering helpers.
//!
//! See `rust-api-examples/examples/silero_vad_remove_silence.rs` for a complete
//! example that removes non-speech segments from a WAV file.

use crate::utils::to_c_ptr;
use crate::OnlineStream;
use serde::{Deserialize, Serialize};
use std::ffi::CString;
use std::slice;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use sherpa_onnx_sys as sys;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
/// Silero VAD configuration.
pub struct SileroVadModelConfig {
    pub model: Option<String>,
    pub threshold: f32,
    pub min_silence_duration: f32,
    pub min_speech_duration: f32,
    pub window_size: i32,
    pub max_speech_duration: f32,
}

impl SileroVadModelConfig {
    fn to_sys(&self, cstrings: &mut Vec<CString>) -> sys::SileroVadModelConfig {
        sys::SileroVadModelConfig {
            model: to_c_ptr(&self.model, cstrings),
            threshold: self.threshold,
            min_silence_duration: self.min_silence_duration,
            min_speech_duration: self.min_speech_duration,
            window_size: self.window_size,
            max_speech_duration: self.max_speech_duration,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
/// Ten VAD configuration.
pub struct TenVadModelConfig {
    pub model: Option<String>,
    pub threshold: f32,
    pub min_silence_duration: f32,
    pub min_speech_duration: f32,
    pub window_size: i32,
    pub max_speech_duration: f32,
}

impl TenVadModelConfig {
    fn to_sys(&self, cstrings: &mut Vec<CString>) -> sys::TenVadModelConfig {
        sys::TenVadModelConfig {
            model: to_c_ptr(&self.model, cstrings),
            threshold: self.threshold,
            min_silence_duration: self.min_silence_duration,
            min_speech_duration: self.min_speech_duration,
            window_size: self.window_size,
            max_speech_duration: self.max_speech_duration,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
/// FireRed VAD configuration.
///
/// The window size is fixed by the model, so there is no `window_size` field.
pub struct FireRedVadModelConfig {
    pub model: Option<String>,
    pub threshold: f32,
    pub min_silence_duration: f32,
    pub min_speech_duration: f32,
    pub max_speech_duration: f32,
}

impl FireRedVadModelConfig {
    fn to_sys(&self, cstrings: &mut Vec<CString>) -> sys::FireRedVadModelConfig {
        sys::FireRedVadModelConfig {
            model: to_c_ptr(&self.model, cstrings),
            threshold: self.threshold,
            min_silence_duration: self.min_silence_duration,
            min_speech_duration: self.min_speech_duration,
            max_speech_duration: self.max_speech_duration,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
/// Top-level model configuration for [`VoiceActivityDetector`].
///
/// Configure exactly one model family for typical use.
pub struct VadModelConfig {
    pub silero_vad: SileroVadModelConfig,
    pub ten_vad: TenVadModelConfig,
    pub fire_red_vad: FireRedVadModelConfig,
    /// Retained for compatibility. VAD reads the rate from model metadata.
    pub sample_rate: i32,
    pub num_threads: i32,
    pub provider: Option<String>,
    pub debug: bool,
}

impl VadModelConfig {
    fn to_sys(&self, cstrings: &mut Vec<CString>) -> sys::VadModelConfig {
        sys::VadModelConfig {
            silero_vad: self
                .silero_vad
                .to_sys(cstrings),
            ten_vad: self
                .ten_vad
                .to_sys(cstrings),
            fire_red_vad: self
                .fire_red_vad
                .to_sys(cstrings),
            sample_rate: 0,
            num_threads: self.num_threads,
            provider: to_c_ptr(&self.provider, cstrings),
            debug: self.debug as i32,
        }
    }
}

/// Circular sample buffer used by some VAD workflows.
pub struct CircularBuffer {
    ptr: *const sys::CircularBuffer,
}

// SAFETY: The sherpa-onnx C library is thread-safe for single-object usage.
unsafe impl Send for CircularBuffer {}
unsafe impl Sync for CircularBuffer {}

impl CircularBuffer {
    /// Create a new buffer with capacity measured in samples.
    pub fn new(capacity: i32) -> Option<Self> {
        let ptr = unsafe { sys::SherpaOnnxCreateCircularBuffer(capacity) };
        if ptr.is_null() {
            None
        } else {
            Some(Self { ptr })
        }
    }

    /// Append samples to the tail of the buffer.
    pub fn push(&self, samples: &[f32]) {
        unsafe {
            sys::SherpaOnnxCircularBufferPush(self.ptr, samples.as_ptr(), samples.len() as i32)
        }
    }

    /// Copy `n` samples starting at `start_index`.
    pub fn get(&self, start_index: i64, n: i32) -> Vec<f32> {
        unsafe {
            let p = sys::SherpaOnnxCircularBufferGet(self.ptr, start_index, n);
            if p.is_null() {
                return vec![];
            }
            let slice = slice::from_raw_parts(p, n as usize);
            let result = slice.to_vec();
            sys::SherpaOnnxCircularBufferFree(p);
            result
        }
    }

    /// Drop `n` samples from the head of the buffer.
    pub fn pop(&self, n: i32) {
        unsafe { sys::SherpaOnnxCircularBufferPop(self.ptr, n) }
    }

    /// Return the number of samples currently stored.
    pub fn size(&self) -> i32 {
        unsafe { sys::SherpaOnnxCircularBufferSize(self.ptr) }
    }

    /// Return the logical head position.
    pub fn head(&self) -> i64 {
        unsafe { sys::SherpaOnnxCircularBufferHead(self.ptr) }
    }

    /// Clear the buffer.
    pub fn reset(&self) {
        unsafe { sys::SherpaOnnxCircularBufferReset(self.ptr) }
    }
}

impl Drop for CircularBuffer {
    fn drop(&mut self) {
        unsafe { sys::SherpaOnnxDestroyCircularBuffer(self.ptr) }
    }
}

/// One detected speech segment.
pub struct SpeechSegment {
    ptr: *const sys::SpeechSegment,
}

/// State attached to an [`OnlineStream`] created by a [`VoiceActivityDetector`].
pub struct VadState {
    // OnlineStream drops the native stream before releasing this reference.
    owner: Arc<DetectorHandle>,
    input_sample_rate: Option<i32>,
    input_finished: bool,
}

impl OnlineStream<VadState> {
    /// Append audio at the input rate. Returns false after end of input,
    /// for non-positive rates or if the rate changes before reset.
    pub fn accept_waveform(&mut self, sample_rate: i32, samples: &[f32]) -> bool {
        if self
            .state
            .input_finished
            || sample_rate <= 0
            || self
                .state
                .input_sample_rate
                .is_some_and(|rate| rate != sample_rate)
            || samples.len() > i32::MAX as usize
        {
            return false;
        }
        if !samples.is_empty() {
            self.append_samples(sample_rate, samples);
            self.state
                .input_sample_rate = Some(sample_rate);
        }
        true
    }

    /// Finish supplying audio. Call [`VoiceActivityDetector::flush_with_stream`]
    /// to process trailing windows and finalize speech.
    pub fn input_finished(&mut self) {
        if !self
            .state
            .input_finished
        {
            self.finish_input();
            self.state
                .input_finished = true;
        }
    }
}

// SAFETY: The sherpa-onnx C library is thread-safe for single-object usage.
unsafe impl Send for SpeechSegment {}
unsafe impl Sync for SpeechSegment {}

impl SpeechSegment {
    /// Start index in samples at the VAD model rate.
    pub fn start(&self) -> i64 {
        unsafe { (*self.ptr).start }
    }

    /// Borrow the segment samples.
    pub fn samples(&self) -> &[f32] {
        unsafe { slice::from_raw_parts((*self.ptr).samples, (*self.ptr).n as usize) }
    }

    /// Return the number of samples in the segment.
    pub fn n(&self) -> i32 {
        unsafe { (*self.ptr).n }
    }
}

impl Drop for SpeechSegment {
    fn drop(&mut self) {
        unsafe { sys::SherpaOnnxDestroySpeechSegment(self.ptr) }
    }
}

struct DetectorHandle(*const sys::VoiceActivityDetector);

// SAFETY: The detector serializes model inference. Streams are independent,
// and each stream's queue is protected by exclusive access or a mutex.
unsafe impl Send for DetectorHandle {}
unsafe impl Sync for DetectorHandle {}

impl Drop for DetectorHandle {
    fn drop(&mut self) {
        unsafe { sys::SherpaOnnxDestroyVoiceActivityDetector(self.0) }
    }
}

/// Voice activity detector that emits speech segments.
pub struct VoiceActivityDetector {
    handle: Arc<DetectorHandle>,
    default_stream: OnceLock<Mutex<OnlineStream<VadState>>>,
}

impl VoiceActivityDetector {
    /// Create a detector and an internal result buffer.
    pub fn create(config: &VadModelConfig, buffer_size_in_seconds: f32) -> Option<Self> {
        let mut cstrings = Vec::new();
        let sys_config = config.to_sys(&mut cstrings);

        let ptr = unsafe {
            sys::SherpaOnnxCreateVoiceActivityDetector(&sys_config, buffer_size_in_seconds)
        };

        if ptr.is_null() {
            None
        } else {
            Some(Self {
                handle: Arc::new(DetectorHandle(ptr)),
                default_stream: OnceLock::new(),
            })
        }
    }

    /// Return the sample rate used by the loaded VAD model.
    pub fn sample_rate(&self) -> i32 {
        unsafe {
            sys::SherpaOnnxVoiceActivityDetectorSampleRate(
                self.handle
                    .0,
            )
        }
    }

    /// Create an independent stream that keeps this detector's model alive.
    ///
    /// Use the stream only with this detector. Foreign streams are rejected
    /// before entering the C API. Mutating operations require exclusive access,
    /// including copying the front segment while the native queue owns it.
    pub fn create_stream(&self) -> Option<OnlineStream<VadState>> {
        let ptr = unsafe {
            sys::SherpaOnnxVoiceActivityDetectorCreateStream(
                self.handle
                    .0,
            )
        };
        if ptr.is_null() {
            return None;
        }
        Some(OnlineStream {
            ptr,
            state: VadState {
                owner: Arc::clone(&self.handle),
                input_sample_rate: None,
                input_finished: false,
            },
        })
    }

    fn owns(&self, stream: &OnlineStream<VadState>) -> bool {
        Arc::ptr_eq(
            &self.handle,
            &stream
                .state
                .owner,
        )
    }

    /// Check whether the stream has a VAD model window ready to process.
    pub fn is_ready(&self, stream: &OnlineStream<VadState>) -> bool {
        if !self.owns(stream) {
            return false;
        }
        unsafe {
            sys::SherpaOnnxVoiceActivityDetectorIsReady(
                self.handle
                    .0,
                stream.ptr,
            ) != 0
        }
    }

    /// Process one ready VAD model window.
    pub fn process(&self, stream: &mut OnlineStream<VadState>) {
        if !self.owns(stream) {
            return;
        }
        unsafe {
            sys::SherpaOnnxVoiceActivityDetectorProcess(
                self.handle
                    .0,
                stream.ptr,
            )
        }
    }

    /// Return `true` when the stream has no completed speech segments.
    pub fn is_empty_with_stream(&self, stream: &OnlineStream<VadState>) -> bool {
        if !self.owns(stream) {
            return true;
        }
        unsafe {
            sys::SherpaOnnxVoiceActivityDetectorEmptyWithStream(
                self.handle
                    .0,
                stream.ptr,
            ) != 0
        }
    }

    /// Return `true` while the stream is currently inside a speech segment.
    pub fn detected_with_stream(&self, stream: &OnlineStream<VadState>) -> bool {
        if !self.owns(stream) {
            return false;
        }
        unsafe {
            sys::SherpaOnnxVoiceActivityDetectorDetectedWithStream(
                self.handle
                    .0,
                stream.ptr,
            ) != 0
        }
    }

    /// Remove the first completed segment from a stream.
    pub fn pop_with_stream(&self, stream: &mut OnlineStream<VadState>) {
        if !self.owns(stream) {
            return;
        }
        unsafe {
            sys::SherpaOnnxVoiceActivityDetectorPopWithStream(
                self.handle
                    .0,
                stream.ptr,
            )
        }
    }

    /// Remove all completed segments from a stream without resetting detection.
    pub fn clear_with_stream(&self, stream: &mut OnlineStream<VadState>) {
        if !self.owns(stream) {
            return;
        }
        unsafe {
            sys::SherpaOnnxVoiceActivityDetectorClearWithStream(
                self.handle
                    .0,
                stream.ptr,
            )
        }
    }

    /// Return and own the first completed speech segment, if any.
    pub fn front_with_stream(&self, stream: &mut OnlineStream<VadState>) -> Option<SpeechSegment> {
        if self.is_empty_with_stream(stream) {
            return None;
        }

        unsafe {
            let ptr = sys::SherpaOnnxVoiceActivityDetectorFrontWithStream(
                self.handle
                    .0,
                stream.ptr,
            );
            if ptr.is_null() {
                None
            } else {
                Some(SpeechSegment { ptr })
            }
        }
    }

    /// Return and own the current in-progress speech segment, if any.
    pub fn current_segment(&self, stream: &mut OnlineStream<VadState>) -> Option<SpeechSegment> {
        if !self.owns(stream) {
            return None;
        }
        unsafe {
            let ptr = sys::SherpaOnnxVoiceActivityDetectorCurrentSegmentWithStream(
                self.handle
                    .0,
                stream.ptr,
            );
            if ptr.is_null() {
                None
            } else {
                Some(SpeechSegment { ptr })
            }
        }
    }

    /// Reset a stream for a new recording.
    pub fn reset_with_stream(&self, stream: &mut OnlineStream<VadState>) {
        if !self.owns(stream) {
            return;
        }
        unsafe {
            sys::SherpaOnnxVoiceActivityDetectorResetWithStream(
                self.handle
                    .0,
                stream.ptr,
            )
        }
        stream
            .state
            .input_sample_rate = None;
        stream
            .state
            .input_finished = false;
    }

    /// Finish input, process trailing windows, and finalize ongoing speech.
    pub fn flush_with_stream(&self, stream: &mut OnlineStream<VadState>) {
        if !self.owns(stream) {
            return;
        }
        unsafe {
            sys::SherpaOnnxVoiceActivityDetectorFlushWithStream(
                self.handle
                    .0,
                stream.ptr,
            )
        }
        stream
            .state
            .input_finished = true;
    }

    fn default_stream(&self) -> MutexGuard<'_, OnlineStream<VadState>> {
        self.default_stream
            .get_or_init(|| {
                Mutex::new(
                    self.create_stream()
                        .expect("Failed to create VAD stream"),
                )
            })
            .lock()
            .unwrap()
    }

    /// Feed audio at the model rate to the private default stream.
    /// Call [`Self::reset`] before feeding more audio after [`Self::flush`].
    pub fn accept_waveform(&self, samples: &[f32]) {
        let mut stream = self.default_stream();
        let rate = self.sample_rate();
        for chunk in samples.chunks((rate / 5).max(1) as usize) {
            if !stream.accept_waveform(rate, chunk) {
                return;
            }
            while self.is_ready(&stream) {
                self.process(&mut stream);
            }
        }
    }

    /// Return true if the default stream has no queued segments.
    pub fn is_empty(&self) -> bool {
        self.is_empty_with_stream(&self.default_stream())
    }

    /// Return true if the default stream is detecting speech.
    pub fn detected(&self) -> bool {
        self.detected_with_stream(&self.default_stream())
    }

    /// Drop the front speech segment, if any.
    pub fn pop(&self) {
        self.pop_with_stream(&mut self.default_stream());
    }

    /// Remove all queued segments.
    pub fn clear(&self) {
        self.clear_with_stream(&mut self.default_stream());
    }

    /// Copy the first queued segment, if any.
    pub fn front(&self) -> Option<SpeechSegment> {
        self.front_with_stream(&mut self.default_stream())
    }

    /// Reset the default stream for a new recording.
    pub fn reset(&self) {
        self.reset_with_stream(&mut self.default_stream());
    }

    /// Finalize any buffered speech on the default stream.
    pub fn flush(&self) {
        self.flush_with_stream(&mut self.default_stream());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CStr;

    #[test]
    fn fire_red_vad_config_is_passed_to_c() {
        let config = VadModelConfig {
            fire_red_vad: FireRedVadModelConfig {
                model: Some("fire_red_vad.onnx".to_string()),
                threshold: 0.4,
                min_silence_duration: 0.1,
                min_speech_duration: 0.2,
                max_speech_duration: 8.0,
            },
            ..Default::default()
        };

        let mut cstrings = Vec::new();
        let c = config.to_sys(&mut cstrings);

        assert!(c
            .silero_vad
            .model
            .is_null());
        assert!(c
            .ten_vad
            .model
            .is_null());

        let model = unsafe {
            CStr::from_ptr(
                c.fire_red_vad
                    .model,
            )
        };
        assert_eq!(
            model
                .to_str()
                .unwrap(),
            "fire_red_vad.onnx"
        );
        assert_eq!(
            c.fire_red_vad
                .threshold,
            0.4
        );
        assert_eq!(
            c.fire_red_vad
                .min_silence_duration,
            0.1
        );
        assert_eq!(
            c.fire_red_vad
                .min_speech_duration,
            0.2
        );
        assert_eq!(
            c.fire_red_vad
                .max_speech_duration,
            8.0
        );
    }
}
