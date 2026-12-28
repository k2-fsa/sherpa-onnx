//! Voice activity detection and buffering helpers.
//!
//! See `rust-api-examples/examples/silero_vad_remove_silence.rs` for a complete
//! example that removes non-speech segments from a WAV file.

use crate::utils::to_c_ptr;
use serde::{Deserialize, Serialize};
use std::ffi::CString;
use std::slice;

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
            sample_rate: self.sample_rate,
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

/// Input stream owned by a [`VoiceActivityDetector`].
///
/// This is intentionally a distinct type from [`crate::OnlineStream`]. A VAD
/// stream has detector-specific state and must not be passed to an ASR or
/// speaker-embedding API.
pub struct VadStream {
    pub(crate) ptr: *const sys::OnlineStream,
    sample_rate: i32,
    input_sample_rate: Option<i32>,
    input_finished: bool,
}

// SAFETY: The native stream synchronizes its own state. Mutating methods on
// this wrapper require `&mut self`, so safe Rust cannot concurrently mutate one
// stream while another method is copying or removing a segment.
unsafe impl Send for VadStream {}
unsafe impl Sync for VadStream {}

impl VadStream {
    /// Append one chunk of waveform samples. Returns `false` if its sample
    /// rate differs from the first chunk in this stream.
    pub fn accept_waveform(&mut self, sample_rate: i32, samples: &[f32]) -> bool {
        if self.input_finished {
            return false;
        }
        match self.input_sample_rate {
            Some(expected) if sample_rate != expected => return false,
            None => self.input_sample_rate = Some(sample_rate),
            _ => {}
        }
        unsafe {
            sys::SherpaOnnxOnlineStreamAcceptWaveform(
                self.ptr,
                sample_rate,
                samples.as_ptr(),
                samples.len() as i32,
            )
        }
        true
    }

    /// Mark the end of input so the detector can flush trailing context.
    pub fn input_finished(&mut self) {
        if !self.input_finished {
            unsafe { sys::SherpaOnnxOnlineStreamInputFinished(self.ptr) }
            self.input_finished = true;
        }
    }

    /// Return the model sample rate expected by this stream.
    pub fn sample_rate(&self) -> i32 {
        self.sample_rate
    }
}

impl Drop for VadStream {
    fn drop(&mut self) {
        unsafe { sys::SherpaOnnxDestroyOnlineStream(self.ptr) }
    }
}

// SAFETY: The sherpa-onnx C library is thread-safe for single-object usage.
unsafe impl Send for SpeechSegment {}
unsafe impl Sync for SpeechSegment {}

impl SpeechSegment {
    /// Start index, in samples, relative to the input seen so far.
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

/// Voice activity detector that emits speech segments.
pub struct VoiceActivityDetector {
    ptr: *const sys::VoiceActivityDetector,
}

// SAFETY: The sherpa-onnx C library is thread-safe for single-object usage.
unsafe impl Send for VoiceActivityDetector {}
unsafe impl Sync for VoiceActivityDetector {}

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
            Some(Self { ptr })
        }
    }

    /// Return the sample rate used by the loaded VAD model.
    pub fn sample_rate(&self) -> i32 {
        unsafe { sys::SherpaOnnxVoiceActivityDetectorSampleRate(self.ptr) }
    }

    /// Create an independent stream that shares this detector's model.
    ///
    /// The stream must be dropped before the detector. Feed it with
    /// [`VadStream::accept_waveform`], then call [`Self::is_ready`] and
    /// [`Self::process`] for each ready model window.
    pub fn create_stream(&self) -> Option<VadStream> {
        let sample_rate = self.sample_rate();
        let ptr = unsafe { sys::SherpaOnnxVoiceActivityDetectorCreateStream(self.ptr) };
        if ptr.is_null() {
            None
        } else {
            Some(VadStream {
                ptr,
                sample_rate,
                input_sample_rate: None,
                input_finished: false,
            })
        }
    }

    /// Check whether the stream has a VAD model window ready to process.
    pub fn is_ready(&self, stream: &VadStream) -> bool {
        unsafe { sys::SherpaOnnxVoiceActivityDetectorIsReady(self.ptr, stream.ptr) != 0 }
    }

    /// Process one ready VAD model window.
    pub fn process(&self, stream: &mut VadStream) {
        unsafe { sys::SherpaOnnxVoiceActivityDetectorProcess(self.ptr, stream.ptr) }
    }

    /// Return `true` when the stream has no completed speech segments.
    pub fn is_empty_with_stream(&self, stream: &VadStream) -> bool {
        unsafe { sys::SherpaOnnxVoiceActivityDetectorEmptyWithStream(self.ptr, stream.ptr) != 0 }
    }

    /// Return `true` while the stream is currently inside a speech segment.
    pub fn detected_with_stream(&self, stream: &VadStream) -> bool {
        unsafe { sys::SherpaOnnxVoiceActivityDetectorDetectedWithStream(self.ptr, stream.ptr) != 0 }
    }

    /// Remove the first completed segment from a stream.
    pub fn pop_with_stream(&self, stream: &mut VadStream) {
        unsafe { sys::SherpaOnnxVoiceActivityDetectorPopWithStream(self.ptr, stream.ptr) }
    }

    /// Remove all completed segments from a stream without resetting detection.
    pub fn clear_with_stream(&self, stream: &mut VadStream) {
        unsafe { sys::SherpaOnnxVoiceActivityDetectorClearWithStream(self.ptr, stream.ptr) }
    }

    /// Return and own the first completed speech segment, if any.
    pub fn front_with_stream(&self, stream: &mut VadStream) -> Option<SpeechSegment> {
        if self.is_empty_with_stream(stream) {
            return None;
        }

        unsafe {
            let ptr = sys::SherpaOnnxVoiceActivityDetectorFrontWithStream(self.ptr, stream.ptr);
            if ptr.is_null() {
                None
            } else {
                Some(SpeechSegment { ptr })
            }
        }
    }

    /// Return and own the current in-progress speech segment, if any.
    pub fn current_segment(&self, stream: &mut VadStream) -> Option<SpeechSegment> {
        unsafe {
            let ptr = sys::SherpaOnnxVoiceActivityDetectorCurrentSegmentWithStream(
                self.ptr, stream.ptr,
            );
            if ptr.is_null() {
                None
            } else {
                Some(SpeechSegment { ptr })
            }
        }
    }

    /// Reset a stream for a new recording.
    pub fn reset_with_stream(&self, stream: &mut VadStream) {
        unsafe { sys::SherpaOnnxVoiceActivityDetectorResetWithStream(self.ptr, stream.ptr) }
        stream.input_sample_rate = None;
        stream.input_finished = false;
    }

    /// Finish input, process trailing windows, and finalize ongoing speech.
    pub fn flush_with_stream(&self, stream: &mut VadStream) {
        unsafe { sys::SherpaOnnxVoiceActivityDetectorFlushWithStream(self.ptr, stream.ptr) }
        stream.input_finished = true;
    }

    /// Feed waveform samples to the detector.
    pub fn accept_waveform(&self, samples: &[f32]) {
        unsafe {
            sys::SherpaOnnxVoiceActivityDetectorAcceptWaveform(
                self.ptr,
                samples.as_ptr(),
                samples.len() as i32,
            )
        }
    }

    /// Return `true` if there are no queued speech segments.
    pub fn is_empty(&self) -> bool {
        unsafe { sys::SherpaOnnxVoiceActivityDetectorEmpty(self.ptr) != 0 }
    }

    /// Return `true` if speech is currently being detected.
    pub fn detected(&self) -> bool {
        unsafe { sys::SherpaOnnxVoiceActivityDetectorDetected(self.ptr) != 0 }
    }

    /// Drop the front speech segment, if any.
    pub fn pop(&self) {
        unsafe { sys::SherpaOnnxVoiceActivityDetectorPop(self.ptr) }
    }

    /// Remove all queued segments.
    pub fn clear(&self) {
        unsafe { sys::SherpaOnnxVoiceActivityDetectorClear(self.ptr) }
    }

    /// Borrow the front speech segment, if available.
    pub fn front(&self) -> Option<SpeechSegment> {
        if self.is_empty() {
            return None;
        }

        unsafe {
            let ptr = sys::SherpaOnnxVoiceActivityDetectorFront(self.ptr);
            if ptr.is_null() {
                None
            } else {
                Some(SpeechSegment { ptr })
            }
        }
    }

    /// Reset the detector state.
    pub fn reset(&self) {
        unsafe { sys::SherpaOnnxVoiceActivityDetectorReset(self.ptr) }
    }

    /// Flush any buffered trailing speech into the output queue.
    pub fn flush(&self) {
        unsafe { sys::SherpaOnnxVoiceActivityDetectorFlush(self.ptr) }
    }
}

impl Drop for VoiceActivityDetector {
    fn drop(&mut self) {
        unsafe { sys::SherpaOnnxDestroyVoiceActivityDetector(self.ptr) }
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

        assert!(c.silero_vad.model.is_null());
        assert!(c.ten_vad.model.is_null());

        let model = unsafe { CStr::from_ptr(c.fire_red_vad.model) };
        assert_eq!(model.to_str().unwrap(), "fire_red_vad.onnx");
        assert_eq!(c.fire_red_vad.threshold, 0.4);
        assert_eq!(c.fire_red_vad.min_silence_duration, 0.1);
        assert_eq!(c.fire_red_vad.min_speech_duration, 0.2);
        assert_eq!(c.fire_red_vad.max_speech_duration, 8.0);
    }
}
