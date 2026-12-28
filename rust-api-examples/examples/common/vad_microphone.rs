// Shared by the simulated streaming microphone examples.
use anyhow::{bail, Result};
use sherpa_onnx::{DisplayManager, OfflineRecognizer, SpeechSegment, VoiceActivityDetector};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Receiver;
use std::time::{Duration, Instant};

pub fn recognize(
    vad: &VoiceActivityDetector,
    recognizer: &OfflineRecognizer,
    mic_sample_rate: i32,
    rx: Receiver<Vec<f32>>,
    stop: &AtomicBool,
) -> Result<()> {
    let mut stream = vad
        .create_stream()
        .ok_or_else(|| anyhow::anyhow!("Failed to create VAD stream"))?;
    let mut display = DisplayManager::new();
    let mut last_update = Instant::now();

    let mut decode = |segment: SpeechSegment, is_final: bool| {
        let asr = recognizer.create_stream();
        asr.accept_waveform(vad.sample_rate(), segment.samples());
        recognizer.decode(&asr);
        if let Some(result) = asr.get_result() {
            display.update_text(&result.text);
            if is_final {
                display.finalize_sentence();
                display.render_now();
            } else {
                display.render();
            }
        }
    };

    loop {
        let samples = if stop.load(Ordering::SeqCst) {
            None
        } else {
            rx.recv().ok()
        };
        if let Some(samples) = &samples {
            if !stream.accept_waveform(mic_sample_rate, samples) {
                bail!("VAD rejected input at {mic_sample_rate} Hz");
            }
            while vad.is_ready(&stream) {
                vad.process(&mut stream);
            }
        } else {
            vad.flush_with_stream(&mut stream);
        }

        while let Some(segment) = vad.front_with_stream(&mut stream) {
            vad.pop_with_stream(&mut stream);
            decode(segment, true);
        }
        if samples.is_none() {
            break;
        }

        // Preview only the current utterance, in the model's sample rate.
        if last_update.elapsed() >= Duration::from_millis(200) {
            if let Some(segment) = vad.current_segment(&mut stream) {
                decode(segment, false);
            }
            last_update = Instant::now();
        }
    }
    Ok(())
}
