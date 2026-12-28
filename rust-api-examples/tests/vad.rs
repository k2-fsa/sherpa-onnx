use sherpa_onnx::{VadModelConfig, VoiceActivityDetector, Wave};

fn detector() -> VoiceActivityDetector {
    let mut config = VadModelConfig::default();
    config.silero_vad.model = Some("silero_vad.onnx".into());
    VoiceActivityDetector::create(&config, 30.0).unwrap()
}

#[test]
#[ignore = "requires silero_vad.onnx from run-silero-vad-remove-silence.sh"]
fn foreign_detector_cannot_change_stream_state() {
    let vad = detector();
    let other = detector();
    let mut stream = vad.create_stream().unwrap();
    let samples = [0.0; 800];
    assert!(stream.accept_waveform(8000, &samples));
    assert!(!stream.accept_waveform(16000, &samples));
    other.flush_with_stream(&mut stream);
    assert!(stream.accept_waveform(8000, &samples));
    vad.flush_with_stream(&mut stream);
    other.reset_with_stream(&mut stream);
    assert!(!stream.accept_waveform(8000, &samples));
    vad.reset_with_stream(&mut stream);
    assert!(!stream.accept_waveform(0, &samples));
    assert!(!stream.accept_waveform(-1, &samples));
    assert!(stream.accept_waveform(16000, &samples));
    stream.input_finished();
    assert!(!stream.accept_waveform(16000, &samples));
}

#[test]
#[ignore = "requires silero_vad.onnx and lei-jun-test.wav from run-silero-vad-remove-silence.sh"]
fn default_and_explicit_streams_are_independent() {
    let vad = detector();
    let mut stream = vad.create_stream().unwrap();
    let wave = Wave::read("lei-jun-test.wav").unwrap();
    assert_eq!(wave.sample_rate(), vad.sample_rate());
    let end = wave.samples().len().min(60 * vad.sample_rate() as usize);
    let samples = &wave.samples()[..end];
    vad.accept_waveform(samples);
    vad.flush();
    assert!(!vad.is_empty());
    assert!(vad.is_empty_with_stream(&stream));

    let mut saw_speech = false;
    for chunk in samples.chunks(1234) {
        assert!(stream.accept_waveform(wave.sample_rate(), chunk));
        while vad.is_ready(&stream) {
            vad.process(&mut stream);
        }
        if !saw_speech && vad.detected_with_stream(&stream) {
            assert!(vad.current_segment(&mut stream).is_some());
            saw_speech = true;
        }
    }
    assert!(saw_speech);
    vad.flush_with_stream(&mut stream);
    while let Some(expected) = vad.front() {
        let actual = vad.front_with_stream(&mut stream).unwrap();
        vad.pop();
        vad.pop_with_stream(&mut stream);
        assert_eq!(actual.start(), expected.start());
        assert_eq!(actual.samples(), expected.samples());
    }
    assert!(vad.is_empty_with_stream(&stream));
    vad.reset();
    vad.accept_waveform(samples);
    vad.flush();
    assert!(!vad.is_empty());
    vad.clear();
    assert!(vad.is_empty());
}
