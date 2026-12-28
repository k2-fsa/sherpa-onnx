use sherpa_onnx::{VadModelConfig, VoiceActivityDetector, Wave};

fn detector() -> VoiceActivityDetector {
    let mut config = VadModelConfig::default();
    config.silero_vad.model = Some("silero_vad.onnx".into());
    VoiceActivityDetector::create(&config, 30.0).unwrap()
}

#[test]
#[ignore = "requires silero_vad.onnx and lei-jun-test.wav from run-vad-remove-silence.sh"]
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
        stream.accept_waveform(wave.sample_rate(), chunk);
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

#[test]
#[ignore = "requires silero_vad.onnx from run-vad-remove-silence.sh"]
fn only_the_creating_detector_can_flush_or_reset_a_stream() {
    let vad = detector();
    let other = detector();
    let mut stream = vad.create_stream().unwrap();
    let silence = [0.0; 3200];

    other.flush_with_stream(&mut stream);
    stream.accept_waveform(16000, &silence);
    assert!(vad.is_ready(&stream));
    assert!(!other.is_ready(&stream));

    vad.flush_with_stream(&mut stream);
    assert!(!vad.is_ready(&stream));
    other.reset_with_stream(&mut stream);
    stream.accept_waveform(16000, &silence);
    assert!(!vad.is_ready(&stream));

    vad.reset_with_stream(&mut stream);
    stream.accept_waveform(8000, &silence);
    assert!(vad.is_ready(&stream));
}
