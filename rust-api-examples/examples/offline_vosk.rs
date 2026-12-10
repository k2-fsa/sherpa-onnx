// Copyright (c)  2026  Xiaomi Corporation
//
// Run ./run-offline-vosk.sh from rust-api-examples.

use sherpa_onnx::{OfflineRecognizer, OfflineRecognizerConfig, Wave};
use std::time::Instant;

fn main() {
    let model_dir = "./vosk-model-small-en-us-0.15-onnx-int8";
    let wav = format!("{model_dir}/test_wavs/en.wav");

    let mut config = OfflineRecognizerConfig::default();
    config.model_config.kaldi.model_dir = Some(model_dir.into());
    config.model_config.num_threads = 1;

    let recognizer = OfflineRecognizer::create(&config).expect("Failed to create recognizer");
    let wave = Wave::read(&wav).expect("Failed to read WAV file");
    let stream = recognizer.create_stream();
    let start = Instant::now();

    stream.accept_waveform(wave.sample_rate(), wave.samples());
    recognizer.decode(&stream);
    let elapsed = start.elapsed().as_secs_f64();
    let duration = wave.samples().len() as f64 / wave.sample_rate() as f64;
    let result = stream.get_result().expect("Failed to get result");
    println!("{}", result.text);
    println!("Elapsed seconds: {:.3}", elapsed);
    println!("Audio duration in seconds: {:.3}", duration);
    println!(
        "RTF: {:.3}/{:.3} = {:.3}",
        elapsed,
        duration,
        elapsed / duration
    );
}
