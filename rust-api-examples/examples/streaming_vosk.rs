// Copyright (c)  2026  Xiaomi Corporation
//
// Run ./run-streaming-vosk.sh from rust-api-examples.

use sherpa_onnx::{OnlineRecognizer, OnlineRecognizerConfig, Wave};
use std::time::Instant;

fn main() {
    let model_dir = "./vosk-model-small-en-us-0.15-onnx-int8";
    let wav = format!("{model_dir}/test_wavs/en.wav");

    let mut config = OnlineRecognizerConfig::default();
    config.model_config.kaldi.model_dir = Some(model_dir.into());
    config.model_config.num_threads = 1;

    let recognizer = OnlineRecognizer::create(&config).expect("Failed to create recognizer");
    let wave = Wave::read(&wav).expect("Failed to read WAV file");
    let stream = recognizer.create_stream();
    let start = Instant::now();

    // Simulate streaming with 0.1-second chunks, including the last partial chunk.
    let chunk_size = (wave.sample_rate() / 10) as usize;
    let mut last = String::new();
    for chunk in wave.samples().chunks(chunk_size) {
        stream.accept_waveform(wave.sample_rate(), chunk);
        while recognizer.is_ready(&stream) {
            recognizer.decode(&stream);
        }
        if let Some(result) = recognizer.get_result(&stream) {
            if !result.text.is_empty() && result.text != last {
                println!("{}", result.text);
                last = result.text;
            }
        }
    }

    stream.input_finished();
    while recognizer.is_ready(&stream) {
        recognizer.decode(&stream);
    }
    let elapsed = start.elapsed().as_secs_f64();
    let duration = wave.samples().len() as f64 / wave.sample_rate() as f64;
    let result = recognizer
        .get_result(&stream)
        .expect("Failed to get result");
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
