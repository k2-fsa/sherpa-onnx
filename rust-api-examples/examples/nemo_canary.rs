// Copyright (c) 2026 Agoro Oluwatimilehin (agorotimilehin05@gmail.com)
//
// This file demonstrates how to use Nemo Canary with sherpa-onnx's Rust API
// for offline speech recognition.
//
// See ../README.md for how to run it.

use clap::Parser;
use sherpa_onnx::{OfflineCanaryModelConfig, OfflineRecognizer, OfflineRecognizerConfig, Wave};
use std::{process, time::Instant};

/// Nemo Canary offline example
#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
struct Args {
    /// Path to WAV file
    #[arg(long)]
    wav: String,

    /// Path to encoder ONNX model
    #[arg(long)]
    encoder: String,

    /// Path to decoder ONNX model
    #[arg(long)]
    decoder: String,

    /// Path to tokens file
    #[arg(long)]
    tokens: String,

    /// Source language, e.g. "en", "de"
    #[arg(long, default_value = "en")]
    src_lang: String,

    /// Target language, e.g. "en", "de"
    #[arg(long, default_value = "en")]
    tgt_lang: String,

    /// Whether to output punctuations and cases
    #[arg(long, action = clap::ArgAction::Set, default_value_t = true)]
    use_pnc: bool,

    /// Number of threads
    #[arg(long, default_value_t = 2)]
    num_threads: i32,
}

fn main() {
    let args = Args::parse();

    let wave = Wave::read(&args.wav).expect("Failed to read WAV file");
    let audio_duration = wave.samples().len() as f64 / wave.sample_rate() as f64;

    // Create default recognizer config
    let mut recognizer_config = OfflineRecognizerConfig::default();

    // Set the Canary model
    recognizer_config.model_config.canary = OfflineCanaryModelConfig {
        encoder: Some(args.encoder.clone()),
        decoder: Some(args.decoder.clone()),
        src_lang: Some(args.src_lang.clone()),
        tgt_lang: Some(args.tgt_lang.clone()),
        use_pnc: args.use_pnc,
    };

    recognizer_config.model_config.tokens = Some(args.tokens.clone());
    recognizer_config.model_config.provider = Some("cpu".to_string());
    recognizer_config.model_config.debug = false;
    recognizer_config.model_config.num_threads = args.num_threads;

    // Measure recognizer creation time
    println!("Creating recognizer ...");
    let start_creation = Instant::now();
    let recognizer =
        OfflineRecognizer::create(&recognizer_config).expect("Failed to create OfflineRecognizer");
    let creation_elapsed = start_creation.elapsed().as_secs_f64();
    println!("Recognizer created in {:.3} seconds.", creation_elapsed);

    let stream = recognizer.create_stream();

    // Measure recognition time
    let start_recognition = Instant::now();
    stream.accept_waveform(wave.sample_rate(), wave.samples());
    recognizer.decode(&stream);
    let recognition_elapsed = start_recognition.elapsed().as_secs_f64();

    // Get recognition result
    if let Some(result) = stream.get_result() {
        println!("Decoded text: {}", result.text);

        let total_elapsed = creation_elapsed + recognition_elapsed;
        let rtf = recognition_elapsed / audio_duration;

        println!("\n=== Performance Summary ===");
        println!("Audio duration          : {:.3} seconds", audio_duration);
        println!("Recognizer created time : {:.3} seconds", creation_elapsed);
        println!(
            "Recognition time        : {:.3} seconds",
            recognition_elapsed
        );
        println!("Total elapsed time      : {:.3} seconds", total_elapsed);

        println!(
            "Real-Time Factor (RTF)  : {:.3} (recognition_elapsed / audio_duration = {:.3} / {:.3})",
            rtf, recognition_elapsed, audio_duration
        );

        println!(
            "Number of threads       : {}",
            recognizer_config.model_config.num_threads
        );
    } else {
        eprintln!("Failed to get recognition result");
        process::exit(1);
    }
}
