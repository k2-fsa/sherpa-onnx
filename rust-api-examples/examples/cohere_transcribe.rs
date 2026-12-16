// Copyright (c) 2026 Xiaomi Corporation
//
// This example decodes an audio file with Cohere Transcribe v2 Nano.
// From rust-api-examples, run ./run-cohere-transcribe.sh to download the model,
// build, and run this example. Use --language auto for automatic language
// detection and --transcript-mode clean to remove fillers and repetitions.
// Model documentation:
// https://k2-fsa.github.io/sherpa/onnx/cohere_transcribe/index.html
//
// v2 supports explicit language codes or "auto", and transcript modes
// "verbatim" (default, preserving fillers and repetitions) and "clean".
// v1 requires an explicit language code and does not support transcript modes.
// use_punct and use_itn are supported only by v1; omit them for v2.

use clap::Parser;
use sherpa_onnx::{
    OfflineCohereTranscribeModelConfig, OfflineRecognizer, OfflineRecognizerConfig, Wave,
};

/// Cohere Transcribe v2 Nano offline example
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

    /// Path to tokens.txt
    #[arg(long)]
    tokens: String,

    /// Language code (e.g., en or zh), or auto for v2 only
    #[arg(long, default_value = "en")]
    language: String,

    /// v2 only: verbatim preserves fillers and repetitions; clean removes them
    #[arg(long, default_value = "verbatim", value_parser = ["verbatim", "clean"])]
    transcript_mode: String,

    /// Provider (default: cpu)
    #[arg(long, default_value = "cpu")]
    provider: String,

    /// Enable debug logs
    #[arg(long, default_value_t = false)]
    debug: bool,

    /// Number of threads
    #[arg(long, default_value_t = 2)]
    num_threads: i32,
}

fn main() {
    let args = Args::parse();

    let wave = Wave::read(&args.wav).expect("Failed to read WAV file");

    let mut recognizer_config = OfflineRecognizerConfig::default();

    recognizer_config.model_config.cohere_transcribe = OfflineCohereTranscribeModelConfig {
        encoder: Some(args.encoder.clone()),
        decoder: Some(args.decoder.clone()),
        ..Default::default()
    };

    recognizer_config.model_config.tokens = Some(args.tokens.clone());
    recognizer_config.model_config.provider = Some(args.provider.clone());
    recognizer_config.model_config.debug = args.debug;
    recognizer_config.model_config.num_threads = args.num_threads;

    let recognizer =
        OfflineRecognizer::create(&recognizer_config).expect("Failed to create OfflineRecognizer");
    let stream = recognizer.create_stream();
    stream.set_option("language", &args.language);
    stream.set_option("transcript_mode", &args.transcript_mode);
    stream.accept_waveform(wave.sample_rate(), wave.samples());
    recognizer.decode(&stream);

    if let Some(result) = stream.get_result() {
        println!("Decoded text: {}", result.text);
    } else {
        eprintln!("Failed to get recognition result");
    }
}
