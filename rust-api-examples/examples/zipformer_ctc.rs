// Decode a WAV file with a non-streaming Zipformer CTC model.
// Run ./run-zipformer-ctc.sh from rust-api-examples.

use anyhow::{ensure, Context, Result};
use clap::Parser;
use sherpa_onnx::{OfflineRecognizer, OfflineRecognizerConfig, Wave};
use std::time::Instant;

/// Decode a WAV file using a Zipformer CTC model without a decoding graph.
#[derive(Parser)]
#[command(after_long_help = r#"Example (run from rust-api-examples):

  wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-zipformer-ctc-zh-int8-2025-07-03.tar.bz2
  tar xvf sherpa-onnx-zipformer-ctc-zh-int8-2025-07-03.tar.bz2

  cargo run --example zipformer_ctc -- \
    --model ./sherpa-onnx-zipformer-ctc-zh-int8-2025-07-03/model.int8.onnx \
    --tokens ./sherpa-onnx-zipformer-ctc-zh-int8-2025-07-03/tokens.txt \
    --wav ./sherpa-onnx-zipformer-ctc-zh-int8-2025-07-03/test_wavs/0.wav

Model releases: https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models"#)]
struct Args {
    /// Path to the Zipformer CTC ONNX model
    #[arg(long)]
    model: String,

    /// Path to tokens.txt
    #[arg(long)]
    tokens: String,

    /// Path to the input WAV file
    #[arg(long)]
    wav: String,

    /// Inference provider
    #[arg(long, default_value = "cpu")]
    provider: String,

    /// Number of inference threads
    #[arg(long, default_value_t = 1)]
    num_threads: i32,

    /// Enable debug logging
    #[arg(long)]
    debug: bool,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let wave = Wave::read(&args.wav).with_context(|| format!("Failed to read '{}'", args.wav))?;
    ensure!(
        wave.sample_rate() > 0 && !wave.samples().is_empty(),
        "Expected a nonempty WAV file with a positive sample rate: '{}'",
        args.wav
    );
    let duration = wave.samples().len() as f64 / f64::from(wave.sample_rate());

    let mut config = OfflineRecognizerConfig::default();
    config.model_config.zipformer_ctc.model = Some(args.model);
    config.model_config.tokens = Some(args.tokens);
    config.model_config.provider = Some(args.provider);
    config.model_config.num_threads = args.num_threads;
    config.model_config.debug = args.debug;

    let recognizer = OfflineRecognizer::create(&config).context("Failed to create recognizer")?;
    let stream = recognizer.create_stream();
    let start = Instant::now();
    stream.accept_waveform(wave.sample_rate(), wave.samples());
    recognizer.decode(&stream);
    let elapsed = start.elapsed().as_secs_f64();

    let result = stream
        .get_result()
        .context("Failed to get recognition result")?;
    println!("Decoded text: {}", result.text);
    println!("Audio duration: {duration:.3} s");
    println!("Recognition time: {elapsed:.3} s");
    println!("RTF: {:.3}", elapsed / duration);
    Ok(())
}
