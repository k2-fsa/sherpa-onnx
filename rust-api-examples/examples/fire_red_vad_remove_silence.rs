use clap::Parser;
use sherpa_onnx::{self, FireRedVadModelConfig, VadModelConfig, VoiceActivityDetector, Wave};

/// Remove non-speech segments from a WAV file using FireRed VAD
#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
struct Args {
    /// Path to input WAV file
    #[arg(long)]
    input: String,
    /// Path to output WAV file
    #[arg(long)]
    output: String,
    /// Path to the FireRed VAD ONNX model
    #[arg(long)]
    fire_red_vad_model: String,
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    let wave = Wave::read(&args.input)
        .ok_or_else(|| anyhow::anyhow!("Failed to read WAV file: {}", args.input))?;
    let sample_rate = wave.sample_rate();
    let input_num_samples = wave.num_samples();
    if sample_rate != 16000 {
        anyhow::bail!(
            "FireRed VAD expects a sample rate of 16000 Hz, but the input file has {} Hz",
            sample_rate
        );
    }
    if input_num_samples <= 0 {
        anyhow::bail!("Input WAV file is empty: {}", args.input);
    }
    let input_duration = input_num_samples as f32 / sample_rate as f32;
    let vad_config = VadModelConfig {
        fire_red_vad: FireRedVadModelConfig {
            model: Some(args.fire_red_vad_model),
            threshold: 0.5,
            min_silence_duration: 0.25,
            min_speech_duration: 0.25,
            max_speech_duration: 20.0,
        },
        sample_rate,
        num_threads: 1,
        provider: Some("cpu".to_string()),
        ..Default::default()
    };
    let vad = VoiceActivityDetector::create(&vad_config, 100.0)
        .ok_or_else(|| anyhow::anyhow!("Failed to create VoiceActivityDetector"))?;
    let mut speech_samples = Vec::with_capacity(input_num_samples as usize);
    const CHUNK_SIZE: usize = 1600;
    for chunk in wave.samples().chunks(CHUNK_SIZE) {
        vad.accept_waveform(chunk);
        while let Some(segment) = vad.front() {
            speech_samples.extend_from_slice(segment.samples());
            vad.pop();
        }
    }
    vad.flush();
    while let Some(segment) = vad.front() {
        speech_samples.extend_from_slice(segment.samples());
        vad.pop();
    }
    if !sherpa_onnx::write(&args.output, &speech_samples, sample_rate) {
        return Err(anyhow::anyhow!("Failed to write WAV file: {}", args.output));
    }
    let output_duration = speech_samples.len() as f32 / sample_rate as f32;
    println!(
        "Input: {:.2}s, output: {:.2}s, removed: {:.2}%",
        input_duration,
        output_duration,
        100.0 * (1.0 - output_duration / input_duration)
    );
    Ok(())
}
