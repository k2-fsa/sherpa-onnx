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
        num_threads: 1,
        provider: Some("cpu".to_string()),
        ..Default::default()
    };
    let vad = VoiceActivityDetector::create(&vad_config, 100.0)
        .ok_or_else(|| anyhow::anyhow!("Failed to create VoiceActivityDetector"))?;
    let mut stream = vad
        .create_stream()
        .ok_or_else(|| anyhow::anyhow!("Failed to create VAD stream"))?;
    let mut speech_samples = Vec::new();
    // Feed 0.2 seconds at a time. The stream handles resampling and windowing.
    for chunk in wave.samples().chunks((sample_rate / 5).max(1) as usize) {
        if !stream.accept_waveform(sample_rate, chunk) {
            anyhow::bail!("VAD rejected input at {sample_rate} Hz");
        }
        while vad.is_ready(&stream) {
            vad.process(&mut stream);
        }
        while let Some(segment) = vad.front_with_stream(&mut stream) {
            speech_samples.extend_from_slice(segment.samples());
            vad.pop_with_stream(&mut stream);
        }
    }
    vad.flush_with_stream(&mut stream);
    while let Some(segment) = vad.front_with_stream(&mut stream) {
        speech_samples.extend_from_slice(segment.samples());
        vad.pop_with_stream(&mut stream);
    }

    let output_rate = vad.sample_rate();
    if !sherpa_onnx::write(&args.output, &speech_samples, output_rate) {
        anyhow::bail!("Failed to save speech-only audio to {}", args.output);
    }
    println!("Saved speech-only audio to {}", args.output);

    let output_duration = speech_samples.len() as f32 / output_rate as f32;
    println!(
        "Input: {:.2}s, output: {:.2}s, removed: {:.2}%",
        input_duration,
        output_duration,
        100.0 * (1.0 - output_duration / input_duration)
    );
    Ok(())
}
