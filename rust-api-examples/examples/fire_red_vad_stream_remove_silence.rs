use clap::Parser;
use sherpa_onnx::{
    FireRedVadModelConfig, VadModelConfig, VadStream, VoiceActivityDetector, Wave,
};

/// Remove non-speech segments from a WAV file using the FireRed VAD stream API.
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
    if wave.samples().is_empty() {
        anyhow::bail!("Input WAV file is empty: {}", args.input);
    }

    // The stream API gets the model sample rate from its metadata. Do not set
    // the deprecated VadModelConfig::sample_rate field here.
    let config = VadModelConfig {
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
    let vad = VoiceActivityDetector::create(&config, 100.0)
        .ok_or_else(|| anyhow::anyhow!("Failed to create VoiceActivityDetector"))?;
    let mut stream = vad
        .create_stream()
        .ok_or_else(|| anyhow::anyhow!("Failed to create VAD stream"))?;
    let vad_sample_rate = vad.sample_rate();
    let mut speech_samples = Vec::with_capacity(wave.num_samples() as usize);
    const CHUNK_SIZE: usize = 1600;

    let mut drain_segments = |vad: &VoiceActivityDetector, stream: &mut VadStream| {
        while let Some(segment) = vad.front_with_stream(stream) {
            speech_samples.extend_from_slice(segment.samples());
            vad.pop_with_stream(stream);
        }
    };

    for chunk in wave.samples().chunks(CHUNK_SIZE) {
        if !stream.accept_waveform(wave.sample_rate(), chunk) {
            anyhow::bail!(
                "Input sample rate changed during the VAD stream at {} Hz (model rate is {} Hz)",
                wave.sample_rate(),
                vad_sample_rate
            );
        }
        while vad.is_ready(&stream) {
            vad.process(&mut stream);
            drain_segments(&vad, &mut stream);
        }
    }
    vad.flush_with_stream(&mut stream);
    drain_segments(&vad, &mut stream);

    if !sherpa_onnx::write(&args.output, &speech_samples, vad_sample_rate) {
        anyhow::bail!("Failed to write WAV file: {}", args.output);
    }
    println!(
        "Input: {:.2}s, output: {:.2}s, removed: {:.2}%",
        wave.num_samples() as f32 / wave.sample_rate() as f32,
        speech_samples.len() as f32 / vad_sample_rate as f32,
        100.0
            * (1.0
                - (speech_samples.len() as f32 / vad_sample_rate as f32)
                    / (wave.num_samples() as f32 / wave.sample_rate() as f32))
    );
    Ok(())
}
