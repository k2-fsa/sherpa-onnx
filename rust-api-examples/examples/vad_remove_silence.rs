// Copyright (c) 2026 Xiaomi Corporation

use clap::Parser;
use sherpa_onnx::{
    FireRedVadModelConfig, OnlineStream, SileroVadModelConfig, TenVadModelConfig, VadModelConfig,
    VoiceActivityDetector, Wave,
};

/// Remove silence from a WAV file with Silero, TEN, or FireRed VAD.
#[derive(Parser, Debug)]
#[command(author, version, about)]
struct Args {
    /// Input WAV file.
    #[arg(long)]
    input: String,

    /// Speech-only WAV file at the VAD model rate.
    #[arg(long)]
    output: String,

    /// VAD family.
    #[arg(long, value_parser = ["silero", "ten", "fire-red"])]
    vad: String,

    /// Path to the selected VAD ONNX model.
    #[arg(long)]
    vad_model: String,
}

fn drain(vad: &VoiceActivityDetector, stream: &mut OnlineStream, speech: &mut Vec<f32>) {
    while let Some(segment) = vad.front_with_stream(stream) {
        speech.extend_from_slice(segment.samples());
        vad.pop_with_stream(stream);
    }
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    let wave = Wave::read(&args.input)
        .ok_or_else(|| anyhow::anyhow!("Failed to read WAV file: {}", args.input))?;
    if wave.samples().is_empty() {
        anyhow::bail!("Input WAV file is empty: {}", args.input);
    }
    let mut config = VadModelConfig {
        num_threads: 1,
        provider: Some("cpu".to_string()),
        ..Default::default()
    };
    match args.vad.as_str() {
        "silero" => {
            config.silero_vad = SileroVadModelConfig {
                model: Some(args.vad_model),
                threshold: 0.5,
                min_silence_duration: 0.25,
                min_speech_duration: 0.25,
                max_speech_duration: 5.0,
                ..Default::default()
            }
        }
        "ten" => {
            config.ten_vad = TenVadModelConfig {
                model: Some(args.vad_model),
                threshold: 0.5,
                min_silence_duration: 0.25,
                min_speech_duration: 0.5,
                max_speech_duration: 5.0,
                ..Default::default()
            }
        }
        "fire-red" => {
            config.fire_red_vad = FireRedVadModelConfig {
                model: Some(args.vad_model),
                threshold: 0.5,
                min_silence_duration: 0.25,
                min_speech_duration: 0.25,
                max_speech_duration: 20.0,
            }
        }
        _ => unreachable!(),
    }
    let vad = VoiceActivityDetector::create(&config, 30.0)
        .ok_or_else(|| anyhow::anyhow!("Failed to create {} VAD", args.vad))?;
    let mut stream = vad
        .create_stream()
        .ok_or_else(|| anyhow::anyhow!("Failed to create VAD stream"))?;
    let mut speech_samples = Vec::new();
    let input_rate = wave.sample_rate();
    for chunk in wave.samples().chunks((input_rate / 5).max(1) as usize) {
        stream.accept_waveform(input_rate, chunk);
        while vad.is_ready(&stream) {
            vad.process(&mut stream);
        }
        drain(&vad, &mut stream, &mut speech_samples);
    }
    vad.flush_with_stream(&mut stream);
    drain(&vad, &mut stream, &mut speech_samples);
    let output_rate = vad.sample_rate();
    if !sherpa_onnx::write(&args.output, &speech_samples, output_rate) {
        anyhow::bail!("Failed to save speech-only audio to {}", args.output);
    }
    let input_duration = wave.num_samples() as f32 / input_rate as f32;
    let output_duration = speech_samples.len() as f32 / output_rate as f32;
    println!(
        "Input: {:.2}s, output: {:.2}s, removed: {:.2}%",
        input_duration,
        output_duration,
        100.0 * (1.0 - output_duration / input_duration)
    );
    Ok(())
}
