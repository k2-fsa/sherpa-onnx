// Copyright (c) 2026 Xiaomi Corporation
//
// This file demonstrates running offline ASR on the speech segments emitted
// by a VAD stream. The same example covers the Silero, TEN, and
// FireRed VADs with Whisper tiny.en and SenseVoice.

use anyhow::{bail, Result};
use clap::Parser;
use sherpa_onnx::{
    FireRedVadModelConfig, OfflineRecognizer, OfflineRecognizerConfig,
    OfflineSenseVoiceModelConfig, OfflineWhisperModelConfig, SileroVadModelConfig, SpeechSegment,
    TenVadModelConfig, VadModelConfig, VoiceActivityDetector, Wave,
};

#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
struct Args {
    /// Input WAV file. The VAD stream handles resampling.
    #[arg(long)]
    input: String,

    /// VAD family: silero, ten, or fire-red.
    #[arg(long)]
    vad: String,

    /// Path to the selected VAD ONNX model.
    #[arg(long)]
    vad_model: String,

    /// ASR family: whisper or sense-voice.
    #[arg(long)]
    asr: String,

    /// Path to the ASR tokens file.
    #[arg(long)]
    tokens: String,

    /// Path to a SenseVoice model.
    #[arg(long)]
    model: Option<String>,

    /// Path to the Whisper encoder model.
    #[arg(long)]
    encoder: Option<String>,

    /// Path to the Whisper decoder model.
    #[arg(long)]
    decoder: Option<String>,
}

fn create_vad(args: &Args) -> Result<VoiceActivityDetector> {
    let mut config = VadModelConfig {
        num_threads: 1,
        provider: Some("cpu".to_string()),
        ..Default::default()
    };

    match args.vad.as_str() {
        "silero" => {
            config.silero_vad = SileroVadModelConfig {
                model: Some(args.vad_model.clone()),
                threshold: 0.5,
                min_silence_duration: 0.25,
                min_speech_duration: 0.25,
                max_speech_duration: 20.0,
                ..Default::default()
            };
        }
        "ten" => {
            config.ten_vad = TenVadModelConfig {
                model: Some(args.vad_model.clone()),
                threshold: 0.5,
                min_silence_duration: 0.25,
                min_speech_duration: 0.25,
                max_speech_duration: 20.0,
                ..Default::default()
            };
        }
        "fire-red" => {
            config.fire_red_vad = FireRedVadModelConfig {
                model: Some(args.vad_model.clone()),
                threshold: 0.5,
                min_silence_duration: 0.25,
                min_speech_duration: 0.25,
                max_speech_duration: 20.0,
            };
        }
        other => bail!("Unsupported VAD family: {other}"),
    }

    VoiceActivityDetector::create(&config, 30.0)
        .ok_or_else(|| anyhow::anyhow!("Failed to create {}/VAD", args.vad))
}

fn create_recognizer(args: &Args) -> Result<OfflineRecognizer> {
    let mut config = OfflineRecognizerConfig::default();
    config.model_config.tokens = Some(args.tokens.clone());
    config.model_config.num_threads = 1;

    match args.asr.as_str() {
        "whisper" => {
            config.model_config.whisper = OfflineWhisperModelConfig {
                encoder: Some(
                    args.encoder
                        .clone()
                        .ok_or_else(|| anyhow::anyhow!("--encoder is required for Whisper"))?,
                ),
                decoder: Some(
                    args.decoder
                        .clone()
                        .ok_or_else(|| anyhow::anyhow!("--decoder is required for Whisper"))?,
                ),
                language: Some("en".to_string()),
                task: Some("transcribe".to_string()),
                tail_paddings: 2000,
                enable_token_timestamps: false,
                enable_segment_timestamps: false,
            };
        }
        "sense-voice" => {
            config.model_config.sense_voice = OfflineSenseVoiceModelConfig {
                model: Some(
                    args.model
                        .clone()
                        .ok_or_else(|| anyhow::anyhow!("--model is required for SenseVoice"))?,
                ),
                language: Some("auto".to_string()),
                use_itn: true,
            };
        }
        other => bail!("Unsupported ASR family: {other}"),
    }

    OfflineRecognizer::create(&config)
        .ok_or_else(|| anyhow::anyhow!("Failed to create {} recognizer", args.asr))
}

fn decode_segment(
    recognizer: &OfflineRecognizer,
    sample_rate: i32,
    samples: &[f32],
) -> Result<String> {
    let stream = recognizer.create_stream();
    stream.accept_waveform(sample_rate, samples);
    recognizer.decode(&stream);
    stream
        .get_result()
        .map(|result| result.text.trim().to_string())
        .ok_or_else(|| anyhow::anyhow!("ASR returned no result"))
}

fn main() -> Result<()> {
    let args = Args::parse();
    let wave = Wave::read(&args.input)
        .ok_or_else(|| anyhow::anyhow!("Failed to read WAV file: {}", args.input))?;
    if wave.samples().is_empty() {
        bail!("Input WAV file is empty: {}", args.input);
    }

    let vad = create_vad(&args)?;
    let recognizer = create_recognizer(&args)?;
    let mut speech_segments = 0;
    let mut recognized_segments = 0;
    let mut empty_segments = 0;
    let mut stream = vad
        .create_stream()
        .ok_or_else(|| anyhow::anyhow!("Failed to create VAD stream"))?;
    let rate = vad.sample_rate();

    let mut process_segment = |segment: SpeechSegment| -> Result<()> {
        speech_segments += 1;
        let text = decode_segment(&recognizer, rate, segment.samples())?;
        if text.is_empty() {
            empty_segments += 1;
            eprintln!("ASR returned empty text for speech segment {speech_segments}");
            return Ok(());
        }
        recognized_segments += 1;
        let start = segment.start() as f64 / rate as f64;
        let stop = start + segment.samples().len() as f64 / rate as f64;
        println!("{start:.3} -- {stop:.3}: {text}");
        Ok(())
    };

    for chunk in wave
        .samples()
        .chunks((wave.sample_rate() / 5).max(1) as usize)
    {
        if !stream.accept_waveform(wave.sample_rate(), chunk) {
            bail!("VAD rejected input at {} Hz", wave.sample_rate());
        }
        while vad.is_ready(&stream) {
            vad.process(&mut stream);
        }
        while let Some(segment) = vad.front_with_stream(&mut stream) {
            process_segment(segment)?;
            vad.pop_with_stream(&mut stream);
        }
    }
    vad.flush_with_stream(&mut stream);
    while let Some(segment) = vad.front_with_stream(&mut stream) {
        process_segment(segment)?;
        vad.pop_with_stream(&mut stream);
    }

    if speech_segments == 0 || recognized_segments == 0 {
        bail!(
            "{} VAD did not produce a speech segment with {} ASR",
            args.vad,
            args.asr
        );
    }
    println!(
        "Verified {} speech segment(s) and {} ASR result(s) using {} + {}",
        speech_segments, recognized_segments, args.vad, args.asr
    );
    if empty_segments > 0 {
        println!("Ignored {empty_segments} speech segment(s) with empty ASR text");
    }
    Ok(())
}
