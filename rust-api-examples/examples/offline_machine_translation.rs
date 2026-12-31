// Copyright (c) 2026 Xiaomi Corporation
//
// This file demonstrates offline machine translation with sherpa-onnx's Rust
// API. It creates one translator, reuses one stream for several target
// languages, sets per-request options on the stream, and prints every decoded
// chunk as the progress callback reports it.
//
// Before you run it, download the INT4 model:
//
//   wget https://github.com/k2-fsa/sherpa-onnx/releases/download/mt-models/sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2
//   tar xvf sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2
//   rm sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2
//
// Other model packages are listed at
// https://github.com/k2-fsa/sherpa-onnx/releases/tag/mt-models
//
// License: the model weights are not covered by sherpa-onnx's Apache-2.0
// license. They are governed by the VoxNexus MT Community License 1.0
// (https://huggingface.co/voxnexusai/VoxNexus-MT-0.6B/blob/main/LICENSE) and
// Google's Gemma Terms of Use (https://ai.google.dev/gemma/terms). Read the
// LICENSE, GEMMA_TERMS, and NOTICE files included in the model package before
// you use or redistribute the model. Keep the extracted files together,
// because the encoder and decoder read shared_weights.data from the directory
// that holds them.
//
// See ../README.md for how to run it.

use clap::Parser;
use sherpa_onnx::{
    OfflineMachineTranslation, OfflineMachineTranslationConfig,
    OfflineMachineTranslationModelConfig, OfflineMachineTranslationVoxNexusModelConfig,
};
use std::time::Instant;

/// Offline machine translation with VoxNexus MT
#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
struct Args {
    /// Path to the VoxNexus encoder ONNX model
    #[arg(long)]
    encoder: String,

    /// Path to the VoxNexus decoder ONNX model
    #[arg(long)]
    decoder: String,

    /// Path to the VoxNexus tokenizer.json
    #[arg(long)]
    tokenizer: String,

    /// Source language tag
    #[arg(long, default_value = "en")]
    source_language: String,

    /// Target language tags, separated by commas
    #[arg(long, default_value = "zh,de,fr,ja", value_delimiter = ',')]
    target_language: Vec<String>,

    /// Number of threads
    #[arg(long, default_value_t = 1)]
    num_threads: i32,

    /// Provider (default: cpu)
    #[arg(long, default_value = "cpu")]
    provider: String,

    /// Enable debug logs
    #[arg(long, default_value_t = false)]
    debug: bool,

    /// Text to translate
    #[arg(
        long,
        default_value = "Most of us take life for granted. We know that one day we must die, \
but usually we picture that day as far in the future. When we are in buoyant health, \
death is all but unimaginable. We seldom think of it. The days stretch out in an endless \
vista. So we go about our petty tasks, hardly aware of our listless attitude toward life."
    )]
    text: String,
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();

    let config = OfflineMachineTranslationConfig {
        model: OfflineMachineTranslationModelConfig {
            voxnexus: OfflineMachineTranslationVoxNexusModelConfig {
                encoder: Some(args.encoder),
                decoder: Some(args.decoder),
                tokenizer: Some(args.tokenizer),
            },
            num_threads: args.num_threads,
            provider: Some(args.provider),
            debug: args.debug,
        },
        source_language: Some(
            args.source_language
                .clone(),
        ),
        target_language: args
            .target_language
            .first()
            .cloned(),
        ..Default::default()
    };

    println!("Loading the machine translation model...");
    let start = Instant::now();
    let translator = OfflineMachineTranslation::create(&config).ok_or_else(|| {
        anyhow::anyhow!(
            "Failed to create OfflineMachineTranslation. Check the model paths and the language pair."
        )
    })?;
    println!(
        "Model loaded in {:.3} s",
        start
            .elapsed()
            .as_secs_f64()
    );

    let stream = translator
        .create_stream()
        .ok_or_else(|| anyhow::anyhow!("Failed to create OfflineTextStream"))?;

    for target_language in &args.target_language {
        println!(
            "\n===== {} -> {} =====",
            args.source_language, target_language
        );

        stream.set_source_text(&args.text);

        // Per-request options override the values in the config. They are the
        // documented way to translate into a different language pair on a
        // stream that is reused across requests.
        stream.set_option("source_language", &args.source_language);
        stream.set_option("target_language", target_language);
        if !stream.has_option("target_language") {
            return Err(anyhow::anyhow!(
                "Failed to set the target_language stream option"
            ));
        }

        let start = Instant::now();
        translator.translate_stream(&stream, |chunk, progress| {
            println!(
                "Chunk {:.0}% [{}:{}]\nSource: {}\nTarget: {}\nFinish reason: {}, token IDs: {}",
                progress * 100.0,
                chunk.source_begin,
                chunk.source_end,
                chunk.source_text,
                chunk.text,
                chunk.finish_reason,
                chunk
                    .token_ids
                    .len(),
            );
            true
        });
        let elapsed = start
            .elapsed()
            .as_secs_f64();

        let result = stream
            .get_result()
            .ok_or_else(|| anyhow::anyhow!("Failed to get the translation result"))?;

        println!("Source language: {}", result.source_language);
        println!("Target language: {}", result.target_language);
        println!("Translation: {}", result.text);
        println!("Complete: {}", result.complete);
        println!("Cancelled: {}", result.cancelled);
        println!("Input tokens: {}", result.input_tokens);
        println!("Generated tokens: {}", result.generated_tokens);
        println!("Translation time: {:.3} s", elapsed);
        if elapsed > 0.0 {
            println!(
                "Input/output tokens per second: {:.2} / {:.2}",
                result.input_tokens as f64 / elapsed,
                result.generated_tokens as f64 / elapsed
            );
        }

        if !result
            .error
            .is_empty()
        {
            return Err(anyhow::anyhow!("Translation error: {}", result.error));
        }

        if !result.complete || result.cancelled {
            return Err(anyhow::anyhow!(
                "Translation did not complete for {} -> {}",
                args.source_language,
                target_language
            ));
        }

        if result
            .text
            .trim()
            .is_empty()
        {
            return Err(anyhow::anyhow!(
                "Translation returned empty text for {} -> {}",
                args.source_language,
                target_language
            ));
        }
    }

    Ok(())
}
