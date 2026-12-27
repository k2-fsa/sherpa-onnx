// Decode a WAV file with a non-streaming Zipformer CTC model.
// Run ./run-zipformer-ctc.sh from rust-api-examples.

use anyhow::{Context, Result};
use sherpa_onnx::{OfflineRecognizer, OfflineRecognizerConfig, Wave};

fn main() -> Result<()> {
    let model = "./sherpa-onnx-zipformer-ctc-zh-int8-2025-07-03/model.int8.onnx";
    let tokens = "./sherpa-onnx-zipformer-ctc-zh-int8-2025-07-03/tokens.txt";
    let wav = "./sherpa-onnx-zipformer-ctc-zh-int8-2025-07-03/test_wavs/0.wav";

    let mut config = OfflineRecognizerConfig::default();
    config.model_config.zipformer_ctc.model = Some(model.into());
    config.model_config.tokens = Some(tokens.into());
    config.model_config.num_threads = 1;

    let recognizer = OfflineRecognizer::create(&config).context("Failed to create recognizer")?;
    let wave = Wave::read(wav).with_context(|| format!("Failed to read '{wav}'"))?;
    let stream = recognizer.create_stream();
    stream.accept_waveform(wave.sample_rate(), wave.samples());
    recognizer.decode(&stream);

    let result = stream
        .get_result()
        .context("Failed to get recognition result")?;
    println!("Decoded text: {}", result.text);
    Ok(())
}
