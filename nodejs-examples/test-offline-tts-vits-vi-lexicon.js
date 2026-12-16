// Copyright (c)  2026  TranHoaiPhu

const fs = require('fs');
const sherpa_onnx = require('sherpa-onnx');

function createOfflineTts() {
  let offlineTtsVitsModelConfig = {
    model: './vits-piper-vi_VN-vais1000-medium/vi_VN-vais1000-medium.onnx',
    lexicon: './lexicon-vi.txt',
    tokens: './vits-piper-vi_VN-vais1000-medium/tokens.txt',
    noiseScale: 0.667,
    noiseScaleW: 0.8,
    lengthScale: 1.0,
  };
  let offlineTtsModelConfig = {
    offlineTtsVitsModelConfig: offlineTtsVitsModelConfig,
    numThreads: 1,
    debug: 1,
    provider: 'cpu',
  };

  let offlineTtsConfig = {
    offlineTtsModelConfig: offlineTtsModelConfig,
    ruleFsts: './vietnamese-tn/vietnamese_tn.fst',
    maxNumSentences: 1,
  };

  return sherpa_onnx.createOfflineTts(offlineTtsConfig);
}

const tts = createOfflineTts();
try {
  const speakerId = 0;
  const speed = 1.0;
  const generationConfig = {
    sid: speakerId,
    speed: speed,
    silenceScale: 0.2,
  };
  const text =
      'Xin chào các bạn. Hôm nay là ngày 20/11/2026, cuộc họp bắt đầu lúc 9h30 tại Hà Nội. Giá vé là 150.000đ, giảm 15% so với năm ngoái.';
  const audio = tts.generateWithConfig(text, generationConfig);
  if (!audio || !audio.samples || audio.samples.length === 0 ||
      audio.sampleRate <= 0) {
    throw new Error('Failed to generate audio');
  }

  const outputFilename = './test-vits-vi-lexicon.wav';
  if (fs.existsSync(outputFilename) && fs.statSync(outputFilename).isFile()) {
    fs.unlinkSync(outputFilename);
  }
  tts.save(outputFilename, audio);
  const stat =
      fs.existsSync(outputFilename) ? fs.statSync(outputFilename) : null;
  if (!stat || !stat.isFile() || stat.size <= 44) {
    throw new Error(`Failed to save ${outputFilename}`);
  }
  console.log('Saved to test-vits-vi-lexicon.wav successfully.');
} finally {
  tts.free();
}
