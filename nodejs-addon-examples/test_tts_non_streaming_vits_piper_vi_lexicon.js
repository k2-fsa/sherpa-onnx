// Copyright (c)  2026  Xiaomi Corporation
const sherpa_onnx = require('sherpa-onnx-node');

// Please download model, lexicon, and text normalization files from
// https://github.com/k2-fsa/sherpa-onnx/releases/tag/tts-models
//
//   wget https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-vi_VN-vais1000-medium.tar.bz2
//   tar xf vits-piper-vi_VN-vais1000-medium.tar.bz2
//   wget https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/lexicon-vi.txt
//   wget https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vietnamese-tn.tar.bz2
//   tar xf vietnamese-tn.tar.bz2
function createOfflineTts() {
  const config = {
    model: {
      vits: {
        model: './vits-piper-vi_VN-vais1000-medium/vi_VN-vais1000-medium.onnx',
        lexicon: './lexicon-vi.txt',
        tokens: './vits-piper-vi_VN-vais1000-medium/tokens.txt',
      },
      debug: true,
      numThreads: 1,
      provider: 'cpu',
    },
    maxNumSentences: 1,
    ruleFsts: './vietnamese-tn/vietnamese_tn.fst',
  };
  return new sherpa_onnx.OfflineTts(config);
}

const tts = createOfflineTts();

const text =
    'Xin chào các bạn. Hôm nay là ngày 20/11/2026, cuộc họp bắt đầu lúc 9h30 tại Hà Nội. Giá vé là 150.000đ, giảm 15% so với năm ngoái.';

const generationConfig = new sherpa_onnx.GenerationConfig({
  sid: 0,
  speed: 1.0,
  silenceScale: 0.2,
});

let start = Date.now();
const audio = tts.generate({text: text, generationConfig});
let stop = Date.now();
const elapsed_seconds = (stop - start) / 1000;
const duration = audio.samples.length / audio.sampleRate;
const real_time_factor = elapsed_seconds / duration;
console.log('Wave duration', duration.toFixed(3), 'seconds');
console.log('Elapsed', elapsed_seconds.toFixed(3), 'seconds');
console.log(
    `RTF = ${elapsed_seconds.toFixed(3)}/${duration.toFixed(3)} =`,
    real_time_factor.toFixed(3));

const filename = 'test-piper-vi-lexicon.wav';
const ok = sherpa_onnx.writeWave(
    filename, {samples: audio.samples, sampleRate: audio.sampleRate});
if (!ok) {
  throw new Error(`Failed to write ${filename}`);
}

console.log(`Saved to ${filename}`);
