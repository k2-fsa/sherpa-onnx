/** @typedef {import('./types').OfflineSpeechDenoiserConfig} OfflineSpeechDenoiserConfig */
/** @typedef {import('./types').OfflineSpeechDenoiserHandle} OfflineSpeechDenoiserHandle */
/** @typedef {import('./types').GeneratedAudio} GeneratedAudio */
/** @typedef {import('./types').AudioProcessRequest} AudioProcessRequest */

const addon = require('./addon.js');
const externalBuffer = require('./external-buffer.js');

class OfflineSpeechDenoiser {
  /**
   * @param {OfflineSpeechDenoiserConfig} config
   */
  constructor(config) {
    this.handle = addon.createOfflineSpeechDenoiser(config);
    this.config = config;

    this.sampleRate =
        addon.offlineSpeechDenoiserGetSampleRateWrapper(this.handle);
  }

  /**
   * Run denoiser synchronously.
   * @param {AudioProcessRequest} obj - { samples: Float32Array, sampleRate: number, enableExternalBuffer?: boolean }
   * @returns {GeneratedAudio}
   */
  run(obj) {
    return addon.offlineSpeechDenoiserRunWrapper(this.handle, {
      ...obj,
      enableExternalBuffer:
          externalBuffer.shouldUseExternalBuffer(obj.enableExternalBuffer),
    });
  }
}

module.exports = {
  OfflineSpeechDenoiser,
}
