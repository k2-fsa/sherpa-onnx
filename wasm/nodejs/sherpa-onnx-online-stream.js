class OnlineStream {
  constructor(handle, Module) {
    this.handle = handle;
    this.pointer = null;  // buffer
    this.n = 0;           // buffer size
    this.Module = Module;
  }

  free() {
    if (this.handle) {
      this.Module._SherpaOnnxDestroyOnlineStream(this.handle);
      this.handle = null;
    }
    if (this.pointer) {
      this.Module._free(this.pointer);
      this.pointer = null;
      this.n = 0;
    }
  }

  /**
   * @param sampleRate {Number}
   * @param samples {Float32Array} Containing samples in the range [-1, 1]
   */
  acceptWaveform(sampleRate, samples) {
    if (this.n < samples.length) {
      this.Module._free(this.pointer);
      this.pointer =
          this.Module._malloc(samples.length * samples.BYTES_PER_ELEMENT);
      this.n = samples.length
    }

    this.Module.HEAPF32.set(samples, this.pointer / samples.BYTES_PER_ELEMENT);
    this.Module._SherpaOnnxOnlineStreamAcceptWaveform(
        this.handle, sampleRate, this.pointer, samples.length);
  }

  inputFinished() {
    this.Module._SherpaOnnxOnlineStreamInputFinished(this.handle);
  }

  /**
   * @param key {String} The option name
   * @param value {String} The option value
   */
  setOption(key, value) {
    const keyLen = this.Module.lengthBytesUTF8(key) + 1;
    const valueLen = this.Module.lengthBytesUTF8(value) + 1;
    const pKey = this.Module._malloc(keyLen);
    const pValue = this.Module._malloc(valueLen);
    this.Module.stringToUTF8(key, pKey, keyLen);
    this.Module.stringToUTF8(value, pValue, valueLen);
    this.Module._SherpaOnnxOnlineStreamSetOption(this.handle, pKey, pValue);
    this.Module._free(pKey);
    this.Module._free(pValue);
  }

  /**
   * @param key {String} The option name
   * @returns {String} The option value, or empty string if not set
   */
  getOption(key) {
    const keyLen = this.Module.lengthBytesUTF8(key) + 1;
    const pKey = this.Module._malloc(keyLen);
    this.Module.stringToUTF8(key, pKey, keyLen);
    const pValue =
        this.Module._SherpaOnnxOnlineStreamGetOption(this.handle, pKey);
    const value = this.Module.UTF8ToString(pValue);
    this.Module._free(pKey);
    return value;
  }

  /**
   * @param key {String} The option name
   * @returns {Number} 1 if the option exists, 0 otherwise
   */
  hasOption(key) {
    const keyLen = this.Module.lengthBytesUTF8(key) + 1;
    const pKey = this.Module._malloc(keyLen);
    this.Module.stringToUTF8(key, pKey, keyLen);
    const ans = this.Module._SherpaOnnxOnlineStreamHasOption(this.handle, pKey);
    this.Module._free(pKey);
    return ans;
  }

  /**
   * Get the log probs of the last decoded chunk of a streaming CTC model.
   *
   * Call setOption('return_ctc_log_probs', '1') before decoding.
   *
   * @returns {Float32Array[]} One array per output frame, or an empty array
   *     if there are none.
   */
  getCtcLogProbs() {
    const p = this.Module._malloc(2 * 4);
    const pLogProbs = this.Module._SherpaOnnxOnlineStreamGetCtcLogProbs(
        this.handle, p, p + 4);
    const numFrames = this.Module.HEAP32[p / 4];
    const vocabSize = this.Module.HEAP32[p / 4 + 1];
    this.Module._free(p);

    const ans = [];
    for (let i = 0; i < numFrames; ++i) {
      const start = pLogProbs / 4 + i * vocabSize;
      ans.push(this.Module.HEAPF32.slice(start, start + vocabSize));
    }
    return ans;
  }
};


if (typeof globalThis == 'object') {
  globalThis.SherpaOnnxOnlineStream = OnlineStream;
}

if (typeof module == 'object') {
  module.exports = {OnlineStream};
}
