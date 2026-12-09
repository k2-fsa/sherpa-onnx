function freeConfig(config, Module) {
  if ('buffer' in config) {
    Module._free(config.buffer);
  }

  if ('extraBuffers' in config) {
    for (const b of config.extraBuffers) {
      if (b) {
        Module._free(b);
      }
    }
  }

  if ('sileroVad' in config) {
    freeConfig(config.sileroVad, Module)
  }

  if ('tenVad' in config) {
    freeConfig(config.tenVad, Module)
  }

  if ('nomoPvad' in config) {
    freeConfig(config.nomoPvad, Module)
  }


  Module._free(config.ptr);
}

// The user should free the returned pointers
function initSherpaOnnxSileroVadModelConfig(config, Module) {
  const modelLen = Module.lengthBytesUTF8(config.model || '') + 1;

  const n = modelLen;

  const buffer = Module._malloc(n);

  const len = 6 * 4;
  const ptr = Module._malloc(len);

  Module.stringToUTF8(config.model || '', buffer, modelLen);

  let offset = 0;
  Module.setValue(ptr, buffer, 'i8*');
  offset += 4;

  Module.setValue(ptr + offset, config.threshold || 0.5, 'float');
  offset += 4;

  Module.setValue(ptr + offset, config.minSilenceDuration || 0.5, 'float');
  offset += 4;

  Module.setValue(ptr + offset, config.minSpeechDuration || 0.25, 'float');
  offset += 4;

  Module.setValue(ptr + offset, config.windowSize || 512, 'i32');
  offset += 4;

  Module.setValue(ptr + offset, config.maxSpeechDuration || 20, 'float');
  offset += 4;

  return {
    buffer: buffer,
    ptr: ptr,
    len: len,
  };
}

function initSherpaOnnxTenVadModelConfig(config, Module) {
  const modelLen = Module.lengthBytesUTF8(config.model || '') + 1;

  const n = modelLen;

  const buffer = Module._malloc(n);

  const len = 6 * 4;
  const ptr = Module._malloc(len);

  Module.stringToUTF8(config.model || '', buffer, modelLen);

  let offset = 0;
  Module.setValue(ptr, buffer, 'i8*');
  offset += 4;

  Module.setValue(ptr + offset, config.threshold || 0.5, 'float');
  offset += 4;

  Module.setValue(ptr + offset, config.minSilenceDuration || 0.5, 'float');
  offset += 4;

  Module.setValue(ptr + offset, config.minSpeechDuration || 0.25, 'float');
  offset += 4;

  Module.setValue(ptr + offset, config.windowSize || 256, 'i32');
  offset += 4;

  Module.setValue(ptr + offset, config.maxSpeechDuration || 20, 'float');
  offset += 4;

  return {
    buffer: buffer,
    ptr: ptr,
    len: len,
  };
}

function initSherpaOnnxNomoPvadModelConfig(config, Module) {
  const modelLen = Module.lengthBytesUTF8(config.model || '') + 1;
  const modelBuffer = Module._malloc(modelLen);
  Module.stringToUTF8(config.model || '', modelBuffer, modelLen);

  const fileLen =
      Module.lengthBytesUTF8(config.speakerEmbeddingFile || '') + 1;
  const fileBuffer = Module._malloc(fileLen);
  Module.stringToUTF8(config.speakerEmbeddingFile || '', fileBuffer, fileLen);

  let embBuffer = 0;
  let embDim = 0;
  if (config.speakerEmbedding && config.speakerEmbedding.length > 0) {
    embDim = config.speakerEmbedding.length;
    embBuffer = Module._malloc(embDim * 4);
    for (let i = 0; i < embDim; ++i) {
      Module.setValue(embBuffer + i * 4, config.speakerEmbedding[i], 'float');
    }
  }

  // The order must match SherpaOnnxNomoPvadModelConfig in c-api.h.
  const len = 9 * 4;
  const ptr = Module._malloc(len);

  let offset = 0;

  Module.setValue(ptr + offset, modelBuffer, 'i8*');  // model
  offset += 4;

  Module.setValue(ptr + offset, embBuffer, 'i8*');  // speaker_embedding
  offset += 4;

  Module.setValue(ptr + offset, embDim, 'i32');  // speaker_embedding_dim
  offset += 4;

  Module.setValue(ptr + offset, fileBuffer, 'i8*');  // speaker_embedding_file
  offset += 4;

  Module.setValue(ptr + offset, config.threshold || 0.7, 'float');
  offset += 4;

  Module.setValue(ptr + offset, config.minSilenceDuration || 0.5, 'float');
  offset += 4;

  Module.setValue(ptr + offset, config.minSpeechDuration || 0.25, 'float');
  offset += 4;

  Module.setValue(ptr + offset, config.maxSpeechDuration || 20, 'float');
  offset += 4;

  Module.setValue(ptr + offset, config.negThreshold || -1, 'float');
  offset += 4;

  return {
    buffer: modelBuffer,
    extraBuffers: [fileBuffer, embBuffer],
    ptr: ptr,
    len: len,
  };
}

function initSherpaOnnxVadModelConfig(config, Module) {
  if (!('sileroVad' in config)) {
    config.sileroVad = {
      model: '',
      threshold: 0.50,
      minSilenceDuration: 0.50,
      minSpeechDuration: 0.25,
      windowSize: 512,
      maxSpeechDuration: 20,
    };
  }

  if (!('tenVad' in config)) {
    config.tenVad = {
      model: '',
      threshold: 0.50,
      minSilenceDuration: 0.50,
      minSpeechDuration: 0.25,
      windowSize: 256,
      maxSpeechDuration: 20,
    };
  }

  if (!('nomoPvad' in config)) {
    config.nomoPvad = {
      model: '',
      speakerEmbedding: [],
      speakerEmbeddingFile: '',
      threshold: 0.70,
      minSilenceDuration: 0.50,
      minSpeechDuration: 0.25,
      maxSpeechDuration: 20,
      negThreshold: -1,
    };
  }

  const sileroVad =
      initSherpaOnnxSileroVadModelConfig(config.sileroVad, Module);

  const tenVad = initSherpaOnnxTenVadModelConfig(config.tenVad, Module);

  const nomoPvad =
      initSherpaOnnxNomoPvadModelConfig(config.nomoPvad, Module);

  const len = sileroVad.len + 4 * 4 + tenVad.len + nomoPvad.len;
  const ptr = Module._malloc(len);

  const providerLen = Module.lengthBytesUTF8(config.provider || 'cpu') + 1;
  const buffer = Module._malloc(providerLen);
  Module.stringToUTF8(config.provider || 'cpu', buffer, providerLen);

  let offset = 0;
  Module._CopyHeap(sileroVad.ptr, sileroVad.len, ptr + offset);
  offset += sileroVad.len;

  Module.setValue(ptr + offset, config.sampleRate || 16000, 'i32');
  offset += 4;

  Module.setValue(ptr + offset, config.numThreads || 1, 'i32');
  offset += 4;

  Module.setValue(ptr + offset, buffer, 'i8*');  // provider
  offset += 4;

  Module.setValue(ptr + offset, config.debug || 0, 'i32');
  offset += 4;

  Module._CopyHeap(tenVad.ptr, tenVad.len, ptr + offset);
  offset += tenVad.len;

  Module._CopyHeap(nomoPvad.ptr, nomoPvad.len, ptr + offset);
  offset += nomoPvad.len;

  return {
    buffer: buffer,
    ptr: ptr,
    len: len,
    sileroVad: sileroVad,
    tenVad: tenVad,
    nomoPvad: nomoPvad,
  };
}

function createVad(Module, myConfig) {
  const sileroVad = {
    model: './silero_vad.onnx',
    threshold: 0.50,
    minSilenceDuration: 0.50,
    minSpeechDuration: 0.25,
    maxSpeechDuration: 20,
    windowSize: 512,
  };

  const tenVad = {
    model: '',
    threshold: 0.50,
    minSilenceDuration: 0.50,
    minSpeechDuration: 0.25,
    maxSpeechDuration: 20,
    windowSize: 256,
  };

  let config = {
    sileroVad: sileroVad,
    tenVad: tenVad,
    sampleRate: 16000,
    numThreads: 1,
    provider: 'cpu',
    debug: 1,
    bufferSizeInSeconds: 30,
  };

  if (myConfig) {
    config = myConfig;
  }

  return new Vad(config, Module);
}


class CircularBuffer {
  constructor(capacity, Module) {
    this.handle = Module._SherpaOnnxCreateCircularBuffer(capacity);
    this.Module = Module;
  }

  free() {
    this.Module._SherpaOnnxDestroyCircularBuffer(this.handle);
    this.handle = 0
  }

  /**
   * @param samples {Float32Array}
   */
  push(samples) {
    const pointer =
        this.Module._malloc(samples.length * samples.BYTES_PER_ELEMENT);
    this.Module.HEAPF32.set(samples, pointer / samples.BYTES_PER_ELEMENT);
    this.Module._SherpaOnnxCircularBufferPush(
        this.handle, pointer, samples.length);
    this.Module._free(pointer);
  }

  get(startIndex, n) {
    // start_index is int64_t in the C API. The wasm build uses
    // -sWASM_BIGINT=1, so it must be passed as a BigInt.
    const p = this.Module._SherpaOnnxCircularBufferGet(
        this.handle, BigInt(startIndex), n);

    const samplesPtr = p / 4;
    const samples = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      samples[i] = this.Module.HEAPF32[samplesPtr + i];
    }

    this.Module._SherpaOnnxCircularBufferFree(p);

    return samples;
  }

  pop(n) {
    this.Module._SherpaOnnxCircularBufferPop(this.handle, n);
  }

  size() {
    return this.Module._SherpaOnnxCircularBufferSize(this.handle);
  }

  head() {
    // int64_t return value; BigInt under -sWASM_BIGINT=1.
    return Number(this.Module._SherpaOnnxCircularBufferHead(this.handle));
  }

  reset() {
    this.Module._SherpaOnnxCircularBufferReset(this.handle);
  }
}

class Vad {
  constructor(configObj, Module) {
    this.config = configObj;
    const config = initSherpaOnnxVadModelConfig(configObj, Module);
    const handle = Module._SherpaOnnxCreateVoiceActivityDetector(
        config.ptr, configObj.bufferSizeInSeconds || 30);
    freeConfig(config, Module);

    if (!handle) {
      throw new Error(
          'Failed to create VoiceActivityDetector. Config:\n' +
          JSON.stringify(configObj, null, 2));
    }

    this.handle = handle;
    this.Module = Module;
  }

  free() {
    this.Module._SherpaOnnxDestroyVoiceActivityDetector(this.handle);
    this.handle = 0
  }

  // samples is a float32 array
  acceptWaveform(samples) {
    const pointer =
        this.Module._malloc(samples.length * samples.BYTES_PER_ELEMENT);
    this.Module.HEAPF32.set(samples, pointer / samples.BYTES_PER_ELEMENT);
    this.Module._SherpaOnnxVoiceActivityDetectorAcceptWaveform(
        this.handle, pointer, samples.length);
    this.Module._free(pointer);
  }

  isEmpty() {
    return this.Module._SherpaOnnxVoiceActivityDetectorEmpty(this.handle) == 1;
  }

  isDetected() {
    return this.Module._SherpaOnnxVoiceActivityDetectorDetected(this.handle) ==
        1;
  }

  pop() {
    this.Module._SherpaOnnxVoiceActivityDetectorPop(this.handle);
  }

  clear() {
    this.Module._SherpaOnnxVoiceActivityDetectorClear(this.handle);
  }

  /*
{
  samples: a 1-d float32 array,
  start: a number (int64 sample index; exact up to 2^53)
}
   */
  front() {
    const h = this.Module._SherpaOnnxVoiceActivityDetectorFront(this.handle);

    // SherpaOnnxSpeechSegment layout (wasm32):
    //   int64_t start  at byte 0   (HEAP32 words 0 and 1)
    //   float  *samples at byte 8  (HEAP32 word 2)
    //   int32_t n      at byte 12  (HEAP32 word 3)
    //
    // Rebuild the 64-bit `start` from its two little-endian 32-bit heap halves:
    //   value = high * 2^32 + low, where 2^32 = 4294967296 = 0x100000000.
    // `>>> 0` reads the low half unsigned (HEAP32 is signed).
    // A JS Number is an IEEE754 double and holds integers exactly up to 2^53,
    // i.e. ~17,800 years of 16 kHz samples, so no BigInt is needed here.
    const startLo = this.Module.HEAP32[h / 4] >>> 0;
    const startHi = this.Module.HEAP32[h / 4 + 1];
    const start = startHi * 4294967296 /* 2^32 */ + startLo;
    const samplesPtr = this.Module.HEAP32[h / 4 + 2] / 4;
    const numSamples = this.Module.HEAP32[h / 4 + 3];

    const samples = new Float32Array(numSamples);
    for (let i = 0; i < numSamples; i++) {
      samples[i] = this.Module.HEAPF32[samplesPtr + i];
    }

    this.Module._SherpaOnnxDestroySpeechSegment(h);
    return {samples: samples, start: start};
  }

  reset() {
    this.Module._SherpaOnnxVoiceActivityDetectorReset(this.handle);
  }

  flush() {
    this.Module._SherpaOnnxVoiceActivityDetectorFlush(this.handle);
  }
};

if (typeof process == 'object' && typeof process.versions == 'object' &&
    typeof process.versions.node == 'string') {
  module.exports = {
    createVad,
    CircularBuffer,
  };
}
