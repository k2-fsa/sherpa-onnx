/** @typedef {import('./types').WaveObject} WaveObject */
/** @typedef {import('./types').MultiChannelWaveObject} MultiChannelWaveObject */

const addon = require('./addon.js');
const externalBuffer = require('./external-buffer.js');

/**
 * Read a wave file from disk.
 * @param {string} filename
 * @param {boolean} [enableExternalBuffer=true]
 * @returns {WaveObject}
 */
function readWave(filename, enableExternalBuffer = true) {
  return addon.readWave(
      filename, externalBuffer.shouldUseExternalBuffer(enableExternalBuffer));
}

/**
 * Read a wave from binary data.
 * @param {Uint8Array} data - Binary contents of a wave file.
 * @param {boolean} [enableExternalBuffer=true]
 * @returns {WaveObject}
 */
function readWaveFromBinary(data, enableExternalBuffer = true) {
  return addon.readWaveFromBinary(
      data, externalBuffer.shouldUseExternalBuffer(enableExternalBuffer));
}

/**
 * Write a wave file to disk.
 * @param {string} filename
 * @param {WaveObject} obj - { samples: Float32Array, sampleRate: number }
 * @returns {boolean}
 */
function writeWave(filename, obj) {
  return addon.writeWave(filename, obj);
}

/**
 * Read a multi-channel wave file from disk.
 * @param {string} filename
 * @param {boolean} [enableExternalBuffer=true]
 * @returns {MultiChannelWaveObject}
 */
function readWaveMultiChannel(filename, enableExternalBuffer = true) {
  return addon.readWaveMultiChannel(
      filename, externalBuffer.shouldUseExternalBuffer(enableExternalBuffer));
}

/**
 * Write a multi-channel wave file to disk.
 * @param {string} filename
 * @param {MultiChannelWaveObject} obj - { samples: Float32Array[], sampleRate: number }
 * @returns {boolean}
 */
function writeWaveMultiChannel(filename, obj) {
  return addon.writeWaveMultiChannel(filename, obj);
}

module.exports = {
  readWave,
  readWaveFromBinary,
  writeWave,
  readWaveMultiChannel,
  writeWaveMultiChannel,
};
