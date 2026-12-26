let enabled = true;
let warnedInElectron = false;

function isElectron() {
  return typeof process == 'object' &&
      typeof process.versions == 'object' &&
      typeof process.versions.electron == 'string';
}

function shouldUseExternalBuffer(requested = true) {
  if (!requested || !enabled) {
    return false;
  }

  if (isElectron()) {
    if (!warnedInElectron) {
      console.warn(
          'External buffers are disabled in Electron. Set the global ' +
          'enableExternalBuffer option to false to silence this warning.');
      warnedInElectron = true;
    }
    return false;
  }

  return true;
}

function setExternalBufferEnabled(value) {
  if (typeof value != 'boolean') {
    throw new TypeError('externalBufferEnabled must be a boolean');
  }
  enabled = value;
}

module.exports = {
  shouldUseExternalBuffer,
  setExternalBufferEnabled,
};
