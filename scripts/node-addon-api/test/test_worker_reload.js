const assert = require('node:assert/strict');
const {once} = require('node:events');
const path = require('node:path');
const {isMainThread, parentPort, Worker, workerData} =
    require('node:worker_threads');

async function checkWorkerReload(addonPath) {
  for (let count = 0; count < 3; ++count) {
    const worker = new Worker(__filename, {workerData: addonPath});
    try {
      const [readWaveType] = await once(worker, 'message');
      assert.equal(readWaveType, 'function');
    } finally {
      await worker.terminate();
    }
  }
}

if (isMainThread) {
  checkWorkerReload(path.resolve(process.argv[2])).catch(error => {
    console.error(error);
    process.exitCode = 1;
  });
} else {
  const addon = require(workerData);
  parentPort.once('message', () => {});
  parentPort.postMessage(typeof addon.readWave);
}
