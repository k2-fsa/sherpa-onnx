package com.k2fsa.sherpa.onnx.vad.asr

import android.Manifest
import java.io.File
import android.content.Context
import android.content.pm.PackageManager
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.Bundle
import android.text.method.ScrollingMovementMethod
import android.util.Log
import android.widget.Button
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.ActivityCompat
import com.k2fsa.sherpa.onnx.OfflineRecognizer
import com.k2fsa.sherpa.onnx.OfflineRecognizerConfig
import com.k2fsa.sherpa.onnx.R
import com.k2fsa.sherpa.onnx.Vad
import com.k2fsa.sherpa.onnx.getFeatureConfig
import com.k2fsa.sherpa.onnx.getOfflineModelConfig
import com.k2fsa.sherpa.onnx.getVadModelConfig
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlin.concurrent.thread
import androidx.lifecycle.lifecycleScope

private fun copyModelDirectory(context: Context, assetPath: String): String {
    val destination = File(context.filesDir, assetPath)
    fun copy(path: String, target: File) {
        val children = context.assets.list(path) ?: error("Cannot list asset: $path")
        if (children.isNotEmpty()) {
            check(target.isDirectory || target.mkdirs()) { "Cannot create $target" }
            for (child in children) {
                copy("$path/$child", File(target, child))
            }
        } else {
            context.assets.open(path).use { input ->
                target.outputStream().use { output -> input.copyTo(output) }
            }
        }
    }
    // Copy on initialization so app updates cannot reuse stale model files.
    if (destination.exists()) {
        check(destination.deleteRecursively()) { "Cannot remove $destination" }
    }
    check(destination.parentFile!!.isDirectory || destination.parentFile!!.mkdirs())
    copy(assetPath, destination)
    return destination.absolutePath
}



private fun assetExists(assetManager: android.content.res.AssetManager, path: String): Boolean {
    val dir = path.substringBeforeLast('/', "")
    val fileName = path.substringAfterLast('/')
    return assetManager.list(dir)?.contains(fileName) == true
}

private fun copyAssetToInternalStorage(path: String, context: Context): String {
    val target = File(context.filesDir, path)
    if (!assetExists(context.assets, path)) {
        return target.absolutePath
    }
    target.parentFile?.mkdirs()
    context.assets.open(path).use { input ->
        target.outputStream().use { output -> input.copyTo(output) }
    }
    return target.absolutePath
}

private fun assetHasExternalData(
    assetManager: android.content.res.AssetManager, path: String
): Boolean {
    if (!path.endsWith(".onnx")) return false
    val stem = path.removeSuffix(".onnx")
    return listOf("$stem.weights", "$stem.data").any {
        assetExists(assetManager, it)
    }
}

private fun copyModelFileWithExternalData(path: String, context: Context): String {
    val copied = copyAssetToInternalStorage(path, context)
    val stem = path.removeSuffix(".onnx")
    for (suffix in listOf(".weights", ".data")) {
        copyAssetToInternalStorage(stem + suffix, context)
    }
    return copied
}

private fun copyOrtConfigForModel(path: String, context: Context): String? {
    val dir = path.substringBeforeLast('/', "")
    val assetPath = if (dir.isEmpty()) "ort.config" else "$dir/ort.config"
    if (!assetExists(context.assets, assetPath)) return null
    return copyAssetToInternalStorage(assetPath, context)
}

private const val TAG = "sherpa-onnx"
private const val REQUEST_RECORD_AUDIO_PERMISSION = 200

class MainActivity : AppCompatActivity() {

    private lateinit var recordButton: Button
    private lateinit var textView: TextView

    private lateinit var vad: Vad

    private var audioRecord: AudioRecord? = null
    private var recordingThread: Thread? = null
    private val audioSource = MediaRecorder.AudioSource.MIC
    private val sampleRateInHz = 16000
    private val channelConfig = AudioFormat.CHANNEL_IN_MONO

    // Note: We don't use AudioFormat.ENCODING_PCM_FLOAT
    // since the AudioRecord.read(float[]) needs API level >= 23
    // but we are targeting API level >= 21
    private val audioFormat = AudioFormat.ENCODING_PCM_16BIT

    private val permissions: Array<String> = arrayOf(Manifest.permission.RECORD_AUDIO)

    // Non-streaming ASR
    private lateinit var offlineRecognizer: OfflineRecognizer

    private var idx: Int = 0
    private var lastText: String = ""

    @Volatile
    private var isRecording: Boolean = false

    override fun onRequestPermissionsResult(
        requestCode: Int, permissions: Array<String>, grantResults: IntArray
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        val permissionToRecordAccepted = if (requestCode == REQUEST_RECORD_AUDIO_PERMISSION) {
            grantResults[0] == PackageManager.PERMISSION_GRANTED
        } else {
            false
        }

        if (!permissionToRecordAccepted) {
            Log.e(TAG, "Audio record is disallowed")
            finish()
        }

        Log.i(TAG, "Audio record is permitted")
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        ActivityCompat.requestPermissions(this, permissions, REQUEST_RECORD_AUDIO_PERMISSION)

        textView = findViewById(R.id.my_text)
        textView.movementMethod = ScrollingMovementMethod()

        recordButton = findViewById(R.id.record_button)
        recordButton.isEnabled = false
        recordButton.setOnClickListener { onclick() }

        textView.text = "Initializing models... Please wait."

        lifecycleScope.launch(Dispatchers.IO) {
            Log.i(TAG, "Start to initialize model")
            initVadModel()
            Log.i(TAG, "Finished initializing model")

            Log.i(TAG, "Start to initialize non-streaming recognizer")
            initOfflineRecognizer()
            Log.i(TAG, "Finished initializing non-streaming recognizer")

            withContext(Dispatchers.Main) {
                recordButton.isEnabled = true
                textView.text = "" 
                Log.i(TAG, "Model initialization completed, button enabled")
            }
        }
    }

    private fun onclick() {
        if (!isRecording) {
            val ret = initMicrophone()
            if (!ret) {
                Log.e(TAG, "Failed to initialize microphone")
                return
            }
            Log.i(TAG, "state: ${audioRecord?.state}")
            audioRecord!!.startRecording()
            recordButton.setText(R.string.stop)
            isRecording = true

            textView.text = ""
            lastText = ""
            idx = 0

            vad.reset()
            recordingThread = thread(true) {
                processSamples()
            }
            Log.i(TAG, "Started recording")
        } else {
            isRecording = false

            audioRecord!!.stop()
            audioRecord!!.release()
            audioRecord = null

            recordButton.setText(R.string.start)
            Log.i(TAG, "Stopped recording")
        }
    }

    private  fun initVadModel() {
        val type = 0
        Log.i(TAG, "Select VAD model type ${type}")
        val config = getVadModelConfig(type)

        vad = Vad(
            assetManager = application.assets,
            config = config!!,
        )
    }

    private fun initMicrophone(): Boolean {
        if (ActivityCompat.checkSelfPermission(
                this, Manifest.permission.RECORD_AUDIO
            ) != PackageManager.PERMISSION_GRANTED
        ) {
            ActivityCompat.requestPermissions(this, permissions, REQUEST_RECORD_AUDIO_PERMISSION)
            return false
        }

        val numBytes = AudioRecord.getMinBufferSize(sampleRateInHz, channelConfig, audioFormat)
        Log.i(
            TAG, "buffer size in milliseconds: ${numBytes * 1000.0f / sampleRateInHz}"
        )

        audioRecord = AudioRecord(
            audioSource,
            sampleRateInHz,
            channelConfig,
            audioFormat,
            numBytes * 2 // a sample has two bytes as we are using 16-bit PCM
        )
        return true
    }

    private fun processSamples() {
        Log.i(TAG, "processing samples")

        val bufferSize = 512 // in samples
        val buffer = ShortArray(bufferSize)
        val coroutineScope = CoroutineScope(Dispatchers.IO)


        while (isRecording) {
            val ret = audioRecord?.read(buffer, 0, buffer.size)
            if (ret != null && ret > 0) {
                val samples = FloatArray(ret) { buffer[it] / 32768.0f }

                vad.acceptWaveform(samples)
                while(!vad.empty()) {
                    var segment = vad.front()
                    coroutineScope.launch {
                        val text = runSecondPass(segment.samples)
                        if (text.isNotBlank()) {
                            withContext(Dispatchers.Main) {
                                lastText = "${lastText}\n${idx}: ${text}"
                                idx += 1
                                textView.text = lastText.lowercase()
                            }
                        }
                    }

                    vad.pop();
                }
            }
        }

        // Clean up the coroutine scope when done
        coroutineScope.cancel()
    }

    private fun initOfflineRecognizer() {
        // Please change getOfflineModelConfig() to add new models
        // See https://k2-fsa.github.io/sherpa/onnx/pretrained_models/index.html
        // for a list of available models
        val asrModelType = 0
        val asrRuleFsts: String?
        asrRuleFsts = null
        Log.i(TAG, "Select model type ${asrModelType} for ASR")

        val config = OfflineRecognizerConfig(
            featConfig = getFeatureConfig(sampleRate = sampleRateInHz, featureDim = 80),
            modelConfig = getOfflineModelConfig(type = asrModelType)!!,
        )
        if (asrRuleFsts != null) {
            config.ruleFsts = asrRuleFsts;
        }

        val kaldi = config.modelConfig.kaldi
        var assetManager: android.content.res.AssetManager? = application.assets
        if (kaldi.modelDir.isNotEmpty()) {
            kaldi.modelDir = copyModelDirectory(this, kaldi.modelDir)
            assetManager = null
        }

        // External ONNX data cannot be resolved through Android AssetManager.
        // Copy the complete Nemo model set and ort.config to filesDir when an
        // encoder/model has a neighboring .weights or .data file, then use
        // filesystem paths and disable ORT prepacking.
        val transducer = config.modelConfig.transducer
        val transducerEncoderAsset = transducer.encoder
        if (assetHasExternalData(application.assets, transducerEncoderAsset)) {
            transducer.encoder = copyModelFileWithExternalData(transducerEncoderAsset, this)
            transducer.decoder = copyModelFileWithExternalData(transducer.decoder, this)
            transducer.joiner = copyModelFileWithExternalData(transducer.joiner, this)
            config.modelConfig.tokens = copyAssetToInternalStorage(config.modelConfig.tokens, this)
            copyOrtConfigForModel(transducerEncoderAsset, this)?.let {
                config.modelConfig.provider = "cpu:$it"
            }
            assetManager = null
        }

        val nemo = config.modelConfig.nemo
        val nemoModelAsset = nemo.model
        if (assetHasExternalData(application.assets, nemoModelAsset)) {
            nemo.model = copyModelFileWithExternalData(nemoModelAsset, this)
            config.modelConfig.tokens = copyAssetToInternalStorage(config.modelConfig.tokens, this)
            copyOrtConfigForModel(nemoModelAsset, this)?.let {
                config.modelConfig.provider = "cpu:$it"
            }
            assetManager = null
        }

        offlineRecognizer = OfflineRecognizer(
            assetManager = assetManager,
            config = config,
        )
    }

    private fun runSecondPass(samples: FloatArray): String {
        val stream = offlineRecognizer.createStream()
        stream.acceptWaveform(samples, sampleRateInHz)
        offlineRecognizer.decode(stream)
        val result = offlineRecognizer.getResult(stream)
        stream.release()
        return result.text
    }
}
