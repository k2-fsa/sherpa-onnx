package com.k2fsa.sherpa.onnx.mt

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Intent
import android.net.Uri
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.lifecycle.lifecycleScope
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.zIndex
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.FileProvider
import com.k2fsa.sherpa.onnx.OfflineTranslationResult
import com.k2fsa.sherpa.onnx.OfflineTranslationChunkResult
import com.k2fsa.sherpa.onnx.VersionInfo
import java.io.File
import java.io.IOException
import java.util.Locale
import java.util.UUID
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.launch

private const val LICENSE_TEXT =
    "The model is not covered by sherpa-onnx's Apache-2.0 license. It is subject " +
        "to the VoxNexus MT Community License 1.0 and Google's Gemma Terms of Use, " +
        "including the Gemma Prohibited Use Policy. Evaluation and non-commercial " +
        "personal, academic, and research use are permitted without registration. " +
        "Commercial use by an entity with annual revenue (including affiliates) " +
        "of USD 1,000,000 or less requires registration before first use. Entities " +
        "above that threshold need an Enterprise License; notify VoxNexus within " +
        "30 days after becoming aware of exceeding the threshold, with a 90-day " +
        "grace period to obtain the license. Commercial use includes internal " +
        "business operations, products, hosted services, and distribution. " +
        "Commercial products and services must prominently display “Powered by " +
        "VoxNexus”. Redistribution must include the model license, Gemma Terms, " +
        "and NOTICE, mark modified files, use a derivative-model name that " +
        "contains but does not begin with “VoxNexus”, and pass the conditions " +
        "to recipients. Each commercial entity in a supply chain must meet the " +
        "revenue condition or hold an Enterprise License. Read the full terms " +
        "before using or redistributing the model."

class MainActivity : ComponentActivity() {
    private lateinit var manager: TranslationManager

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        manager = TranslationManager(applicationContext)
        setContent {
            MaterialTheme {
                MachineTranslationApp(manager, lifecycleScope)
            }
        }
    }

    override fun onDestroy() {
        manager.release()
        super.onDestroy()
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun MachineTranslationApp(manager: TranslationManager, coroutineScope: CoroutineScope) {
    var selectedTab by rememberSaveable { mutableStateOf(0) }

    Scaffold(
        topBar = {
            TopAppBar(
                title = {
                    Text("Next-gen Kaldi: Machine translation", fontWeight = FontWeight.Bold)
                },
            )
        },
        bottomBar = {
            NavigationBar {
                NavigationBarItem(
                    selected = selectedTab == 0,
                    onClick = { selectedTab = 0 },
                    icon = {},
                    label = { Text("Translate") },
                )
                NavigationBarItem(
                    selected = selectedTab == 1,
                    onClick = { selectedTab = 1 },
                    icon = {},
                    label = { Text("Info") },
                )
                NavigationBarItem(
                    selected = selectedTab == 2,
                    onClick = { selectedTab = 2 },
                    icon = {},
                    label = { Text("Settings") },
                )
            }
        },
    ) { padding ->
        // Keep each screen in the composition so switching tabs does not lose
        // the source text, partial chunks, or completed translation result.
        androidx.compose.foundation.layout.Box(Modifier.padding(padding)) {
            TranslationScreen(
                manager,
                coroutineScope,
                Modifier
                    .fillMaxSize()
                    .alpha(if (selectedTab == 0) 1f else 0f)
                    .zIndex(if (selectedTab == 0) 1f else 0f),
            )
            InfoScreen(
                Modifier
                    .fillMaxSize()
                    .alpha(if (selectedTab == 1) 1f else 0f)
                    .zIndex(if (selectedTab == 1) 1f else 0f),
            )
            SettingsScreen(
                manager,
                Modifier
                    .fillMaxSize()
                    .alpha(if (selectedTab == 2) 1f else 0f)
                    .zIndex(if (selectedTab == 2) 1f else 0f),
            )
        }
    }
}

@Composable
private fun TranslationScreen(
    manager: TranslationManager,
    coroutineScope: CoroutineScope,
    modifier: Modifier = Modifier,
) {
    val context = LocalContext.current
    val preferences = remember {
        context.getSharedPreferences("translation", android.content.Context.MODE_PRIVATE)
    }
    val mainHandler = remember { Handler(Looper.getMainLooper()) }
    var sourceText by remember { mutableStateOf("") }
    var sourceLanguage by rememberSaveable { mutableStateOf("eng_Latn") }
    var targetLanguage by rememberSaveable { mutableStateOf("zho_Hans") }
    var result by remember { mutableStateOf<OfflineTranslationResult?>(null) }
    var partialChunks by remember {
        mutableStateOf(listOf<OfflineTranslationChunkResult>())
    }
    var progress by remember { mutableStateOf<Float?>(null) }
    var status by remember { mutableStateOf("Ready to translate") }
    var error by remember { mutableStateOf<String?>(null) }
    var isTranslating by remember { mutableStateOf(false) }
    var speedText by remember { mutableStateOf<String?>(null) }

    fun clearResults() {
        result = null
        partialChunks = emptyList()
        progress = null
        error = null
        status = "Ready to translate"
        speedText = null
    }

    fun loadExample() {
        try {
            val resourceName = "example_${sourceLanguage.lowercase()}"
            val resourceId = context.resources.getIdentifier(
                resourceName,
                "raw",
                context.packageName,
            )
            if (resourceId == 0) {
                error = "No example text is available for the selected source language."
                return
            }

            sourceText = context.resources.openRawResource(resourceId)
                .bufferedReader(Charsets.UTF_8)
                .use { it.readText() }
                .trim()
            clearResults()
        } catch (e: Exception) {
            error = "Could not load example text: ${e.message}"
        }
    }

    val openText = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) {
            try {
                val importedText = context.contentResolver.openInputStream(uri)
                    ?.bufferedReader(Charsets.UTF_8)
                    ?.use { it.readText() }
                    ?: throw IOException("Could not open the selected document")
                sourceText = importedText
                result = null
                error = null
            } catch (e: Exception) {
                error = "Could not read text file: ${e.message}"
            }
        }
    }

    val saveText = rememberLauncherForActivityResult(
        ActivityResultContracts.CreateDocument("text/plain"),
    ) { uri ->
        if (uri != null) {
            try {
                context.contentResolver.openOutputStream(uri)
                    ?.bufferedWriter(Charsets.UTF_8)
                    ?.use { it.write(formatResult(result)) }
                    ?: throw IOException("Could not open the selected output document")
                Toast.makeText(context, "Translation saved", Toast.LENGTH_SHORT).show()
            } catch (e: Exception) {
                Toast.makeText(context, "Failed to save translation: ${e.message}", Toast.LENGTH_LONG)
                    .show()
            }
        }
    }

    fun startTranslation() {
        if (sourceText.isBlank()) {
            error = "Enter text or import a .txt/.md file first."
            return
        }

        isTranslating = true
        result = null
        partialChunks = emptyList()
        error = null
        speedText = null
        status = "Loading model and starting translation..."
        progress = 0f
        val requestSourceLanguage = sourceLanguage
        val requestTargetLanguage = targetLanguage
        val requestText = sourceText
        val startTime = System.nanoTime()
        coroutineScope.launch {
            try {
                val translated = manager.translate(
                    text = requestText,
                    sourceLanguage = requestSourceLanguage,
                    targetLanguage = requestTargetLanguage,
                    onChunk = { chunk, fraction ->
                        mainHandler.post {
                            partialChunks = partialChunks + chunk
                            progress = fraction
                            status = "${(fraction * 100).toInt()}% of source translated · " +
                                "${partialChunks.size} chunks completed · " +
                                "${chunk.inputTokens} input / ${chunk.generatedTokens} output tokens"
                        }
                    },
                )

                result = translated
                val elapsedSeconds = (System.nanoTime() - startTime) / 1_000_000_000.0
                if (elapsedSeconds > 0.0) {
                    val inputSpeed = translated.inputTokens / elapsedSeconds
                    val outputSpeed = translated.generatedTokens / elapsedSeconds
                    speedText = String.format(
                        Locale.US,
                        "Translation time: %.2f s · Input: %d tokens (%.2f tokens/s) · " +
                            "Output: %d tokens (%.2f tokens/s)",
                        elapsedSeconds,
                        translated.inputTokens,
                        inputSpeed,
                        translated.generatedTokens,
                        outputSpeed,
                    )
                }
                status = when {
                    translated.cancelled -> "Translation cancelled after the current chunk"
                    translated.complete -> "Translation complete"
                    else -> "Translation incomplete"
                }
                error = translated.error.ifEmpty { null }
                preferences.edit()
                    .putString("recent_source", requestSourceLanguage)
                    .putString("recent_target", requestTargetLanguage)
                    .apply()
            } catch (e: CancellationException) {
                status = "Translation cancelled after the current chunk"
                throw e
            } catch (e: Exception) {
                error = e.message ?: "Translation failed"
                status = "Translation failed"
            } finally {
                isTranslating = false
            }
        }
    }

    Column(
        modifier = modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        InfoCard("Translation") {
            Text("Model: ${currentModel.name}", fontSize = 13.sp)
        }
        Card(modifier = Modifier.fillMaxWidth()) {
            Column(
                Modifier.padding(12.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                Text("Languages", fontWeight = FontWeight.Bold)
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    LanguagePicker(
                        label = "Source language",
                        languages = currentModel.sourceLanguages,
                        selected = sourceLanguage,
                        recent = preferences.getString("recent_source", null),
                        onSelect = { sourceLanguage = it },
                        modifier = Modifier.weight(1f),
                    )
                    LanguagePicker(
                        label = "Target language",
                        languages = currentModel.targetLanguages,
                        selected = targetLanguage,
                        recent = preferences.getString("recent_target", null),
                        onSelect = { targetLanguage = it },
                        modifier = Modifier.weight(1f),
                    )
                }
            }
        }
        Card(modifier = Modifier.fillMaxWidth()) {
            Column(
                Modifier.padding(12.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                Text("Source text", fontWeight = FontWeight.Bold)
                OutlinedTextField(
                    value = sourceText,
                    onValueChange = { sourceText = it },
                    label = { Text("Enter text to translate") },
                    modifier = Modifier.fillMaxWidth().height(180.dp),
                    enabled = !isTranslating,
                )
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    OutlinedButton(
                        onClick = { loadExample() },
                        enabled = !isTranslating,
                    ) { Text("Example") }
                    OutlinedButton(
                        onClick = {
                            openText.launch(arrayOf("text/plain", "text/markdown", "text/*"))
                        },
                        enabled = !isTranslating,
                    ) { Text("Import file") }
                }
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Button(onClick = { startTranslation() }, enabled = !isTranslating) {
                        Text("Translate")
                    }
                    OutlinedButton(
                        onClick = { clearResults() },
                        enabled = !isTranslating &&
                            (result != null || partialChunks.isNotEmpty() || error != null),
                    ) { Text("Clear") }
                    if (isTranslating) {
                        OutlinedButton(
                            onClick = {
                                manager.cancel()
                                status = "Stopping after the current chunk…"
                            },
                        ) { Text("Stop") }
                    }
                }
            }
        }

        if (isTranslating || result?.chunks?.isNotEmpty() == true) {
            Card(modifier = Modifier.fillMaxWidth()) {
                Column(
                    Modifier.padding(12.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    Text(status, fontSize = 13.sp)
                    if (isTranslating && (progress == null || progress == 0f)) {
                        LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
                    } else {
                        LinearProgressIndicator(
                            progress = progress ?: 0f,
                            modifier = Modifier.fillMaxWidth(),
                        )
                    }
                }
            }
        } else {
            Text(status, fontSize = 13.sp)
        }
        error?.let { Text(it, color = MaterialTheme.colorScheme.error) }

        result?.let { translated ->
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                OutlinedButton(
                    onClick = { saveText.launch("translation.txt") },
                    enabled = translated.chunks.isNotEmpty(),
                ) { Text("Save") }
                OutlinedButton(
                    onClick = {
                        val file = File(
                            context.cacheDir,
                            "shared/translation-${UUID.randomUUID()}.txt",
                        )
                        file.parentFile?.mkdirs()
                        file.writeText(formatResult(translated))
                        val uri = FileProvider.getUriForFile(
                            context,
                            "${context.packageName}.fileprovider",
                            file,
                        )
                        val intent = Intent(Intent.ACTION_SEND).apply {
                            type = "text/plain"
                            putExtra(Intent.EXTRA_STREAM, uri)
                            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                        }
                        context.startActivity(Intent.createChooser(intent, "Share translation"))
                    },
                    enabled = translated.chunks.isNotEmpty(),
                ) { Text("Share") }
            }
        }
        speedText?.let {
            InfoCard("Performance") {
                Text(it, fontSize = 13.sp)
            }
        }

        val visibleChunks = if (isTranslating) partialChunks else result?.chunks.orEmpty()
        visibleChunks.forEachIndexed { index, chunk ->
            TranslationChunkCard(index + 1, chunk)
        }
    }
}

@Composable
private fun LanguagePicker(
    label: String,
    languages: List<LanguageInfo>,
    selected: String,
    recent: String?,
    onSelect: (String) -> Unit,
    modifier: Modifier = Modifier,
) {
    var expanded by remember { mutableStateOf(false) }
    val ordered = remember(languages, recent) {
        languages.sortedWith(compareBy<LanguageInfo> { it.code != recent }.thenBy { it.name })
    }
    val selectedName = languages.firstOrNull { it.code == selected }?.name ?: selected

    Column(modifier) {
        Text(label, fontSize = 12.sp, fontWeight = FontWeight.SemiBold)
        OutlinedButton(onClick = { expanded = true }, modifier = Modifier.fillMaxWidth()) {
            Text(selectedName, maxLines = 1)
        }
        DropdownMenu(expanded = expanded, onDismissRequest = { expanded = false }) {
            ordered.forEach { language ->
                DropdownMenuItem(
                    text = {
                        Text(
                            if (language.code == recent) {
                                "${language.name} · recent"
                            } else {
                                language.name
                            },
                        )
                    },
                    onClick = {
                        onSelect(language.code)
                        expanded = false
                    },
                )
            }
        }
    }
}

@Composable
private fun InfoScreen(modifier: Modifier = Modifier) {
    val context = LocalContext.current

    Column(
        modifier = modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        InfoCard("Version") {
            InfoRow("sherpa-onnx", VersionInfo.version)
            InfoRow("Git revision", VersionInfo.gitSha1)
            InfoRow("Git date", VersionInfo.gitDate)
            InfoRow("ONNX Runtime", VersionInfo.onnxruntimeVersion)
        }
        InfoCard("Model") {
            InfoRow("Name", currentModel.name)
            InfoRow(
                "APK download URL",
                "https://github.com/k2-fsa/sherpa-onnx/releases/tag/mt-models",
            )
            InfoRow("Architecture", "VoxNexus MT 0.6B, shared-weight ONNX")
            InfoRow("Precision", "INT4 weights; float32 activations and KV cache")
            InfoRow("Languages", "33 language and script variants")
            LinkButton("Model release details") {
                openUrl(context, "https://github.com/k2-fsa/sherpa-onnx/releases/tag/mt-models")
            }
            LinkButton("Download this Android APK") {
                openUrl(context, "https://github.com/k2-fsa/sherpa-onnx/releases/tag/mt-models")
            }
        }
        InfoCard("License conditions") {
            Text(LICENSE_TEXT, fontSize = 13.sp)
            Spacer(Modifier.height(8.dp))
            Text("License: ${currentModel.licenseName}", fontWeight = FontWeight.SemiBold)
            LinkButton("Read the complete model license and terms") {
                openUrl(context, currentModel.licenseUrl)
            }
            LinkButton("Original VoxNexus model") {
                openUrl(context, "https://huggingface.co/voxnexusai/VoxNexus-MT-0.6B")
            }
        }
        Text(
            "Translation runs locally on this device. Source text is not sent to a network service.",
            fontSize = 13.sp,
            fontWeight = FontWeight.SemiBold,
        )
    }
}

@Composable
private fun SettingsScreen(
    manager: TranslationManager,
    modifier: Modifier = Modifier,
) {
    val context = LocalContext.current
    val preferences = remember {
        context.getSharedPreferences("translation", android.content.Context.MODE_PRIVATE)
    }
    val current = remember {
        val defaults = manager.getSettings()
        TranslationSettings(
            maxSourceTokens = preferences.getInt("max_source_tokens", defaults.maxSourceTokens),
            maxNewTokens = preferences.getInt("max_new_tokens", defaults.maxNewTokens),
            numThreads = preferences.getInt("num_threads", defaults.numThreads),
        ).also(manager::setSettings)
    }
    var maxSourceTokens by rememberSaveable {
        mutableStateOf(current.maxSourceTokens.toString())
    }
    var maxNewTokens by rememberSaveable {
        mutableStateOf(current.maxNewTokens.toString())
    }
    var numThreads by rememberSaveable { mutableStateOf(current.numThreads.toString()) }
    var message by remember { mutableStateOf<String?>(null) }

    Column(
        modifier = modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        InfoCard("Translation settings") {
            Text(
                "These values apply to the next translation. Smaller token limits reduce " +
                    "memory use and may create more chunks.",
                fontSize = 13.sp,
            )
            OutlinedTextField(
                value = maxSourceTokens,
                onValueChange = { maxSourceTokens = it },
                label = { Text("Maximum source tokens (minimum 5)") },
                singleLine = true,
                modifier = Modifier.fillMaxWidth(),
            )
            OutlinedTextField(
                value = maxNewTokens,
                onValueChange = { maxNewTokens = it },
                label = { Text("Maximum new tokens") },
                singleLine = true,
                modifier = Modifier.fillMaxWidth(),
            )
            OutlinedTextField(
                value = numThreads,
                onValueChange = { numThreads = it },
                label = { Text("ONNX Runtime threads") },
                singleLine = true,
                modifier = Modifier.fillMaxWidth(),
            )
            Button(
                onClick = {
                    try {
                        manager.setSettings(
                            TranslationSettings(
                                maxSourceTokens = maxSourceTokens.toInt(),
                                maxNewTokens = maxNewTokens.toInt(),
                                numThreads = numThreads.toInt(),
                            ),
                        )
                        preferences.edit()
                            .putInt("max_source_tokens", maxSourceTokens.toInt())
                            .putInt("max_new_tokens", maxNewTokens.toInt())
                            .putInt("num_threads", numThreads.toInt())
                            .apply()
                        message = "Settings saved"
                    } catch (e: Exception) {
                        message = e.message ?: "Invalid settings"
                    }
                },
            ) { Text("Save settings") }
            message?.let { Text(it, fontSize = 13.sp) }
        }
    }
}

@Composable
private fun InfoCard(title: String, content: @Composable () -> Unit) {
    Card(modifier = Modifier.fillMaxWidth()) {
        Column(
            Modifier.padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Text(title, fontSize = 17.sp, fontWeight = FontWeight.Bold)
            content()
        }
    }
}

@Composable
private fun InfoRow(label: String, value: String) {
    Column {
        Text(label, fontSize = 11.sp, color = MaterialTheme.colorScheme.secondary)
        Text(value, fontSize = 14.sp)
    }
}

@Composable
private fun TranslationChunkCard(index: Int, chunk: OfflineTranslationChunkResult) {
    val context = LocalContext.current

    fun copy(label: String, text: String) {
        val clipboard = context.getSystemService(ClipboardManager::class.java)
        clipboard.setPrimaryClip(ClipData.newPlainText(label, text))
        Toast.makeText(context, "$label copied", Toast.LENGTH_SHORT).show()
    }

    Card(
        modifier = Modifier.fillMaxWidth(),
        colors = CardDefaults.cardColors(
            containerColor = MaterialTheme.colorScheme.surfaceVariant,
        ),
    ) {
        Column(
            Modifier.padding(12.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Text("Chunk $index", fontWeight = FontWeight.Bold)
            Text("Source", fontSize = 12.sp, fontWeight = FontWeight.SemiBold)
            Text(chunk.sourceText, fontSize = 14.sp)
            Text("Translation", fontSize = 12.sp, fontWeight = FontWeight.SemiBold)
            Text(chunk.text, fontSize = 15.sp, color = MaterialTheme.colorScheme.primary)
            Row(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                TextButton(
                    onClick = { copy("Source text", chunk.sourceText) },
                    modifier = Modifier.weight(1f),
                ) {
                    Text("Copy source")
                }
                TextButton(
                    onClick = { copy("Translation", chunk.text) },
                    modifier = Modifier.weight(1f),
                ) {
                    Text("Copy translation")
                }
            }
            TextButton(
                onClick = {
                    copy("Source and translation", "Source:\n${chunk.sourceText}\n\n" +
                        "Translation:\n${chunk.text}")
                },
                modifier = Modifier.fillMaxWidth(),
            ) {
                Text("Copy source and translation")
            }
        }
    }
}

@Composable
private fun LinkButton(label: String, onClick: () -> Unit) {
    TextButton(onClick = onClick) { Text(label) }
}

private fun openUrl(context: android.content.Context, url: String) {
    context.startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(url)))
}

private fun formatResult(result: OfflineTranslationResult?): String {
    if (result == null) return ""
    return result.chunks.joinToString("\n\n") { chunk ->
        "Source:\n${chunk.sourceText}\n\nTranslation:\n${chunk.text}"
    }
}
