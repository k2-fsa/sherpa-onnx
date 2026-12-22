package com.k2fsa.sherpa.onnx.mt

/** Configuration and display information for a model bundled in this APK. */
data class TranslationModelInfo(
    val id: String,
    val name: String,
    val directory: String,
    val archive: String,
    val backend: TranslationBackend,
    val sourceLanguages: List<LanguageInfo>,
    val targetLanguages: List<LanguageInfo>,
    val licenseName: String,
    val licenseUrl: String,
)

data class LanguageInfo(val code: String, val name: String)

/** Native API backend used by a model package. */
enum class TranslationBackend {
    VoxNexusMt,
}

val voxnexusLanguages = listOf(
    LanguageInfo("eng_Latn", "English"),
    LanguageInfo("zho_Hans", "Chinese (Simplified)"),
    LanguageInfo("zho_Hant", "Chinese (Traditional)"),
    LanguageInfo("hin_Deva", "Hindi"),
    LanguageInfo("spa_Latn", "Spanish"),
    LanguageInfo("arb_Arab", "Modern Standard Arabic"),
    LanguageInfo("fra_Latn", "French"),
    LanguageInfo("ben_Beng", "Bengali"),
    LanguageInfo("por_Latn", "Portuguese"),
    LanguageInfo("ind_Latn", "Indonesian"),
    LanguageInfo("urd_Arab", "Urdu"),
    LanguageInfo("rus_Cyrl", "Russian"),
    LanguageInfo("deu_Latn", "German"),
    LanguageInfo("jpn_Jpan", "Japanese"),
    LanguageInfo("mar_Deva", "Marathi"),
    LanguageInfo("vie_Latn", "Vietnamese"),
    LanguageInfo("tel_Telu", "Telugu"),
    LanguageInfo("tur_Latn", "Turkish"),
    LanguageInfo("tgl_Latn", "Tagalog"),
    LanguageInfo("tam_Taml", "Tamil"),
    LanguageInfo("pes_Arab", "Western Persian"),
    LanguageInfo("kor_Hang", "Korean"),
    LanguageInfo("tha_Thai", "Thai"),
    LanguageInfo("ita_Latn", "Italian"),
    LanguageInfo("guj_Gujr", "Gujarati"),
    LanguageInfo("pol_Latn", "Polish"),
    LanguageInfo("mya_Mymr", "Burmese"),
    LanguageInfo("ukr_Cyrl", "Ukrainian"),
    LanguageInfo("zsm_Latn", "Standard Malay"),
    LanguageInfo("nld_Latn", "Dutch"),
    LanguageInfo("khm_Khmr", "Khmer"),
    LanguageInfo("ces_Latn", "Czech"),
    LanguageInfo("heb_Hebr", "Hebrew"),
)

/** Models are listed here so additional architectures can be added later. */
const val SELECTED_MODEL_ID = "voxnexus-mt-0.6b-int4"

val translationModels = listOf(
    TranslationModelInfo(
        id = "voxnexus-mt-0.6b-int4",
        name = "sherpa-onnx VoxNexus MT 0.6B INT4",
        directory = "sherpa-onnx-voxnexus-mt-0.6b-int4",
        archive = "sherpa-onnx-voxnexus-mt-0.6b-int4.tar.bz2",
        backend = TranslationBackend.VoxNexusMt,
        sourceLanguages = voxnexusLanguages,
        targetLanguages = voxnexusLanguages,
        licenseName = "VoxNexus MT Community License 1.0 + Google Gemma Terms",
        licenseUrl = "https://github.com/k2-fsa/sherpa-onnx/releases/tag/mt-models",
    ),
)

val currentModel: TranslationModelInfo
    get() = translationModels.first { it.id == SELECTED_MODEL_ID }
