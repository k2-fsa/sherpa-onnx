# Offline machine translation Android demo

This is a local machine-translation demo for sherpa-onnx. The Translate tab
lets users choose source and target languages, import UTF-8 `.txt` or `.md`
files, translate text in chunks, save the translated source/target pairs to a
file, share the result with another app, and cancel after the current chunk.
Translation runs in an IO coroutine, and each finished chunk appears in the UI
through the callback. The Info tab shows the sherpa-onnx and ONNX Runtime
versions, the selected model, its license conditions, and a link to download
the APK.

The current APK bundles the INT4 ONNX package for VoxNexus MT 0.6B. The app
keeps model metadata and backend selection separate from the translation UI:
`ModelConfig.kt` describes a model's files, backend, supported languages, and
license, while `TranslationManager.kt` creates and owns the sherpa-onnx
translator. Adding another model involves registering its metadata and backend
configuration there; the language selectors and Info tab read from the
selected model configuration. The current language list contains all 33
language and script tags supported by VoxNexus. Recently used source and target
languages are moved to the top of their respective lists.

The bundled VoxNexus model is **not covered by sherpa-onnx's Apache-2.0
software license**. It is subject to the VoxNexus MT Community License 1.0 and
Google's Gemma Terms of Use, including the Gemma Prohibited Use Policy.
Evaluation and non-commercial personal, academic, and research use are allowed
without registration. Commercial use by an entity with consolidated annual
revenue, including affiliates, of USD 1,000,000 or less requires registration
before first use. Larger organizations need an Enterprise License and must
notify VoxNexus within 30 days after learning that they exceed the threshold;
a 90-day grace period applies while obtaining the license. Commercial use
includes internal business operations, products, hosted services, and
redistribution. Commercial products and services must prominently display
“Powered by VoxNexus”. Redistribution must provide the VoxNexus license, Gemma
Terms, and NOTICE, mark modified files, and pass the applicable restrictions to
recipients. Each commercial entity in a supply chain must qualify separately
or have an Enterprise License. See the full terms in the app's Info tab and the
[mt-models release](https://github.com/k2-fsa/sherpa-onnx/releases/tag/mt-models).

The APK workflow builds one APK for each of `arm64-v8a`, `armeabi-v7a`,
`x86_64`, and `x86`, then uploads them to the `mt-models` GitHub release. APK
filenames include the model identifier and ABI, for example
`sherpa-onnx-voxnexus-mt-0.6b-int4-arm64-v8a.apk`.
