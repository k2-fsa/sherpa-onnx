// sherpa-onnx/csrc/forced-aligner.cc
//
// Copyright (c)  2026  Xiaomi Corporation

#include "sherpa-onnx/csrc/forced-aligner.h"

#include <iomanip>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/forced-aligner-impl.h"
#include "sherpa-onnx/csrc/macros.h"

namespace sherpa_onnx {

void ForcedAlignmentOptions::Register(ParseOptions *po) {
  po->Register("beam", &beam,
               "Decoding beam used by the alignment search. Larger is more "
               "accurate and slower.");
  po->Register("retry-beam", &retry_beam,
               "Beam used to retry failed alignments. 0 disables retry.");
  po->Register("transition-scale", &transition_scale,
               "Transition-probability scale [relative to acoustics]");
  po->Register("self-loop-scale", &self_loop_scale,
               "Scale of self-loop versus non-self-loop log probs [relative "
               "to acoustics]");
  po->Register("acoustic-scale", &acoustic_scale,
               "Scaling factor for acoustic likelihoods");
}

std::string ForcedAlignmentOptions::ToString() const {
  std::ostringstream os;
  os << "ForcedAlignmentOptions(";
  os << "beam=" << beam << ", ";
  os << "retry_beam=" << retry_beam << ", ";
  os << "transition_scale=" << transition_scale << ", ";
  os << "self_loop_scale=" << self_loop_scale << ", ";
  os << "acoustic_scale=" << acoustic_scale << ")";
  return os.str();
}

void ForcedAlignerConfig::Register(ParseOptions *po) {
  po->Register("model-type", &model_type,
               "Type of the model in --model-dir: mfa (a kaldi GMM model of "
               "the Montreal Forced Aligner, the default) or ciada (a neural "
               "model for many languages).");
  po->Register("num-threads", &num_threads,
               "Number of threads. Used only by --model-type=ciada");
  po->Register("provider", &provider,
               "Specify a provider to use: cpu, cuda, coreml. Used only by "
               "--model-type=ciada");
  po->Register(
      "model-dir", &model_dir,
      "Directory of the acoustic model. For --model-type=ciada it must\n"
      "contain speech.onnx, listen.onnx and pairs.onnx. For\n"
      "--model-type=mfa it must contain:\n"
      "  meta.json     feature chain parameters (mfcc/pitch/cmvn, silence\n"
      "                probability, OOV phone)\n"
      "  final.alimdl  the alignment model, kaldi format: TransitionModel +\n"
      "                AmDiagGmm. NOTE: this is final.alimdl, not final.mdl\n"
      "  tree          the context dependency tree (kaldi ContextDependency)\n"
      "  lda.mat       the LDA transform of the feature chain; required for\n"
      "                models whose chain ends in splice+LDA (most MFA GMM\n"
      "                models), optional otherwise\n"
      "  phones.txt    phone symbol table ('symbol id' per line); when it is\n"
      "                missing the phones list of meta.json is used instead\n"
      "Files not used by the aligner (final.mdl, phone_lm.fst,\n"
      "graphemes.txt, phone_pdf.counts, ...) may be present and are ignored.");
  po->Register("lexicon", &lexicon,
               "Pronunciation dictionary used to build the lexicon FST. "
               "Please see forced-aligner.h for the format.");
  po->Register("debug", &debug,
               "true to print debug information (model info while loading, "
               "per-utterance alignment info in Compute).");
  options.Register(po);
}

// 'exists' resolves a path either against the file system or against a
// resource manager.
template <typename Exists>
static bool ValidateForcedAlignerConfig(const ForcedAlignerConfig &config,
                                        const Exists &exists) {
  if (config.model_dir.empty()) {
    SHERPA_ONNX_LOGE("model-dir is empty");
    return false;
  }
  if (config.lexicon.empty()) {
    SHERPA_ONNX_LOGE("lexicon is empty");
    return false;
  }

  std::vector<std::string> required;
  if (config.model_type.empty() || config.model_type == "mfa") {
    required = {"meta.json"};
  } else if (config.model_type == "ciada") {
    if (config.num_threads < 1) {
      SHERPA_ONNX_LOGE("num_threads should be > 0. Given %d",
                       config.num_threads);
      return false;
    }

    required = {"speech.onnx", "listen.onnx", "pairs.onnx"};
  } else {
    SHERPA_ONNX_LOGE("Unsupported model-type: '%s'. Expect mfa or ciada",
                     config.model_type.c_str());
    return false;
  }
  for (const auto &name : required) {
    if (!exists(config.model_dir + "/" + name)) {
      SHERPA_ONNX_LOGE("no %s in model-dir: '%s'", name.c_str(),
                       config.model_dir.c_str());
      return false;
    }
  }

  if (!exists(config.lexicon)) {
    SHERPA_ONNX_LOGE("lexicon does not exist: '%s'", config.lexicon.c_str());
    return false;
  }
  return true;
}

bool ForcedAlignerConfig::Validate() const {
  return ValidateForcedAlignerConfig(
      *this, [](const std::string &p) -> bool { return FileExists(p); });
}

template <typename Manager>
bool ForcedAlignerConfig::Validate(Manager *mgr) const {
  return ValidateForcedAlignerConfig(
      *this,
      [mgr](const std::string &p) -> bool { return FileExists(mgr, p); });
}

#if __ANDROID_API__ >= 9
template bool ForcedAlignerConfig::Validate(AAssetManager *mgr) const;
#endif

#if __OHOS__
template bool ForcedAlignerConfig::Validate(NativeResourceManager *mgr) const;
#endif

std::string ForcedAlignerConfig::ToString() const {
  std::ostringstream os;
  os << "ForcedAlignerConfig(";
  os << "model_dir=\"" << model_dir << "\", ";
  os << "lexicon=\"" << lexicon << "\", ";
  os << options.ToString() << ", ";
  os << "debug=" << (debug ? "True" : "False") << ", ";
  os << "model_type=\"" << model_type << "\", ";
  os << "num_threads=" << num_threads << ", ";
  os << "provider=\"" << provider << "\")";
  return os.str();
}

// Inside a Praat text tier, a double quote is written as two double quotes.
static std::string EscapeTextGridText(const std::string &s) {
  std::string out;
  out.reserve(s.size());
  for (char c : s) {
    if (c == '"') {
      out += "\"\"";
    } else {
      out += c;
    }
  }
  return out;
}

std::string ForcedAlignmentResult::ToTextGrid() const {
  std::ostringstream os;
  os << std::fixed << std::setprecision(4);

  os << "File type = \"ooTextFile\"\n";
  os << "Object class = \"TextGrid\"\n";
  os << "\n";
  os << "xmin = 0\n";
  os << "xmax = " << duration << "\n";
  os << "tiers? <exists>\n";
  os << "size = " << tiers.size() << "\n";
  os << "item []:\n";

  for (size_t i = 0; i != tiers.size(); ++i) {
    const auto &tier = tiers[i];
    os << "    item [" << i + 1 << "]:\n";
    os << "        class = \"IntervalTier\"\n";
    os << "        name = \"" << EscapeTextGridText(tier.name) << "\"\n";
    os << "        xmin = 0\n";
    os << "        xmax = " << duration << "\n";
    os << "        intervals: size = " << tier.intervals.size() << "\n";
    for (size_t j = 0; j != tier.intervals.size(); ++j) {
      const auto &iv = tier.intervals[j];
      os << "        intervals [" << j + 1 << "]:\n";
      os << "            xmin = " << iv.start << "\n";
      os << "            xmax = " << iv.end << "\n";
      os << "            text = \"" << EscapeTextGridText(iv.text) << "\"\n";
    }
  }
  return os.str();
}

ForcedAligner::ForcedAligner(const ForcedAlignerConfig &config)
    : impl_(ForcedAlignerImpl::Create(config)) {}

template <typename Manager>
ForcedAligner::ForcedAligner(Manager *mgr, const ForcedAlignerConfig &config)
    : impl_(ForcedAlignerImpl::Create(mgr, config)) {}

#if __ANDROID_API__ >= 9
template ForcedAligner::ForcedAligner(AAssetManager *mgr,
                                      const ForcedAlignerConfig &config);
#endif

#if __OHOS__
template ForcedAligner::ForcedAligner(NativeResourceManager *mgr,
                                      const ForcedAlignerConfig &config);
#endif

ForcedAligner::~ForcedAligner() = default;

std::unique_ptr<OfflineStream> ForcedAligner::CreateStream() const {
  return impl_->CreateStream();
}

ForcedAlignmentResult ForcedAligner::Compute(const OfflineStream *stream,
                                             const std::string &text) const {
  return impl_->Compute(stream, text);
}

}  // namespace sherpa_onnx
