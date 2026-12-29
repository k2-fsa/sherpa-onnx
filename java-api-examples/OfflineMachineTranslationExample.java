// Copyright 2026 Xiaomi Corporation

import com.k2fsa.sherpa.onnx.OfflineMachineTranslation;
import com.k2fsa.sherpa.onnx.OfflineMachineTranslationConfig;
import com.k2fsa.sherpa.onnx.OfflineMachineTranslationModelConfig;
import com.k2fsa.sherpa.onnx.OfflineMachineTranslationVoxNexusModelConfig;
import com.k2fsa.sherpa.onnx.OfflineTextStream;
import com.k2fsa.sherpa.onnx.OfflineTranslationCallback;
import com.k2fsa.sherpa.onnx.OfflineTranslationChunkResult;
import com.k2fsa.sherpa.onnx.OfflineTranslationResult;

public class OfflineMachineTranslationExample {
  public static void main(String[] args) {
    String modelDir = "./sherpa-onnx-voxnexus-mt-0.6b-int4";
    OfflineMachineTranslationVoxNexusModelConfig voxNexus =
        OfflineMachineTranslationVoxNexusModelConfig.builder()
            .setEncoder(modelDir + "/encoder.onnx")
            .setDecoder(modelDir + "/decoder.onnx")
            .setTokenizer(modelDir + "/tokenizer.json")
            .build();
    OfflineMachineTranslationModelConfig model =
        OfflineMachineTranslationModelConfig.builder().setVoxnexus(voxNexus).build();
    OfflineMachineTranslationConfig config =
        OfflineMachineTranslationConfig.builder()
            .setModel(model)
            .setSourceLanguage("en")
            .setTargetLanguage("zh")
            .build();

    OfflineMachineTranslation translator = new OfflineMachineTranslation(config);
    OfflineTextStream stream = translator.createStream();

    try {
      String sourceText =
          "Most of us take life for granted. We know that one day we must die, but "
              + "usually we picture that day as far in the future. When we are in buoyant "
              + "health, death is all but unimaginable. We seldom think of it. The days "
              + "stretch out in an endless vista. So we go about our petty tasks, hardly "
              + "aware of our listless attitude toward life.";
      stream.setSourceText(sourceText);

      // Callback forms include an anonymous class (shown below) or a lambda:
      // (chunk, progress) -> {
      //   System.out.printf("%3.0f%%: %s -> %s%n", progress * 100,
      //       chunk.getSourceText(), chunk.getText());
      //   return 1;  // Return 0 to stop before the next chunk.
      // }
      OfflineTranslationResult result =
          translator.translateStream(
              stream,
              new OfflineTranslationCallback() {
                @Override
                public int onChunk(OfflineTranslationChunkResult chunk, float progress) {
                  System.out.printf(
                      "%3.0f%%: %s -> %s%n",
                      progress * 100, chunk.getSourceText(), chunk.getText());
                  // Return 0 to stop before the next chunk; return nonzero to continue.
                  return 1;
                }
              });

      if (!result.isComplete() || result.getChunks().isEmpty()) {
        throw new IllegalStateException("Translation did not complete: " + result.getError());
      }
    } finally {
      stream.release();
      translator.release();
    }
  }
}
