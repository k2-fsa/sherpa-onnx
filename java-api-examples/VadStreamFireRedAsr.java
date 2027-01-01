// Run ./run-vad-stream.sh with a Java binding that includes FireRed VAD.
import com.k2fsa.sherpa.onnx.*;

public class VadStreamFireRedAsr {
  public static void main(String[] args) {
    VadModelConfig config = VadModelConfig.builder()
        .setFireRedVadModelConfig(
            FireRedVadModelConfig.builder().setModel("./fire_red_vad.onnx").build())
        .setDebug(false)
        .build();
    VadStreamAsr.runBoth("fire-red", new Vad(config));
  }
}
