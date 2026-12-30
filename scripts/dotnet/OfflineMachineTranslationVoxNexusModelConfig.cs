// SPDX-License-Identifier: Apache-2.0

namespace SherpaOnnx
{
    public struct OfflineMachineTranslationVoxNexusModelConfig
    {
        public OfflineMachineTranslationVoxNexusModelConfig()
        {
            Encoder = "";
            Decoder = "";
            Tokenizer = "";
        }

        /// <summary>Encoder ONNX graph; keep the corresponding external weights adjacent.</summary>
        public string Encoder;

        /// <summary>Decoder ONNX graph from the same model package.</summary>
        public string Decoder;

        /// <summary>Matching tokenizer.json file.</summary>
        public string Tokenizer;
    }
}
