// SPDX-License-Identifier: Apache-2.0

using System.Runtime.InteropServices;

namespace SherpaOnnx
{
    [StructLayout(LayoutKind.Sequential)]
    public struct OfflineMachineTranslationVoxNexusModelConfig
    {
        public OfflineMachineTranslationVoxNexusModelConfig()
        {
            Encoder = "";
            Decoder = "";
            Tokenizer = "";
        }

        /// <summary>Encoder ONNX graph; keep the corresponding external weights adjacent.</summary>
        [MarshalAs(OfflineMachineTranslationConfig.StringMarshalling)]
        public string Encoder;

        /// <summary>Decoder ONNX graph from the same model package.</summary>
        [MarshalAs(OfflineMachineTranslationConfig.StringMarshalling)]
        public string Decoder;

        /// <summary>Matching tokenizer.json file.</summary>
        [MarshalAs(OfflineMachineTranslationConfig.StringMarshalling)]
        public string Tokenizer;
    }
}
