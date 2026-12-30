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
        [MarshalAs(UnmanagedType.LPStr)]
        public string Encoder;

        /// <summary>Decoder ONNX graph from the same model package.</summary>
        [MarshalAs(UnmanagedType.LPStr)]
        public string Decoder;

        /// <summary>Matching tokenizer.json file.</summary>
        [MarshalAs(UnmanagedType.LPStr)]
        public string Tokenizer;
    }
}
