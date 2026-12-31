// SPDX-License-Identifier: Apache-2.0

using System;
using System.Runtime.InteropServices;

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

        internal NativeStruct ToNative(OfflineMachineTranslationConfig.NativeResources resources)
        {
            return new NativeStruct
            {
                Encoder = resources.PinUtf8(Encoder),
                Decoder = resources.PinUtf8(Decoder),
                Tokenizer = resources.PinUtf8(Tokenizer),
            };
        }

        [StructLayout(LayoutKind.Sequential)]
        internal struct NativeStruct
        {
            public IntPtr Encoder;
            public IntPtr Decoder;
            public IntPtr Tokenizer;
        }
    }
}
