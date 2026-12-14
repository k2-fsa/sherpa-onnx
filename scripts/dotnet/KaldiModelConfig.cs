/// Copyright (c)  2026  Xiaomi Corporation

using System.Runtime.InteropServices;

namespace SherpaOnnx
{
    [StructLayout(LayoutKind.Sequential)]
    public struct KaldiModelConfig
    {
        public KaldiModelConfig()
        {
            ModelDir = "";
        }

        /// Directory containing an exported Vosk ONNX model and its decoding graph.
        [MarshalAs(UnmanagedType.LPStr)]
        public string ModelDir;
    }
}
