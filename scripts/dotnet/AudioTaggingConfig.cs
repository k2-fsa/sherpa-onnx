/// Copyright (c)  2025  Xiaomi Corporation (authors: Fangjun Kuang)

using System.Runtime.InteropServices;

namespace SherpaOnnx
{
    [StructLayout(LayoutKind.Sequential)]
    public struct AudioTaggingConfig
    {
        public AudioTaggingConfig()
        {
            Model = new AudioTaggingModelConfig();

            Labels = "";
            TopK = 5;
        }

        public AudioTaggingModelConfig Model;

        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string Labels;

        public int TopK;
    }
}
