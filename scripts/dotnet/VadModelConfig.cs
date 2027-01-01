/// Copyright (c)  2024  Xiaomi Corporation (authors: Fangjun Kuang)

using System.Runtime.InteropServices;

namespace SherpaOnnx
{
    [StructLayout(LayoutKind.Sequential)]
    public struct VadModelConfig
    {
        public VadModelConfig()
        {
            SileroVad = new SileroVadModelConfig();
            SampleRate = 0;
            NumThreads = 1;
            Provider = "cpu";
            Debug = 0;
            TenVad = new TenVadModelConfig();
            FireRedVad = new FireRedVadModelConfig();
        }

        public SileroVadModelConfig SileroVad;

        // Retained for C struct layout compatibility; the loaded model sets
        // the VAD sample rate.
        public int SampleRate;

        public int NumThreads;

        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string Provider;

        public int Debug;

        public TenVadModelConfig TenVad;

        public FireRedVadModelConfig FireRedVad;
    }
}

