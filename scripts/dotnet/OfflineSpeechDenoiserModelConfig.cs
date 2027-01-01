/// Copyright (c)  2025  Xiaomi Corporation (authors: Fangjun Kuang)

using System.Runtime.InteropServices;

namespace SherpaOnnx
{
    [StructLayout(LayoutKind.Sequential)]
    public struct OfflineSpeechDenoiserModelConfig
    {
        public OfflineSpeechDenoiserModelConfig()
        {
            Gtcrn = new OfflineSpeechDenoiserGtcrnModelConfig();
            Dpdfnet = new OfflineSpeechDenoiserDpdfNetModelConfig();
            Voxlock = new OfflineSpeechDenoiserVoxLockModelConfig();
            NumThreads = 1;
            Debug = 0;
            Provider = "cpu";
        }

        public OfflineSpeechDenoiserGtcrnModelConfig Gtcrn;

        public int NumThreads;

        public int Debug;

        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string Provider;

        public OfflineSpeechDenoiserDpdfNetModelConfig Dpdfnet;

        public OfflineSpeechDenoiserVoxLockModelConfig Voxlock;
    }
}
