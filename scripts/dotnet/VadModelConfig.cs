/// Copyright (c)  2024  Xiaomi Corporation (authors: Fangjun Kuang)

using System.Runtime.InteropServices;

namespace SherpaOnnx
{
    [StructLayout(LayoutKind.Sequential)]
    public struct FireRedVadModelConfig
    {
        public FireRedVadModelConfig()
        {
            Model = "";
            Threshold = 0.5F;
            MinSilenceDuration = 0.25F;
            MinSpeechDuration = 0.25F;
            MaxSpeechDuration = 20.0F;
        }

        [MarshalAs(UnmanagedType.LPStr)]
        public string Model;

        public float Threshold;
        public float MinSilenceDuration;
        public float MinSpeechDuration;
        public float MaxSpeechDuration;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct NomoPvadModelConfig
    {
        public NomoPvadModelConfig()
        {
            Model = "";
            SpeakerEmbedding = System.IntPtr.Zero;
            SpeakerEmbeddingDim = 0;
            SpeakerEmbeddingFile = "";
            Threshold = 0.7F;
            MinSilenceDuration = 0.5F;
            MinSpeechDuration = 0.25F;
            MaxSpeechDuration = 20.0F;
            NegThreshold = -1.0F;
        }

        [MarshalAs(UnmanagedType.LPStr)]
        public string Model;

        // Keep the float array pinned until detector construction returns.
        // Leave this pointer null to load the embedding from a file.
        public System.IntPtr SpeakerEmbedding;
        public int SpeakerEmbeddingDim;

        [MarshalAs(UnmanagedType.LPStr)]
        public string SpeakerEmbeddingFile;

        public float Threshold;
        public float MinSilenceDuration;
        public float MinSpeechDuration;
        public float MaxSpeechDuration;
        public float NegThreshold;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct VadModelConfig
    {
        public VadModelConfig()
        {
            SileroVad = new SileroVadModelConfig();
            SampleRate = 16000;
            NumThreads = 1;
            Provider = "cpu";
            Debug = 0;
            TenVad = new TenVadModelConfig();
            FireRedVad = new FireRedVadModelConfig();
            NomoPvad = new NomoPvadModelConfig();
        }

        public SileroVadModelConfig SileroVad;

        public int SampleRate;

        public int NumThreads;

        [MarshalAs(UnmanagedType.LPStr)]
        public string Provider;

        public int Debug;

        public TenVadModelConfig TenVad;

        public FireRedVadModelConfig FireRedVad;

        public NomoPvadModelConfig NomoPvad;
    }
}

