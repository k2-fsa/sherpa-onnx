/// Copyright (c)  2024  Xiaomi Corporation

using System.Runtime.InteropServices;

namespace SherpaOnnx
{
    [StructLayout(LayoutKind.Sequential)]
    public struct KeywordSpotterConfig
    {
        public KeywordSpotterConfig()
        {
            FeatConfig = new FeatureConfig();
            ModelConfig = new OnlineModelConfig();

            MaxActivePaths = 4;
            NumTrailingBlanks = 1;
            KeywordsScore = 1.0F;
            KeywordsThreshold = 0.25F;
            KeywordsFile = "";
            KeywordsBuf= "";
            KeywordsBufSize= 0;
        }
        public FeatureConfig FeatConfig;
        public OnlineModelConfig ModelConfig;

        public int MaxActivePaths;
        public int NumTrailingBlanks;
        public float KeywordsScore;
        public float KeywordsThreshold;

        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string KeywordsFile;

        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string KeywordsBuf;

        public int KeywordsBufSize;
    }
}
