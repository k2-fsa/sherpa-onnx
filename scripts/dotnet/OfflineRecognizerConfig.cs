/// Copyright (c)  2024.5 by 东风破

using System.Runtime.InteropServices;

namespace SherpaOnnx
{
    [StructLayout(LayoutKind.Sequential)]
    public struct OfflineRecognizerConfig
    {
        public OfflineRecognizerConfig()
        {
            FeatConfig = new FeatureConfig();
            ModelConfig = new OfflineModelConfig();
            LmConfig = new OfflineLMConfig();

            DecodingMethod = "greedy_search";
            MaxActivePaths = 4;
            HotwordsFile = "";
            HotwordsScore = 1.5F;
            RuleFsts = "";
            RuleFars = "";
            BlankPenalty = 0.0F;
            Hr = new HomophoneReplacerConfig();
            CtcFstDecoderConfig = new OfflineCtcFstDecoderConfig();
        }
        public FeatureConfig FeatConfig;
        public OfflineModelConfig ModelConfig;
        public OfflineLMConfig LmConfig;

        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string DecodingMethod;

        public int MaxActivePaths;

        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string HotwordsFile;

        public float HotwordsScore;

        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string RuleFsts;

        [MarshalAs(NativeStringMarshalling.LPStr)]
        public string RuleFars;

        public float BlankPenalty;

        public HomophoneReplacerConfig Hr;

        public OfflineCtcFstDecoderConfig CtcFstDecoderConfig;
    }
}
