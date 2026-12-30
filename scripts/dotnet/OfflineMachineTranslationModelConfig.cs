// SPDX-License-Identifier: Apache-2.0

namespace SherpaOnnx
{
    public struct OfflineMachineTranslationModelConfig
    {
        public OfflineMachineTranslationModelConfig()
        {
            VoxNexus = new OfflineMachineTranslationVoxNexusModelConfig();
            NumThreads = 1;
            Provider = "cpu";
            Debug = 0;
        }

        /// <summary>VoxNexus model files.</summary>
        public OfflineMachineTranslationVoxNexusModelConfig VoxNexus;

        /// <summary>ONNX Runtime thread count. Zero uses the default of one.</summary>
        public int NumThreads;

        /// <summary>Execution provider, e.g. cpu.</summary>
        public string Provider;

        /// <summary>Nonzero enables model diagnostics.</summary>
        public int Debug;
    }
}
