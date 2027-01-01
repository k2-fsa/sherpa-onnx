// SPDX-License-Identifier: Apache-2.0

using System.Runtime.InteropServices;

namespace SherpaOnnx
{
    [StructLayout(LayoutKind.Sequential)]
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
        [MarshalAs(OfflineMachineTranslationConfig.StringMarshalling)]
        public string Provider;

        /// <summary>Nonzero enables model diagnostics.</summary>
        public int Debug;
    }
}
