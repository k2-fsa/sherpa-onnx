// SPDX-License-Identifier: Apache-2.0

using System;
using System.Runtime.InteropServices;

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

        internal NativeStruct ToNative(OfflineMachineTranslationConfig.NativeResources resources)
        {
            return new NativeStruct
            {
                VoxNexus = VoxNexus.ToNative(resources),
                NumThreads = NumThreads,
                Provider = resources.PinUtf8(Provider),
                Debug = Debug,
            };
        }

        [StructLayout(LayoutKind.Sequential)]
        internal struct NativeStruct
        {
            public OfflineMachineTranslationVoxNexusModelConfig.NativeStruct VoxNexus;
            public int NumThreads;
            public IntPtr Provider;
            public int Debug;
        }
    }
}
