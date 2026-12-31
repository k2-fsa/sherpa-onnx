// SPDX-License-Identifier: Apache-2.0

using System;
using System.Runtime.InteropServices;

namespace SherpaOnnx
{
    public struct OfflineMachineTranslationConfig
    {
        public OfflineMachineTranslationConfig()
        {
            Model = new OfflineMachineTranslationModelConfig();
            SourceLanguage = "";
            TargetLanguage = "";
            MaxSourceTokens = 64;
            MaxNewTokens = 128;
            SplitText = 1;
        }

        /// <summary>Model files and runtime settings.</summary>
        public OfflineMachineTranslationModelConfig Model;

        /// <summary>Source language alias or tag; may be supplied as a stream option.</summary>
        public string SourceLanguage;

        /// <summary>Target language alias or tag; may be supplied as a stream option.</summary>
        public string TargetLanguage;

        /// <summary>Maximum source tokens per chunk; zero uses 64.</summary>
        public int MaxSourceTokens;

        /// <summary>Maximum generated tokens per chunk; zero uses 128.</summary>
        public int MaxNewTokens;

        /// <summary>Split long text by default (zero or positive); negative rejects oversized input.</summary>
        public int SplitText;

        internal NativeStruct ToNative(NativeResources resources)
        {
            return new NativeStruct
            {
                Model = Model.ToNative(resources),
                SourceLanguage = resources.PinUtf8(SourceLanguage),
                TargetLanguage = resources.PinUtf8(TargetLanguage),
                MaxSourceTokens = MaxSourceTokens,
                MaxNewTokens = MaxNewTokens,
                SplitText = SplitText,
            };
        }

        [StructLayout(LayoutKind.Sequential)]
        internal struct NativeStruct
        {
            public OfflineMachineTranslationModelConfig.NativeStruct Model;
            public IntPtr SourceLanguage;
            public IntPtr TargetLanguage;
            public int MaxSourceTokens;
            public int MaxNewTokens;
            public int SplitText;
        }

        // The native API copies config strings during construction. LPStr uses
        // the Windows ANSI code page, so pin UTF-8 C strings until it returns.
        internal sealed class NativeResources : IDisposable
        {
            private readonly GCHandle[] _handles = new GCHandle[6];
            private int _count;

            internal IntPtr PinUtf8(string value)
            {
                if (value == null)
                {
                    return IntPtr.Zero;
                }
                _handles[_count] = GCHandle.Alloc(TranslationUtf8.Encode(value), GCHandleType.Pinned);
                return _handles[_count++].AddrOfPinnedObject();
            }

            public void Dispose()
            {
                while (_count > 0)
                {
                    _handles[--_count].Free();
                }
            }
        }
    }
}
