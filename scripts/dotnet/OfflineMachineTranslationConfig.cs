// SPDX-License-Identifier: Apache-2.0

using System.Runtime.InteropServices;

namespace SherpaOnnx
{
    [StructLayout(LayoutKind.Sequential)]
    public struct OfflineMachineTranslationConfig
    {
        // Match the existing direct config layout. LPUTF8Str is unavailable
        // in .NET Standard 2.0 and older .NET Framework reference assemblies.
#if NETFRAMEWORK || NETSTANDARD2_0
        internal const UnmanagedType StringMarshalling = UnmanagedType.LPStr;
#else
        internal const UnmanagedType StringMarshalling = UnmanagedType.LPUTF8Str;
#endif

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
        [MarshalAs(OfflineMachineTranslationConfig.StringMarshalling)]
        public string SourceLanguage;

        /// <summary>Target language alias or tag; may be supplied as a stream option.</summary>
        [MarshalAs(OfflineMachineTranslationConfig.StringMarshalling)]
        public string TargetLanguage;

        /// <summary>Maximum source tokens per chunk; zero uses 64.</summary>
        public int MaxSourceTokens;

        /// <summary>Maximum generated tokens per chunk; zero uses 128.</summary>
        public int MaxNewTokens;

        /// <summary>Split long text by default (zero or positive); negative rejects oversized input.</summary>
        public int SplitText;
    }
}
