// SPDX-License-Identifier: Apache-2.0

using System;
using System.Runtime.InteropServices;

namespace SherpaOnnx
{
    /// <summary>
    /// Owned managed snapshot; remains valid after stream reuse or disposal.
    /// Check Complete, Cancelled, Error, and chunk finish reasons before use.
    /// </summary>
    public class OfflineTranslationResult
    {
        internal OfflineTranslationResult(IntPtr handle)
        {
            Impl impl = (Impl)Marshal.PtrToStructure(handle, typeof(Impl));
            Text = TranslationUtf8.Read(impl.Text);
            SourceLanguage = TranslationUtf8.Read(impl.SourceLanguage);
            TargetLanguage = TranslationUtf8.Read(impl.TargetLanguage);
            Chunks = OfflineTranslationChunkResult.FromArray(impl.Chunks, impl.NumChunks);
            InputTokens = impl.InputTokens;
            GeneratedTokens = impl.GeneratedTokens;
            Complete = impl.Complete != 0;
            Cancelled = impl.Cancelled != 0;
            Error = TranslationUtf8.Read(impl.Error);
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct Impl
        {
            public IntPtr Text;
            public IntPtr SourceLanguage;
            public IntPtr TargetLanguage;
            public IntPtr Chunks;
            public int NumChunks;
            public long InputTokens;
            public long GeneratedTokens;
            public int Complete;
            public int Cancelled;
            public IntPtr Error;
        }

        /// <summary>Combined translated text in source order.</summary>
        public string Text { get; private set; }

        /// <summary>Resolved source language tag.</summary>
        public string SourceLanguage { get; private set; }

        /// <summary>Resolved target language tag.</summary>
        public string TargetLanguage { get; private set; }

        /// <summary>Decoded chunks, including chunks that hit the output token limit.</summary>
        public OfflineTranslationChunkResult[] Chunks { get; private set; }

        /// <summary>Sum of input tokens across chunks, including prompt and special tokens.</summary>
        public long InputTokens { get; private set; }

        /// <summary>Sum of generated decoder tokens, including generated EOS tokens.</summary>
        public long GeneratedTokens { get; private set; }

        /// <summary>True when the full source was translated with EOS for every chunk.</summary>
        public bool Complete { get; private set; }

        /// <summary>True when a callback stopped translation before completion.</summary>
        public bool Cancelled { get; private set; }

        /// <summary>Error description, or an empty string when none was reported.</summary>
        public string Error { get; private set; }
    }
}
