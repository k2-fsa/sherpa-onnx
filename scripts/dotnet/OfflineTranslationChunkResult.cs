// SPDX-License-Identifier: Apache-2.0

using System;
using System.Runtime.InteropServices;

namespace SherpaOnnx
{
    /// <summary>A managed snapshot of one decoded chunk.</summary>
    public class OfflineTranslationChunkResult
    {
        internal OfflineTranslationChunkResult(IntPtr handle)
        {
            Impl impl = (Impl)Marshal.PtrToStructure(handle, typeof(Impl));
            SourceBegin = impl.SourceBegin;
            SourceEnd = impl.SourceEnd;
            SourceText = NativeUtf8.Read(impl.SourceText);
            Text = NativeUtf8.Read(impl.Text);
            TokenIds = new long[impl.NumTokenIds];
            if (TokenIds.Length > 0)
            {
                Marshal.Copy(impl.TokenIds, TokenIds, 0, TokenIds.Length);
            }
            InputTokens = impl.InputTokens;
            GeneratedTokens = impl.GeneratedTokens;
            FinishReason = NativeUtf8.Read(impl.FinishReason);
        }

        internal static OfflineTranslationChunkResult[] FromArray(IntPtr p, int n)
        {
            int size = Marshal.SizeOf(typeof(Impl));
            var result = new OfflineTranslationChunkResult[n];
            for (int i = 0; i < n; ++i)
            {
                result[i] = new OfflineTranslationChunkResult(
                    new IntPtr(p.ToInt64() + (long)i * size));
            }
            return result;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct Impl
        {
            public long SourceBegin;
            public long SourceEnd;
            public IntPtr SourceText;
            public IntPtr Text;
            public IntPtr TokenIds;
            public int NumTokenIds;
            public long InputTokens;
            public long GeneratedTokens;
            public IntPtr FinishReason;
        }

        /// <summary>Inclusive byte offset in the original UTF-8 source, not a C# character index.</summary>
        public long SourceBegin { get; private set; }

        /// <summary>Exclusive byte offset in the original UTF-8 source.</summary>
        public long SourceEnd { get; private set; }

        /// <summary>Source text belonging to this chunk.</summary>
        public string SourceText { get; private set; }

        /// <summary>Translated chunk text.</summary>
        public string Text { get; private set; }

        /// <summary>Decoder token IDs, including EOS when generated, excluding the decoder-start token.</summary>
        public long[] TokenIds { get; private set; }

        /// <summary>Encoder input token count, including prompt and special tokens.</summary>
        public long InputTokens { get; private set; }

        /// <summary>Generated decoder token count, including EOS when generated.</summary>
        public long GeneratedTokens { get; private set; }

        /// <summary>eos or max_new_tokens; the latter may indicate an incomplete translation.</summary>
        public string FinishReason { get; private set; }
    }

}
