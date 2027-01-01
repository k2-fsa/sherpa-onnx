// SPDX-License-Identifier: Apache-2.0

using System;
using System.Runtime.InteropServices;

namespace SherpaOnnx
{
    /// <summary>
    /// Reusable translation request. Setting new source text clears the previous
    /// result but preserves options. Do not access or dispose during translation.
    /// </summary>
    public class OfflineTextStream : IDisposable
    {
        internal OfflineTextStream(OfflineMachineTranslation owner, IntPtr p)
        {
            _owner = owner;
            _handle = new HandleRef(this, p);
        }

        internal OfflineMachineTranslation Owner => _owner;

        public void SetSourceText(string text)
        {
            SherpaOnnxOfflineTextStreamSetSourceText(GetHandle(), TranslationUtf8.Encode(text));
        }

        /// <summary>
        /// Options are string-valued. VoxNexus recognizes source_language,
        /// target_language, max_source_tokens, max_new_tokens and split_text.
        /// </summary>
        public void SetOption(string key, string value)
        {
            SherpaOnnxOfflineTextStreamSetOption(GetHandle(),
                TranslationUtf8.Encode(key), TranslationUtf8.Encode(value));
        }

        public bool HasOption(string key)
        {
            return SherpaOnnxOfflineTextStreamHasOption(GetHandle(), TranslationUtf8.Encode(key)) != 0;
        }

        /// <summary>Returns the assigned option or an empty string when absent.</summary>
        public string GetOption(string key)
        {
            IntPtr p = SherpaOnnxOfflineTextStreamGetOption(GetHandle(), TranslationUtf8.Encode(key));
            string value = TranslationUtf8.Read(p);
            GC.KeepAlive(this);
            return value;
        }

        /// <summary>An independent managed copy of the last translation result.</summary>
        public OfflineTranslationResult Result
        {
            get
            {
                IntPtr p = SherpaOnnxOfflineMachineTranslationGetResult(GetHandle());
                if (p == IntPtr.Zero)
                {
                    throw new InvalidOperationException("Failed to get the translation result.");
                }
                try
                {
                    return new OfflineTranslationResult(p);
                }
                finally
                {
                    SherpaOnnxOfflineMachineTranslationDestroyResult(p);
                }
            }
        }

        /// <summary>Return the last result as an indented JSON string.</summary>
        public string GetResultAsJson()
        {
            IntPtr p = SherpaOnnxOfflineMachineTranslationGetResultAsJson(GetHandle());
            if (p == IntPtr.Zero)
            {
                throw new InvalidOperationException("Failed to get the translation result as JSON.");
            }
            try
            {
                return TranslationUtf8.Read(p);
            }
            finally
            {
                SherpaOnnxOfflineMachineTranslationFreeText(p);
            }
        }

        private HandleRef GetHandle()
        {
            if (_handle.Handle == IntPtr.Zero)
            {
                throw new ObjectDisposedException("OfflineTextStream");
            }
            if (_translating)
            {
                throw new InvalidOperationException("Cannot access a stream during translation.");
            }
            return _handle;
        }

        internal HandleRef BeginTranslation()
        {
            HandleRef handle = GetHandle();
            _translating = true;
            return handle;
        }

        internal void EndTranslation()
        {
            _translating = false;
        }

        public void Dispose()
        {
            if (_translating)
            {
                throw new InvalidOperationException("Cannot dispose a stream during translation.");
            }
            Cleanup();
            GC.SuppressFinalize(this);
        }

        ~OfflineTextStream()
        {
            Cleanup();
        }

        private void Cleanup()
        {
            if (_handle.Handle != IntPtr.Zero)
            {
                SherpaOnnxOfflineMachineTranslationDestroyStream(_handle.Handle);
                _handle = new HandleRef(this, IntPtr.Zero);
                _owner.ReleaseStream();
            }
        }

        private readonly OfflineMachineTranslation _owner;
        private HandleRef _handle;
        private bool _translating;

        [DllImport(Dll.Filename, CallingConvention = CallingConvention.Cdecl)]
        private static extern void SherpaOnnxOfflineMachineTranslationDestroyStream(IntPtr handle);

        [DllImport(Dll.Filename, CallingConvention = CallingConvention.Cdecl)]
        private static extern void SherpaOnnxOfflineTextStreamSetSourceText(
            HandleRef handle, [MarshalAs(UnmanagedType.LPArray, ArraySubType = UnmanagedType.I1)] byte[] text);

        [DllImport(Dll.Filename, CallingConvention = CallingConvention.Cdecl)]
        private static extern void SherpaOnnxOfflineTextStreamSetOption(
            HandleRef handle,
            [MarshalAs(UnmanagedType.LPArray, ArraySubType = UnmanagedType.I1)] byte[] key,
            [MarshalAs(UnmanagedType.LPArray, ArraySubType = UnmanagedType.I1)] byte[] value);

        [DllImport(Dll.Filename, CallingConvention = CallingConvention.Cdecl)]
        private static extern int SherpaOnnxOfflineTextStreamHasOption(
            HandleRef handle, [MarshalAs(UnmanagedType.LPArray, ArraySubType = UnmanagedType.I1)] byte[] key);

        [DllImport(Dll.Filename, CallingConvention = CallingConvention.Cdecl)]
        private static extern IntPtr SherpaOnnxOfflineTextStreamGetOption(
            HandleRef handle, [MarshalAs(UnmanagedType.LPArray, ArraySubType = UnmanagedType.I1)] byte[] key);

        [DllImport(Dll.Filename, CallingConvention = CallingConvention.Cdecl)]
        private static extern IntPtr SherpaOnnxOfflineMachineTranslationGetResult(HandleRef handle);

        [DllImport(Dll.Filename, CallingConvention = CallingConvention.Cdecl)]
        private static extern void SherpaOnnxOfflineMachineTranslationDestroyResult(IntPtr result);

        [DllImport(Dll.Filename, CallingConvention = CallingConvention.Cdecl)]
        private static extern IntPtr SherpaOnnxOfflineMachineTranslationGetResultAsJson(HandleRef handle);

        [DllImport(Dll.Filename, CallingConvention = CallingConvention.Cdecl)]
        private static extern void SherpaOnnxOfflineMachineTranslationFreeText(IntPtr text);
    }
}
