// SPDX-License-Identifier: Apache-2.0

using System;
using System.Runtime.InteropServices;
using System.Text;

namespace SherpaOnnx
{
    // Shared conversion for null-terminated UTF-8 strings at the C API
    // boundary. The manual reader keeps .NET Framework and .NET Standard 2.0
    // support; newer runtimes use the built-in UTF-8 decoder.
    internal static class NativeUtf8
    {
        internal static void Validate(string text)
        {
            if (text == null)
            {
                throw new ArgumentNullException("text");
            }
            if (text.IndexOf('\0') >= 0)
            {
                throw new ArgumentException("Text cannot contain a NUL character.", "text");
            }
        }

        internal static byte[] Encode(string text)
        {
            Validate(text);
            byte[] bytes = Encoding.UTF8.GetBytes(text);
            byte[] result = new byte[bytes.Length + 1];
            Array.Copy(bytes, result, bytes.Length);
            return result;
        }

        internal static string Read(IntPtr p)
        {
            if (p == IntPtr.Zero)
            {
                return "";
            }
#if NET6_0_OR_GREATER
            return Marshal.PtrToStringUTF8(p) ?? "";
#else
            int length = 0;
            unsafe
            {
                byte* current = (byte*)p;
                while (*current != 0)
                {
                    ++current;
                    ++length;
                }
            }

            byte[] bytes = new byte[length];
            Marshal.Copy(p, bytes, 0, length);
            return Encoding.UTF8.GetString(bytes);
#endif
        }

        // Read a C array of const char* and return independent managed strings.
        internal static string[] ReadArray(IntPtr p, int count)
        {
            if (count < 0)
            {
                throw new ArgumentOutOfRangeException("count");
            }
            if (count == 0)
            {
                return new string[0];
            }
            if (p == IntPtr.Zero)
            {
                throw new ArgumentException("Native string array is null when count is nonzero.", "p");
            }

            IntPtr[] pointers = new IntPtr[count];
            Marshal.Copy(p, pointers, 0, count);
            string[] result = new string[count];
            for (int i = 0; i < count; ++i)
            {
                result[i] = Read(pointers[i]);
            }
            return result;
        }

        // Allocate UTF-8 C string storage for APIs that require char**.
        internal static IntPtr Alloc(string text)
        {
            byte[] bytes = Encode(text);
            IntPtr p = Marshal.AllocHGlobal(bytes.Length);
            try
            {
                Marshal.Copy(bytes, 0, p, bytes.Length);
                return p;
            }
            catch
            {
                Marshal.FreeHGlobal(p);
                throw;
            }
        }
    }
}
