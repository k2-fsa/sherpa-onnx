// SPDX-License-Identifier: Apache-2.0

using System;
using System.Reflection;
using System.Runtime.InteropServices;

namespace SherpaOnnx
{
    // Selects the string encoding used by native config structs. The C API
    // expects UTF-8, but older reference assemblies do not define LPUTF8Str.
    // Those target frameworks retain LPStr and are guarded against non-ASCII
    // strings on Windows by CheckConfigString.
    internal static class NativeStringMarshalling
    {
        // LPStr is the selector name; newer targets marshal these fields as UTF-8.
#if NETFRAMEWORK || NETSTANDARD2_0
        internal const UnmanagedType LPStr = UnmanagedType.LPStr;
#else
        internal const UnmanagedType LPStr = UnmanagedType.LPUTF8Str;
#endif

        // Configs contain nested structs, so walk their fields recursively at
        // the P/Invoke boundary instead of maintaining a second list of every
        // path and option string in each wrapper.
        internal static void CheckConfigStrings(object config)
        {
            CheckConfigStrings(config, config.GetType());
        }

        private static void CheckConfigStrings(object config, Type type)
        {
            if (config == null)
            {
                return;
            }

            foreach (FieldInfo field in type.GetFields(
                BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic))
            {
                if (field.FieldType == typeof(string))
                {
                    CheckConfigString((string)field.GetValue(config));
                }
                else if (field.FieldType.IsValueType && !field.FieldType.IsPrimitive &&
                    !field.FieldType.IsEnum)
                {
                    CheckConfigStrings(field.GetValue(config), field.FieldType);
                }
            }
        }

        internal static void CheckConfigString(string value)
        {
            if (value == null)
            {
                return;
            }

            if (value.IndexOf('\0') >= 0)
            {
                throw new ArgumentException("Config strings cannot contain a NUL character.");
            }
#if NETFRAMEWORK || NETSTANDARD2_0
            // Avoid silently supplying Windows ANSI bytes to the UTF-8 C API.
            if (Environment.OSVersion.Platform == PlatformID.Win32NT)
            {
                foreach (char c in value)
                {
                    if (c > 127)
                    {
                        throw new ArgumentException(
                            "Use ASCII-only config strings with this compatibility build on Windows.");
                    }
                }
            }
#endif
        }
    }
}
