using System;
using NumSharp.Backends;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Xml;
using System.Xml.Linq;

namespace NumSharp
{
    public static partial class np
    {
        /// <summary>Writes help for an array, a managed API name, a delegate, a member, or a type.</summary>
        /// <param name="object">The array or symbol to describe. Null describes this method.</param>
        /// <param name="maxwidth">The preferred width for printed signatures.</param>
        /// <param name="output">The writer to use. Defaults to <see cref="Console.Out"/>.</param>
        /// <param name="toplevel">The search scope. Use <c>numpy</c> or <c>np</c>, optionally followed by a module path.</param>
        /// <remarks>Searches managed APIs and uses the installed NumSharp XML documentation when present.
        /// Delegate and type help uses .NET signatures and cannot inspect Python modules or docstrings.</remarks>
        public static void info(object @object = null, int maxwidth = 76, TextWriter output = null, string toplevel = "numpy")
        {
            TextWriter writer = output ?? Console.Out;
            switch (@object)
            {
                case null:
                    WriteInfoMember(typeof(np).GetMethod(nameof(info)), maxwidth, writer);
                    return;
                case NDArray array:
                    string className = array.ReprClassName == "array" ? "ndarray" : array.ReprClassName;
                    WriteArrayInfo(array, className, writer);
                    return;
                case NDMaskedArray masked:
                    WriteArrayInfo(masked._data, masked is NDMaskedRecords ? "MaskedRecords" : "MaskedArray", writer);
                    return;
                case string name:
                    WriteNamedInfo(name, maxwidth, writer, toplevel);
                    return;
                case Delegate function:
                    WriteInfoMember(function.Method, maxwidth, writer);
                    return;
                case Type type:
                    WriteInfoType(type, maxwidth, writer);
                    return;
                case MemberInfo member:
                    WriteInfoMember(member, maxwidth, writer);
                    return;
                case NDUFunc ufunc:
                    WriteNamedInfo(ufunc.__name__, maxwidth, writer, "numpy");
                    return;
                default:
                    WriteSummary(@object.GetType(), writer);
                    return;
            }
        }

        private static unsafe void WriteArrayInfo(NDArray array, string className, TextWriter writer)
        {
            ObjectDisposedException.ThrowIf(array.IsDisposed, array);
            UnmanagedStorage storage = array.Storage;
            Shape shape = storage.Shape;
            DType descriptor = storage.Descr;
            writer.WriteLine("class:  " + className);
            writer.Write("shape:  ");
            WriteInfoTuple(shape.dimensions, 1, writer);
            writer.Write("strides:  ");
            WriteInfoTuple(shape.strides, storage.StrideUnit, writer);
            writer.WriteLine(string.Create(CultureInfo.InvariantCulture, $"itemsize:  {descriptor.itemsize}"));
            writer.WriteLine($"aligned:  {(shape.Flags & ArrayFlags.ALIGNED) != 0 && storage.IsDataAligned}");
            writer.WriteLine($"contiguous:  {shape.IsContiguous}");
            writer.WriteLine($"fortran:  {shape.IsFContiguous}");
            writer.WriteLine(string.Create(CultureInfo.InvariantCulture, $"data pointer: 0x{(nuint)storage.DataAddress:x}"));
            string byteOrder = descriptor.byteorder switch
            {
                '>' => "big", '<' => "little", _ => BitConverter.IsLittleEndian ? "little" : "big",
            };
            writer.WriteLine("byteorder:  " + byteOrder);
            writer.WriteLine($"byteswap:  {descriptor.byteorder == (BitConverter.IsLittleEndian ? '>' : '<')}");
            writer.WriteLine("type: " + descriptor);
            GC.KeepAlive(array);
        }

        private static void WriteInfoTuple(ReadOnlySpan<long> values, int unit, TextWriter writer)
        {
            writer.Write('(');
            for (int i = 0; i < values.Length; i++)
            {
                if (i != 0)
                    writer.Write(", ");
                writer.Write((values[i] * unit).ToString(CultureInfo.InvariantCulture));
            }
            if (values.Length == 1)
                writer.Write(',');
            writer.WriteLine(')');
        }

        private static void WriteNamedInfo(string name, int width, TextWriter writer, string toplevel)
        {
            string symbol = NormalizeInfoName(name);
            string root = NormalizeInfoName(toplevel ?? "numpy");
            int dot = symbol.LastIndexOf('.');
            bool qualified = dot >= 0;
            if (qualified)
            {
                string module = symbol[..dot];
                root = s_infoModules.Value.ContainsKey(module) ? module : $"{root}.{module}";
                symbol = symbol[(dot + 1)..];
            }
            int references = 0;
            foreach ((string module, Type owner) in s_infoModules.Value)
            {
                if (module != root && (qualified || !module.StartsWith(root + ".", StringComparison.Ordinal)))
                    continue;
                MemberInfo[] candidates = owner.GetMember(symbol, BindingFlags.Public | BindingFlags.Static
                    | BindingFlags.Instance | BindingFlags.DeclaredOnly);
                if (candidates.Length == 0)
                    continue;
                writer.WriteLine($"     *** Found in {module} ***");
                foreach (MemberInfo candidate in candidates)
                {
                    if (candidate is Type type)
                        WriteInfoType(type, width, writer);
                    else
                        WriteInfoMember(candidate, width, writer);
                }
                if (width > 0)
                    writer.WriteLine(new string('-', width));
                references++;
            }
            if (references == 0 && root == "numpy" &&
                typeof(np).Assembly.GetType($"NumSharp.{symbol}") is { IsPublic: true } exportedType)
            {
                writer.WriteLine("     *** Found in numpy ***");
                WriteInfoType(exportedType, width, writer);
                if (width > 0)
                    writer.WriteLine(new string('-', width));
                references++;
            }
            if (references == 0)
                writer.WriteLine($"Help for {name} not found.");
            else
                writer.WriteLine(string.Create(CultureInfo.InvariantCulture, $"\n     *** Total of {references} references found. ***"));
        }

        private static string NormalizeInfoName(string name)
        {
            if (name == "np")
                return "numpy";
            return name.StartsWith("np.", StringComparison.Ordinal) ? "numpy" + name[2..] : name;
        }

        private static readonly Lazy<SortedDictionary<string, Type>> s_infoModules =
            new(() =>
            {
                SortedDictionary<string, Type> modules = new(StringComparer.Ordinal);
                IndexInfoModules(typeof(np), "numpy", modules);
                return modules;
            });

        private static void IndexInfoModules(Type owner, string path, SortedDictionary<string, Type> modules)
        {
            modules.Add(path, owner);
            foreach (Type nested in owner.GetNestedTypes(BindingFlags.Public))
                if (nested.IsAbstract && nested.IsSealed)
                    IndexInfoModules(nested, $"{path}.{nested.Name}", modules);
            foreach (PropertyInfo property in owner.GetProperties(BindingFlags.Public | BindingFlags.Static | BindingFlags.Instance | BindingFlags.DeclaredOnly))
            {
                Type type = property.PropertyType;
                if (type.Assembly == typeof(np).Assembly && (type.Name.EndsWith("Module", StringComparison.Ordinal) || type == typeof(NumPyRandom)))
                    IndexInfoModules(type, $"{path}.{property.Name}", modules);
            }
        }

        private static void WriteInfoType(Type type, int width, TextWriter writer)
        {
            ConstructorInfo[] constructors = type.GetConstructors();
            if (constructors.Length == 0)
                writer.WriteLine(" " + type.Name);
            else
                foreach (ConstructorInfo constructor in constructors)
                    WriteInfoSignature(type.Name, constructor.GetParameters(), width, writer);
            WriteSummary(type, writer);
            string[] methods = type.GetMethods(BindingFlags.Public | BindingFlags.Instance | BindingFlags.Static | BindingFlags.DeclaredOnly)
                .Where(method => !method.IsSpecialName && !method.Name.StartsWith('_'))
                .Select(method => method.Name).Distinct(StringComparer.Ordinal).Order(StringComparer.Ordinal).ToArray();
            if (methods.Length != 0)
                writer.WriteLine("\nMethods:\n  " + string.Join(", ", methods));
        }

        private static void WriteInfoMember(MemberInfo member, int width, TextWriter writer)
        {
            if (member is MethodBase method)
                WriteInfoSignature(method.Name, method.GetParameters(), width, writer);
            else
                writer.WriteLine(" " + member.Name);
            WriteSummary(member, writer);
        }

        private static void WriteInfoSignature(string name, ParameterInfo[] parameters, int width, TextWriter writer)
        {
            writer.Write($" {name}(");
            int column = name.Length + 2;
            for (int i = 0; i < parameters.Length; i++)
            {
                ParameterInfo parameter = parameters[i];
                string argument = $"{parameter.ParameterType.Name} {parameter.Name}";
                if (parameter.IsOptional)
                    argument += " = " + (parameter.DefaultValue is null ? "null" : Convert.ToString(parameter.DefaultValue, CultureInfo.InvariantCulture));
                if (i != 0)
                {
                    writer.Write(',');
                    if (column + argument.Length + 2 > width)
                    {
                        writer.WriteLine();
                        writer.Write(new string(' ', name.Length + 2));
                        column = name.Length + 2;
                    }
                    else
                    {
                        writer.Write(' ');
                        column += 2;
                    }
                }
                writer.Write(argument);
                column += argument.Length;
            }
            writer.WriteLine(')');
        }

        private static readonly ConcurrentDictionary<string, string> s_infoSummaries = new(StringComparer.Ordinal);

        private static string ReadInfoSummary(string key)
        {
            string location = typeof(np).Assembly.Location;
            if (location.Length == 0)
                return string.Empty;
            try
            {
                using XmlReader document = XmlReader.Create(Path.ChangeExtension(location, ".xml"));
                while (document.ReadToFollowing("member"))
                {
                    string identifier = document.GetAttribute("name");
                    if (identifier is null || !identifier.StartsWith(key, StringComparison.Ordinal) ||
                        (identifier.Length != key.Length && identifier[key.Length] != '('))
                        continue;
                    using XmlReader member = document.ReadSubtree();
                    if (member.ReadToFollowing("summary") && XNode.ReadFrom(member) is XElement summary)
                        return summary.Value.Trim();
                }
            }
            catch (Exception error) when (error is IOException or UnauthorizedAccessException or XmlException)
            {
                // The signatures still describe the API when the optional documentation file is unavailable.
            }
            return string.Empty;
        }

        private static void WriteSummary(MemberInfo member, TextWriter writer)
        {
            string kind = member switch { Type => "T", MethodBase => "M", PropertyInfo => "P", FieldInfo => "F", _ => null };
            if (kind is null || member.Module.Assembly != typeof(np).Assembly)
                return;
            string name = member is Type type ? type.FullName : $"{member.DeclaringType?.FullName}.{member.Name}";
            string summary = s_infoSummaries.GetOrAdd($"{kind}:{name?.Replace('+', '.')}", ReadInfoSummary);
            if (summary.Length != 0)
                writer.WriteLine(summary);
        }
    }
}
