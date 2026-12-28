using System;

namespace NumSharp
{
    /// <summary>Defines one field of a structured dtype.</summary>
    public readonly struct DTypeField
    {
        /// <summary>A field's name, descriptor, optional byte offset and optional alternative title.</summary>
        public DTypeField(string name, DType dtype, int? offset = null, string title = null)
        {
            Name = name ?? throw new ArgumentNullException(nameof(name));
            DType = dtype ?? throw new ArgumentNullException(nameof(dtype));
            Offset = offset;
            Title = title;
        }

        public string Name { get; }
        public DType DType { get; }
        public int? Offset { get; }
        public string Title { get; }
    }
}
