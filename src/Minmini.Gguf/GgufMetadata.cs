namespace Minmini.Gguf;

/// <summary>One metadata value. Scalars are boxed .NET values; arrays are typed .NET arrays.</summary>
/// <param name="Type">The stored type.</param>
/// <param name="ElementType">For arrays, the element type; otherwise null.</param>
/// <param name="Value">uint, int, float, bool, string, ... or an array of one of those.</param>
internal sealed record GgufValue(GgufValueType Type, GgufValueType? ElementType, object Value)
{
    public string TypeName => ElementType is { } element ? $"ARRAY of {Name(element)}" : Name(Type);

    public static string Name(GgufValueType type) => type switch
    {
        GgufValueType.UInt8 => "UINT8",
        GgufValueType.Int8 => "INT8",
        GgufValueType.UInt16 => "UINT16",
        GgufValueType.Int16 => "INT16",
        GgufValueType.UInt32 => "UINT32",
        GgufValueType.Int32 => "INT32",
        GgufValueType.Float32 => "FLOAT32",
        GgufValueType.Bool => "BOOL",
        GgufValueType.String => "STRING",
        GgufValueType.Array => "ARRAY",
        GgufValueType.UInt64 => "UINT64",
        GgufValueType.Int64 => "INT64",
        GgufValueType.Float64 => "FLOAT64",
        _ => $"unknown type {(uint)type}",
    };
}

/// <summary>
/// The metadata of a GGUF file, keyed by name. Keys are unique and validated by the reader, so they are safe to
/// quote in error messages; values are never quoted, because they can be long or hold arbitrary text.
/// </summary>
internal sealed class GgufMetadata(IReadOnlyDictionary<string, GgufValue> values)
{
    public IReadOnlyDictionary<string, GgufValue> Values { get; } = values;

    public bool Contains(string key) => Values.ContainsKey(key);

    public uint GetUInt32(string key) => Get<uint>(key, GgufValueType.UInt32);

    public float GetFloat32(string key) => Get<float>(key, GgufValueType.Float32);

    public string GetString(string key) => Get<string>(key, GgufValueType.String);

    /// <summary>Returns the value if the key is present with the given type; throws MN1007 if it has another type.</summary>
    public bool TryGetUInt32(string key, out uint value)
    {
        if (!Values.ContainsKey(key))
        {
            value = 0;
            return false;
        }

        value = GetUInt32(key);
        return true;
    }

    /// <summary>Returns the string if the key is present; throws MN1007 if it has another type.</summary>
    public string? GetStringOrNull(string key) => Values.ContainsKey(key) ? GetString(key) : null;

    /// <summary>Returns the bool if the key is present; throws MN1007 if it has another type.</summary>
    public bool? GetBoolOrNull(string key) => Values.ContainsKey(key) ? Get<bool>(key, GgufValueType.Bool) : null;

    /// <summary>Returns the array of <paramref name="elementType"/>; throws MN1007 if missing or of another type.</summary>
    public T[] GetArray<T>(string key, GgufValueType elementType)
    {
        if (Values.TryGetValue(key, out GgufValue? value) && value.ElementType != elementType)
        {
            throw new ModelFileException(
                ModelFileErrorCodes.Metadata,
                $"metadata key '{key}' has type {value.TypeName}, expected ARRAY of {GgufValue.Name(elementType)}. " +
                "The file was written by an incompatible converter; convert it again.");
        }

        return Get<T[]>(key, GgufValueType.Array);
    }

    private T Get<T>(string key, GgufValueType expected)
    {
        if (!Values.TryGetValue(key, out GgufValue? value))
        {
            throw new ModelFileException(
                ModelFileErrorCodes.Metadata,
                $"metadata key '{key}' is missing. The file is not a complete model; download or convert it again.");
        }

        if (value.Type != expected || value.Value is not T typed)
        {
            throw new ModelFileException(
                ModelFileErrorCodes.Metadata,
                $"metadata key '{key}' has type {value.TypeName}, expected {GgufValue.Name(expected)}. " +
                "The file was written by an incompatible converter; convert it again.");
        }

        return typed;
    }
}
