namespace Minmini.Tokenizer;

/// <summary>
/// The byte-level alphabet: each of the 256 byte values is shown as one printable character, so byte sequences can
/// be stored as token text. Printable Latin-1 bytes stand for themselves; the other 68 map to U+0100 upward, in
/// byte order.
/// </summary>
internal static class ByteLevel
{
    private static readonly char[] s_byteToChar = BuildByteToChar();
    private static readonly Dictionary<char, byte> s_charToByte = BuildCharToByte();

    public static char ToChar(byte value) => s_byteToChar[value];

    public static bool TryToByte(char c, out byte value) => s_charToByte.TryGetValue(c, out value);

    private static char[] BuildByteToChar()
    {
        char[] map = new char[256];
        int next = 256;
        for (int b = 0; b < 256; b++)
        {
            bool printable = b is (>= '!' and <= '~') or (>= 0xA1 and <= 0xAC) or (>= 0xAE and <= 0xFF);
            map[b] = printable ? (char)b : (char)next++;
        }

        return map;
    }

    private static Dictionary<char, byte> BuildCharToByte()
    {
        var map = new Dictionary<char, byte>(256);
        for (int b = 0; b < 256; b++)
        {
            map.Add(s_byteToChar[b], (byte)b);
        }

        return map;
    }
}
