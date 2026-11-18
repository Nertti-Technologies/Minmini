namespace Minmini.Tokenizer;

/// <summary>Rules for splitting text into words before byte-pair encoding.</summary>
public enum PreTokenizer
{
    /// <summary>The LLaMA 3 rule, used by the official BitNet b1.58 2B model.</summary>
    Llama3,
}
