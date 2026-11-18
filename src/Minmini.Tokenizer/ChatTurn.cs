namespace Minmini;

// In the root namespace with the rest of what a caller of TernaryModel.GenerateAsync needs (decision 40).
/// <summary>Who wrote a chat message.</summary>
public enum ChatTurnRole
{
    /// <summary>Instructions that frame the conversation.</summary>
    System,

    /// <summary>The person using the model.</summary>
    User,

    /// <summary>The model.</summary>
    Assistant,
}

/// <summary>One message of a conversation.</summary>
/// <param name="Role">Who wrote it.</param>
/// <param name="Content">Its text, which is always encoded as plain text.</param>
public sealed record ChatTurn(ChatTurnRole Role, string Content)
{
    /// <summary>Names the role and the length only, so logging a turn never logs what was said.</summary>
    public override string ToString() => $"ChatTurn {{ Role = {Role}, Content = ({Content?.Length ?? 0} characters) }}";
}
