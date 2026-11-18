using Microsoft.Extensions.AI;
using Microsoft.Extensions.DependencyInjection;
using Minmini.Extensions.AI;

namespace Minmini;

/// <summary>Uses a Minmini model through <c>Microsoft.Extensions.AI</c> (ADR-006).</summary>
public static class MinminiExtensions
{
    /// <summary>
    /// An <see cref="IChatClient"/> over this model. Messages must be text with the system, user or assistant role
    /// (MN4004); <see cref="ChatOptions"/> maps Temperature, TopP, TopK, Seed, MaxOutputTokens and Instructions, and any
    /// other option that is set is refused (MN4001), never ignored. The client does not own the model: dispose the
    /// model, not the client.
    /// </summary>
    public static IChatClient AsChatClient(this TernaryModel model)
    {
        ArgumentNullException.ThrowIfNull(model);
        return new MinminiChatClient(model);
    }

    /// <summary>
    /// Registers an already loaded model as a singleton <see cref="TernaryModel"/> and <see cref="IChatClient"/>. The
    /// container does not dispose a model it was given; the caller does.
    /// </summary>
    public static IServiceCollection AddMinmini(this IServiceCollection services, TernaryModel model)
    {
        ArgumentNullException.ThrowIfNull(services);
        ArgumentNullException.ThrowIfNull(model);
        services.AddSingleton(model);
        services.AddSingleton<IChatClient>(_ => new MinminiChatClient(model));
        return services;
    }

    /// <summary>
    /// Registers a singleton <see cref="IChatClient"/> that loads the model on its first request, downloading it if
    /// <paramref name="source"/> is a hub model that is not cached yet. Registration and resolution never block; load
    /// errors (MN1xxx, MN5xxx) surface on the request that waits for the load, and the next request tries again. The
    /// container disposes the client, which disposes the model.
    /// </summary>
    public static IServiceCollection AddMinmini(this IServiceCollection services, ModelSource source, ModelOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(services);
        ArgumentNullException.ThrowIfNull(source);
        services.AddSingleton<IChatClient>(_ => new LazyChatClient(source, options, (s, o, c) => TernaryModel.LoadAsync(s, o, c)));
        return services;
    }
}
