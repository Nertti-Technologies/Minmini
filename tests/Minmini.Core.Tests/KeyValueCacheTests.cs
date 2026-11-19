using Xunit;

namespace Minmini.Core.Tests;

public sealed class KeyValueCacheTests
{
    private static float[] Values(int position, int width, float offset = 0) => [.. Enumerable.Range(0, width).Select(i => (position * 10) + i + offset)];

    private static void Append(KeyValueCache cache, int position)
    {
        cache.Reserve();
        for (int b = 0; b < 2; b++)
        {
            cache.Write(b, Values(position, cache.Width, b), Values(position, cache.Width, 100 + b));
        }

        cache.Commit();
    }

    [Fact]
    public void Growth_keeps_every_position()
    {
        var cache = new KeyValueCache(blockCount: 2, width: 3, maxLength: 20, initialCapacity: 1);
        for (int p = 0; p < 20; p++)
        {
            Append(cache, p);
        }

        Assert.Equal(20, cache.Capacity);
        cache.Rewind(19);
        cache.Reserve();
        ReadOnlySpan<Half> keys = cache.Keys(1);
        for (int p = 0; p < 19; p++)
        {
            Assert.Equal(Values(p, 3, 1).Select(v => (Half)v), keys.Slice(p * 3, 3).ToArray());
        }

        Assert.Equal(Values(18, 3, 101).Select(v => (Half)v), cache.Values(1).Slice(18 * 3, 3).ToArray());
    }

    [Fact]
    public void Capacity_doubles_and_stops_at_the_maximum()
    {
        var cache = new KeyValueCache(blockCount: 2, width: 4, maxLength: 5, initialCapacity: 2);
        int[] capacities = [.. Enumerable.Range(0, 5).Select(p => { Append(cache, p); return cache.Capacity; })];
        Assert.Equal([2, 2, 4, 4, 5], capacities);
        Assert.Equal(2L * 2 * 5 * 4 * 2, cache.AllocatedBytes);
        Assert.Throws<InvalidOperationException>(cache.Reserve);
    }

    [Fact]
    public void An_uncommitted_position_is_not_counted()
    {
        var cache = new KeyValueCache(blockCount: 2, width: 2, maxLength: 4);
        Append(cache, 0);
        cache.Reserve();
        cache.Write(0, [9f, 9f], [9f, 9f]);
        Assert.Equal(1, cache.Length);
        Append(cache, 1);
        Assert.Equal(Values(1, 2).Select(v => (Half)v), cache.Keys(0).Slice(2, 2).ToArray());
    }

    [Fact]
    public void Rewind_rejects_lengths_outside_the_committed_range()
    {
        var cache = new KeyValueCache(blockCount: 2, width: 2, maxLength: 4);
        Append(cache, 0);
        Assert.Throws<ArgumentOutOfRangeException>(() => cache.Rewind(2));
        Assert.Throws<ArgumentOutOfRangeException>(() => cache.Rewind(-1));
        cache.Rewind(0);
        Assert.Equal(0, cache.Length);
    }

    [Fact]
    public void Write_checks_width_and_reservation()
    {
        var cache = new KeyValueCache(blockCount: 1, width: 2, maxLength: 1, initialCapacity: 1);
        Assert.Throws<ArgumentException>(() => cache.Write(0, [1f], [1f, 2f]));
        cache.Reserve();
        cache.Write(0, [1f, 2f], [3f, 4f]);
        cache.Commit();
        Assert.Throws<InvalidOperationException>(() => cache.Write(0, [1f, 2f], [3f, 4f]));
    }

    [Fact]
    public void Commit_needs_a_reservation_and_reads_cover_only_held_positions()
    {
        var cache = new KeyValueCache(blockCount: 2, width: 2, maxLength: 4);
        Assert.Throws<InvalidOperationException>(() => cache.Commit());
        Assert.Equal(0, cache.Keys(0).Length);
        Append(cache, 0);
        Assert.Throws<InvalidOperationException>(() => cache.Commit());
        Assert.Equal(1, cache.Length);
        Assert.Equal(2, cache.Values(1).Length);
        cache.Reserve();
        Assert.Equal(4, cache.Keys(1).Length);
    }

    [Fact]
    public void Rewind_cancels_a_reservation()
    {
        var cache = new KeyValueCache(blockCount: 2, width: 2, maxLength: 4);
        Append(cache, 0);
        cache.Reserve();
        cache.Rewind(0);
        Assert.Throws<InvalidOperationException>(() => cache.Write(0, [1f, 2f], [3f, 4f]));
        Assert.Throws<InvalidOperationException>(() => cache.Commit());
        Assert.Equal(0, cache.Length);
    }

    [Fact]
    public void Size_beyond_one_array_is_rejected() =>
        Assert.Throws<ArgumentOutOfRangeException>(() => new KeyValueCache(1, 1 << 20, 1 << 12));

    // Decision 52: a batch reserves several positions, writes each at its offset and commits them together.
    [Fact]
    public void A_batch_is_reserved_written_and_committed_together()
    {
        var cache = new KeyValueCache(blockCount: 1, width: 2, maxLength: 8, initialCapacity: 2);
        cache.Reserve(3);
        Assert.Equal(4, cache.Capacity);
        for (int t = 0; t < 3; t++)
        {
            cache.Write(0, t, [t, t], [-t, -t]);
        }

        Assert.Equal(0, cache.Length);
        Assert.Equal(3 * 2, cache.Keys(0).Length);
        Assert.Throws<ArgumentOutOfRangeException>(() => cache.Write(0, 3, [0, 0], [0, 0]));
        cache.Commit();
        Assert.Equal(3, cache.Length);
        Assert.Equal([(Half)0, (Half)0, (Half)1, (Half)1, (Half)2, (Half)2], cache.Keys(0).ToArray());

        // Grows as far as the batch needs, at most to the maximum; a batch past it is refused and changes nothing.
        cache.Reserve(5);
        Assert.Equal(8, cache.Capacity);
        cache.Rewind(3);
        Assert.Throws<InvalidOperationException>(() => cache.Reserve(6));
        Assert.Equal(3, cache.Length);
    }

    // Review note 5: a refused reservation drops any earlier one, so nothing stale can be committed.
    [Fact]
    public void A_refused_reservation_leaves_nothing_to_commit()
    {
        var cache = new KeyValueCache(blockCount: 1, width: 2, maxLength: 4);
        cache.Reserve(2);
        Assert.Throws<InvalidOperationException>(() => cache.Reserve(5));
        Assert.Throws<InvalidOperationException>(cache.Commit);
        Assert.Equal(0, cache.Length);
    }
}
