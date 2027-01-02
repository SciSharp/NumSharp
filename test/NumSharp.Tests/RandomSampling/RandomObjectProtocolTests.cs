using System;
using System.Numerics;
using System.Threading.Tasks;

namespace NumSharp.Tests
{
    [TestClass]
    public sealed class RandomObjectProtocolTests
    {
        [TestMethod]
        public void BitGeneratorSnapshotArraysAreIndependentInBothDirections()
        {
            BitGenerator source = new Philox(27);
            BitGenerator control = new Philox(27);
            Assert.AreEqual(control.NextUInt32(), source.NextUInt32());
            (BitGeneratorState snapshot, ISeedSequence seedSequence) = source.__getstate__();
            BitGenerator restored = new Philox(91);
            restored.__setstate__((snapshot, seedSequence));

            Philox.State captured = (Philox.State)snapshot;
            captured.counter[0] = ulong.MaxValue;
            captured.key[0] = ulong.MaxValue;
            captured.buffer[1] = ulong.MaxValue;
            Assert.AreSame(seedSequence, restored.seed_seq);
            for (int i = 0; i < 8; i++)
            {
                uint expected = control.NextUInt32();
                Assert.AreEqual(expected, source.NextUInt32());
                Assert.AreEqual(expected, restored.NextUInt32());
            }
        }

        [TestMethod]
        public void ModernRestoreFollowsNumPyAssignmentOrderOnForeignState()
        {
            BitGenerator target = new PCG64(7);
            SeedSequence newSequence = new SeedSequence(13);
            Assert.ThrowsExactly<ValueError>(() => target.__setstate__((new MT19937(7).state, newSequence)));
            Assert.AreSame(newSequence, target.seed_seq);
            Assert.AreEqual(new PCG64(7).NextRaw(), target.NextRaw());
        }

        [TestMethod]
        public void RestoringSeedMaterialOwnsThePoolAndSpawnKey()
        {
            SeedSequence source = new SeedSequence(73, spawn_key: new long[] { 12 }, pool_size: 8, n_children_spawned: 5);
            (Func<SeedSequence> create, ValueTuple _, (object, uint, uint[], long, BigInteger[]) state) = source.__reduce__();
            uint[] expected = source.GenerateState(40);

            SeedSequence destination = create();
            destination.__setstate__(state);
            state.Item3[0] = 19;
            state.Item5[0] = 417;

            CollectionAssert.AreEqual(expected, source.GenerateState(40));
            CollectionAssert.AreEqual(expected, destination.GenerateState(40));
            CollectionAssert.AreEqual(new BigInteger[] { 12, 5 }, destination.spawn(1)[0].spawn_key);
            Assert.AreEqual(5u, source.n_children_spawned);
        }

        [TestMethod]
        public void ConcurrentSpawnsReserveDistinctChildPositions()
        {
            SeedSequence sequence = new SeedSequence(15, n_children_spawned: 3);
            int[] children = new int[32];
            Parallel.For(0, children.Length, i => children[i] = (int)sequence.spawn(1)[0].spawn_key[0]);
            Array.Sort(children);
            for (int i = 0; i < children.Length; i++)
                Assert.AreEqual(i + 3, children[i]);
            Assert.AreEqual(35u, sequence.n_children_spawned);
        }
    }
}
