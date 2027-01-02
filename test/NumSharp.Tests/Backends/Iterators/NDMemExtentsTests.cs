using System;
using System.Collections.Generic;
using System.Linq;
using NumSharp.Backends.Iteration;

namespace NumSharp.Tests.Backends.Iterators
{
    /// <summary>
    ///     Which of some arrays may share memory with another one (<see cref="NDMemExtents"/>): what asking about every pair gives.
    /// </summary>
    [TestClass]
    public class NDMemExtentsTests
    {
        /// <summary>A view of a buffer in any shape and any order, now and then an array of its own, or none.</summary>
        /// <param name="rng">The source.</param>
        /// <param name="buffer">The buffer, 2,000 elements.</param>
        /// <returns>The array, or null.</returns>
        private static NDArray Some(System.Random rng, NDArray buffer)
        {
            int from = rng.Next(1800), length = rng.Next(1, 1 << rng.Next(1, 8)), step = rng.Next(1, 5);
            return rng.Next(10) switch
            {
                0 => null,
                1 => np.arange(7.0),
                2 => buffer[$"{from}:{from}"],   // without an element, inside of others
                3 => buffer[$"{from}:{from + length}:{step}"]["::-1"],
                4 => np.broadcast_to(buffer[$"{from}:{from + 1}"], new Shape(5)),
                5 => buffer[$"{from}:{from + 60}"].reshape(6, 10)[$":, {step}:{step + 3}"],
                6 => buffer[$"{from}:{from + 60}"].reshape(6, 10).T,
                _ => buffer[$"{from}:{from + length}:{step}"],
            };
        }

        /// <summary>
        ///     The neighbours of an array are the arrays whose bytes meet its own, each once: among none and among many, of arrays of all
        ///     strides, some of them the array itself, some without an element.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when one is missing, named twice, or apart.</exception>
        [NDScoped]
        [TestMethod]
        public void TheNeighbours_AreThoseOfEveryPair()
        {
            var rng = new System.Random(11);
            NDArray buffer = np.arange(2000.0);
            for (int round = 0; round < 400; round++)
            {
                var arrays = Enumerable.Range(0, rng.Next(0, 1 << rng.Next(1, 7))).Select(_ => Some(rng, buffer)).ToArray();
                var places = new NDMemExtents(arrays);
                for (int k = 0; k < 12; k++)
                {
                    var asked = (k < arrays.Length ? arrays[k] : Some(rng, buffer)) ?? buffer;
                    var near = new List<int>();
                    foreach (int i in places.Near(asked))
                        near.Add(i);
                    // Without work the solver looks at the first and the last bytes alone.
                    near.OrderBy(i => i).Should().Equal(Enumerable.Range(0, arrays.Length).Where(i => arrays[i] is not null
                        && NDMemOverlap.SolveMayShareMemory(asked, arrays[i], maxWork: 0) != MemOverlap.No), "round {0}, {1} arrays", round, arrays.Length);
                }
            }
        }
    }
}
