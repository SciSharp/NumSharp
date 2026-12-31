using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Numerics;
using System.Text.Json;
using System.Text.RegularExpressions;
using NumSharp.Backends.Strings;

namespace NumSharp.Tests.Fuzz
{
    public static partial class OpRegistry
    {
        private static string ApplyRandomProtocols(IReadOnlyDictionary<string, JsonElement> parameters)
        {
            string owner = SurfStr(parameters, "owner");
            string member = SurfStr(parameters, "member");
            return owner switch
            {
                "Generator" => GeneratorProtocolText(member, parameters),
                "RandomState" => LegacyRandomProtocolText(member, parameters),
                "SeedSequence" => SeedProtocolText(member, parameters),
                _ => BitProtocolText(member, parameters),
            };
        }

        private static BitGenerator ProtocolBitSource(string name, int seed, bool prime)
        {
            SeedSequence seedSequence = new SeedSequence(seed, spawn_key: new[] { 9 }, n_children_spawned: 2);
            BitGenerator engine = name switch
            {
                "MT19937" => new MT19937(seedSequence),
                "PCG64" => new PCG64(seedSequence),
                "PCG64DXSM" => new PCG64DXSM(seedSequence),
                "Philox" => new Philox(seedSequence),
                "SFC64" => new SFC64(seedSequence),
                _ => throw new InvalidOperationException("Unknown bit generator."),
            };
            if (prime)
                engine.NextUInt32();
            return engine;
        }

        private static string BitProtocolText(string member, IReadOnlyDictionary<string, JsonElement> p)
        {
            string name = SurfStr(p, "engine");
            BitGenerator source = ProtocolBitSource(name, p["seed"].GetInt32(), p["prime"].GetBoolean());
            if (member == "__getstate__")
            {
                (BitGeneratorState state, ISeedSequence sequence) = source.__getstate__();
                return $"{ProtocolEngineText(state)}|{ProtocolSequenceText(sequence)}|{PythonBool(ReferenceEquals(sequence, source.seed_seq))}";
            }
            if (member == "__reduce__")
            {
                (Func<Type, BitGenerator> construct, ValueTuple<Type> args, (BitGeneratorState, ISeedSequence) state) = source.__reduce__();
                BitGenerator restored = construct(args.Item1);
                restored.__setstate__(state);
                return $"{args.Item1.Name}:{PythonBool(ReferenceEquals(source, restored))}:{ProtocolSequenceText(restored.seed_seq)}:" +
                    $"{ProtocolRawStream(restored)}:{ProtocolRawStream(source)}";
            }

            BitGenerator destination = ProtocolBitSource(name, 23, prime: false);
            ISeedSequence originalSequence = destination.seed_seq;
            BitGeneratorState input = p.ContainsKey("null") ? null : p.ContainsKey("foreign")
                ? (name == "PCG64" ? new MT19937(8) : (BitGenerator)new PCG64(8)).state
                : source.state;
            if (SurfStr(p, "form") == "legacy")
                destination.__setstate__(input);
            else
                destination.__setstate__((input, source.seed_seq));
            return $"{PythonBool(ReferenceEquals(originalSequence, destination.seed_seq))}:{ProtocolSequenceText(destination.seed_seq)}:" +
                ProtocolRawStream(destination);
        }

        private static string GeneratorProtocolText(string member, IReadOnlyDictionary<string, JsonElement> p)
        {
            string name = SurfStr(p, "engine");
            BitGenerator source = ProtocolBitSource(name, p["seed"].GetInt32(), p["prime"].GetBoolean());
            Generator generator = new Generator(source);
            switch (member)
            {
                case "__repr__":
                    return ProtocolRepr(generator.__repr__(), generator.__repr__());
                case "__getstate__":
                    return $"{NDPyObject.Repr(generator.__getstate__())}:{ProtocolRawStream(source)}";
                case "__setstate__":
                {
                    BitGenerator prior = ProtocolBitSource(name, 23, prime: false);
                    Generator destination = new Generator(prior);
                    destination.__setstate__(p.ContainsKey("ignore") ? null : source.state);
                    return $"{PythonBool(ReferenceEquals(destination.bit_generator, prior))}:{ProtocolRawStream(prior)}";
                }
                default:
                {
                    (Func<BitGenerator, Generator> construct, ValueTuple<BitGenerator> args, object state) = generator.__reduce__();
                    Generator restored = construct(args.Item1);
                    return $"{PythonBool(ReferenceEquals(generator, restored))}:{PythonBool(ReferenceEquals(args.Item1, source))}:" +
                        $"{PythonBool(ReferenceEquals(restored.bit_generator, source))}:{NDPyObject.Repr(state)}:" +
                        ProtocolRawStream(restored.bit_generator);
                }
            }
        }

        private static NumPyRandom ProtocolRandomState(string name, int seed, bool prime)
        {
            NumPyRandom generator = name == "legacy" ? np.random.RandomState(seed)
                : np.random.RandomState(ProtocolBitSource(name, seed, prime));
            if (prime)
            {
                NumPyRandom.State snapshot = (NumPyRandom.State)generator.get_state(legacy: false);
                snapshot.has_gauss = 1;
                snapshot.gauss = -1.25;
                generator.set_state(snapshot);
            }
            return generator;
        }

        private static string LegacyRandomProtocolText(string member, IReadOnlyDictionary<string, JsonElement> p)
        {
            string name = SurfStr(p, "engine");
            bool prime = p["prime"].GetBoolean();
            NumPyRandom source = ProtocolRandomState(name, p["seed"].GetInt32(), prime);
            if (member == "__repr__")
                return ProtocolRepr(source.__repr__(), source.__repr__());
            if (member == "__getstate__")
            {
                NumPyRandom.State state = source.__getstate__();
                return $"{ProtocolEngineText(state.state)}:{state.has_gauss}:{GaussianBits(state.gauss)}";
            }
            if (member == "__reduce__")
            {
                (Func<BitGenerator, NumPyRandom> construct, ValueTuple<BitGenerator> args, NumPyRandom.State state) = source.__reduce__();
                (Func<Type, BitGenerator> createEngine, ValueTuple<Type> engineArgs, (BitGeneratorState, ISeedSequence) engineState) =
                    args.Item1.__reduce__();
                BitGenerator engine = createEngine(engineArgs.Item1);
                engine.__setstate__(engineState);
                NumPyRandom restored = construct(engine);
                restored.__setstate__(state);
                return $"{PythonBool(ReferenceEquals(args.Item1, source.get_bit_generator()))}:" +
                    $"{PythonBool(ReferenceEquals(source, restored))}:{RandomContinuation(restored, source, prime)}";
            }

            NumPyRandom destination = ProtocolRandomState(name, 23, prime: false);
            if (p.ContainsKey("null"))
                destination.__setstate__(null);
            else if (name == "legacy" && !prime)
                destination.__setstate__(source.get_state(legacy: true));
            else
                destination.__setstate__(source.__getstate__());
            return RandomContinuation(destination, source, prime);
        }

        private static string SeedProtocolText(string member, IReadOnlyDictionary<string, JsonElement> p)
        {
            if (p.TryGetValue("restored_pool", out JsonElement restoredPool))
            {
                uint[] poolWords = restoredPool.EnumerateArray().Select(word => word.GetUInt32()).ToArray();
                SeedSequence restored = new(0);
                restored.__setstate__((123, 2, poolWords, p["declared_pool_size"].GetInt64(), new BigInteger[] { 4 }));
                using NDArray generated = restored.generate_state(p["word_count"].GetInt32());
                string result = $"{ProtocolSequenceText(restored)}|{string.Join(",", generated.ToArray<uint>())}";
                return p["spawn_child"].GetBoolean() ? $"{result}|{ProtocolSequenceText(restored.spawn(1)[0])}" : result;
            }
            int[] entropy = [p["seed"].GetInt32(), 11];
            SeedSequence source = new SeedSequence(entropy, spawn_key: new[] { 9, 2 }, pool_size: 8, n_children_spawned: 3);
            SeedSequence destination;
            if (member == "__reduce__" && !p["edit_pool"].GetBoolean())
            {
                (Func<SeedSequence> construct, _, (object, uint, uint[], long, BigInteger[]) state) = source.__reduce__();
                destination = construct();
                destination.__setstate__(state);
            }
            else if (member == "__reduce__")
            {
                (Func<SeedSequence> construct, _, (object, uint, uint[], long, BigInteger[]) initial) = source.__reduce__();
                initial.Item3[^1] = 0x7234abcd;
                source.__setstate__(initial);
                (object, uint, uint[], long, BigInteger[]) actual = source.__reduce__().state;
                destination = construct();
                destination.__setstate__(actual);
            }
            else
            {
                using NDArray pool = source.pool;
                uint[] words = pool.ToArray<uint>();
                if (p["edit_pool"].GetBoolean())
                    words[^1] = 0x7234abcd;
                destination = new SeedSequence(0);
                destination.__setstate__((entropy, 3, words, 8, new BigInteger[] { 9, 2 }));
            }
            string summary = ProtocolSequenceText(destination);
            SeedSequence child = destination.spawn(1)[0];
            return $"{summary}|{string.Join(",", destination.GenerateState(12))}|{ProtocolSequenceText(child)}|" +
                destination.n_children_spawned.ToString(CultureInfo.InvariantCulture);
        }

        private static string ProtocolEngineText(BitGeneratorState state) => state switch
        {
            MT19937.State mt => $"{state.bit_generator}:{mt.pos}:{string.Join(",", mt.key)}",
            PCG64.State pcg => $"{state.bit_generator}:{pcg.state}:{pcg.inc}:{pcg.has_uint32}:{pcg.uinteger}",
            PCG64DXSM.State dxsm => $"{state.bit_generator}:{dxsm.state}:{dxsm.inc}:{dxsm.has_uint32}:{dxsm.uinteger}",
            Philox.State philox => $"{state.bit_generator}:{string.Join(",", philox.counter)}:{string.Join(",", philox.key)}:" +
                $"{string.Join(",", philox.buffer)}:{philox.buffer_pos}:{philox.has_uint32}:{philox.uinteger}",
            SFC64.State sfc => $"{state.bit_generator}:{string.Join(",", sfc.state)}:{sfc.has_uint32}:{sfc.uinteger}",
            _ => throw new InvalidOperationException("Unknown state snapshot."),
        };

        private static string ProtocolSequenceText(ISeedSequence sequence)
        {
            if (sequence is null)
                return "None";
            SeedSequence value = (SeedSequence)sequence;
            using NDArray pool = value.pool;
            return $"{NDPyObject.Repr(value.entropy)}:{value.n_children_spawned}:{value.pool_size}:" +
                $"{string.Join(",", value.spawn_key)}:{string.Join(",", pool.ToArray<uint>())}";
        }

        private static string ProtocolRepr(string value, string repeated)
        {
            Match match = Regex.Match(value, @"^(.+) at 0x[0-9A-F]+$");
            return match.Success ? $"{match.Groups[1].Value} at 0x<identity>:{PythonBool(value == repeated)}" : value;
        }

        private static string ProtocolRawStream(BitGenerator source)
        {
            using NDArray draw = source.random_raw(4);
            return string.Join(",", draw.ToArray<ulong>());
        }

        private static string RandomContinuation(NumPyRandom target, NumPyRandom source, bool prime)
        {
            if (!prime)
                return $"{ProtocolRawStream(target.get_bit_generator())}:{ProtocolRawStream(source.get_bit_generator())}";
            using NDArray targetNormal = target.standard_normal();
            using NDArray sourceNormal = source.standard_normal();
            return $"{GaussianBits(targetNormal.GetAtIndex<double>(0))}:{GaussianBits(sourceNormal.GetAtIndex<double>(0))}";
        }

        private static string GaussianBits(double value)
            => ((ulong)BitConverter.DoubleToInt64Bits(value)).ToString("X16", CultureInfo.InvariantCulture);
    }
}
