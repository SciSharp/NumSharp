using System;
using System.Linq;
using NumSharp.Tests.Utilities;

namespace NumSharp.Tests.APIs
{
    /// <summary>
    ///     Tests for <see cref="np.vectorize"/> / <see cref="np.frompyfunc"/> and the <see cref="Vectorized"/>
    ///     object, verified against NumPy 2.4.2 output. Covers both modes (element-wise via the fused
    ///     <c>NDExpr.Call</c> path and gufunc signature via per-slice iteration), multi-output, otypes,
    ///     broadcasting, dtype behaviour, non-contiguous inputs, and the error parity.
    ///
    ///     NumPy reference: https://numpy.org/doc/stable/reference/generated/numpy.vectorize.html
    ///     NumPy source: numpy/lib/_function_base_impl.py (vectorize), numpy/_core/src/umath/umathmodule.c (frompyfunc)
    /// </summary>
    [TestClass]
    public class np_vectorize_Test
    {
        [TestMethod]
        public void ConfiguredCallsRejectDisposedWrappersBeforeRunningTheDelegate()
        {
            foreach (bool cache in new[] { false, true })
            {
                int calls = 0;
                Func<int, int> one = x => { calls++; return x; };
                Vectorized single = np.vectorize((Delegate)one);
                single.cache = cache;
                using NDArray disposed = np.array(new[] { 10, 20 });
                using NDArray alias = disposed.reshape(2);
                disposed.Dispose();
                Assert.ThrowsException<ObjectDisposedException>(() => single.Call(disposed));
                Assert.AreEqual(0, calls);
                Assert.AreEqual(10, alias.GetAtIndex<int>(0));

                Func<int, int, int> two = (x, y) => { calls++; return x + y; };
                Vectorized held = np.vectorize((Delegate)two);
                held.cache = cache;
                held.excluded.Add(1);
                using NDArray scalar = np.array(3);
                using NDArray scalarAlias = scalar.reshape(1);
                scalar.Dispose();
                Assert.ThrowsException<ObjectDisposedException>(() => held.Call(alias, scalar));
                Assert.AreEqual(0, calls);
                Assert.AreEqual(3, scalarAlias.GetAtIndex<int>(0));
            }
        }

        // ---- element-wise mode (typed Func-returning overloads) ----

        /// <summary>The docstring example: myfunc(a,b)=a>b?a-b:a+b, vectorized over an array and a scalar → [3 4 1 2].</summary>
        [TestMethod]
        public void Elementwise_Basic_ScalarBroadcast()
        {
            var vf = np.vectorize((int a, int b) => a > b ? a - b : a + b);
            var r = vf(np.array(new[] { 1, 2, 3, 4 }), 2);
            r.Should().BeShaped(4);
            r.dtype.Should().Be(np.int32);   // C# int is int32 (NumPy's Python int is int64 — language difference)
            r.Should().BeOfValues(3, 4, 1, 2);
        }

        /// <summary>A bool-returning delegate yields a bool array (dtype from the return type, no otypes needed).</summary>
        [TestMethod]
        public void Elementwise_BoolReturn()
        {
            var vf = np.vectorize((int x) => x > 2);
            var r = vf(np.array(new[] { 1, 2, 3, 4 }));
            r.dtype.Should().Be(np.bool_);
            r.Should().BeOfValues(false, false, true, true);
        }

        /// <summary>The output dtype is the delegate's return type: an int-returning func gives an int32 array.</summary>
        [TestMethod]
        public void Elementwise_ReturnTypeFixesDtype()
        {
            var vf = np.vectorize((int x) => x * 2);
            var r = vf(np.array(new[] { 1, 2, 3 }));
            r.dtype.Should().Be(np.int32);
            r.Should().BeOfValues(2, 4, 6);
        }

        /// <summary>Two inputs of different dtypes broadcast and promote per NEP50 — int + double → double.</summary>
        [TestMethod]
        public void Elementwise_MixedDtypeArgs()
        {
            var vf = np.vectorize((int a, double b) => a + b);
            var r = vf(np.array(new[] { 1, 2, 3 }), np.array(new[] { 0.5, 0.5, 0.5 }));
            r.dtype.Should().Be(np.float64);
            r.Should().BeOfValues(1.5, 2.5, 3.5);
        }

        /// <summary>Two array inputs broadcast together: (3,1) + (1,4) → (3,4).</summary>
        [TestMethod]
        public void Elementwise_Broadcast()
        {
            var vf = np.vectorize((long a, long b) => a + b);
            var r = vf(np.arange(3).reshape(3, 1), np.arange(4).reshape(1, 4));
            r.Should().BeShaped(3, 4);
            r.Should().BeOfValues(0, 1, 2, 3, 1, 2, 3, 4, 2, 3, 4, 5);
        }

        /// <summary>A 0-d input yields a 0-d result (NumPy's scalar-in / scalar-out).</summary>
        [TestMethod]
        public void Elementwise_ScalarInput()
        {
            var vf = np.vectorize((int x) => x * 2);
            var r = vf(NDArray.Scalar(5));
            r.Should().BeShaped();
            r.GetInt32(0).Should().Be(10);
        }

        /// <summary>
        ///     An empty input works WITHOUT otypes — the C# return type fixes the dtype, so unlike NumPy
        ///     (which raises "cannot call vectorize on size 0 inputs unless otypes is set") the empty result is
        ///     allocated at the delegate's return dtype.
        /// </summary>
        [TestMethod]
        public void Elementwise_EmptyInput_NoOtypesNeeded()
        {
            var vf = np.vectorize((int x) => x * 2);
            var r = vf(np.array(new int[0]));
            r.Should().BeShaped(0);
            r.dtype.Should().Be(np.int32);
        }

        /// <summary>Element-wise reads through any layout: a transposed (non-contiguous) input applies correctly.</summary>
        [TestMethod]
        public void Elementwise_NonContiguousInput()
        {
            var m = np.arange(6).reshape(2, 3).T;   // (3,2) strided view
            var vf = np.vectorize((long x) => x * 2);
            var r = vf(m);
            r.Should().BeShaped(3, 2);
            r.Should().BeOfValues(0, 6, 2, 8, 4, 10);
        }

        /// <summary>otypes overrides the output dtype: an int-returning func cast to float64 → [2. 4. 6.].</summary>
        [TestMethod]
        public void Elementwise_OtypesOverride()
        {
            var vf = np.vectorize((int x) => x * 2, new DType[] { np.float64 });
            var r = vf(np.array(new[] { 1, 2, 3 }));
            r.dtype.Should().Be(np.float64);
            r.Should().BeOfValues(2.0, 4.0, 6.0);
        }

        /// <summary>The same vectorized delegate can be called repeatedly (a reusable object under the hood).</summary>
        [TestMethod]
        public void Elementwise_Reusable()
        {
            var vf = np.vectorize((int x) => x + 1);
            vf(np.array(new[] { 1, 2 })).Should().BeOfValues(2, 3);
            vf(np.array(new[] { 10, 20, 30 })).Should().BeOfValues(11, 21, 31);
        }

        // ---- element-wise multi-output (tuple-returning) ----

        /// <summary>A 2-tuple-returning delegate binds the multi-output overload → a Vectorized with nout=2.</summary>
        [TestMethod]
        public void Elementwise_MultiOutput_TwoComponents()
        {
            var vmm = np.vectorize((int x) => (x + 1, x - 1));
            vmm.nout.Should().Be(2);
            vmm.nin.Should().Be(1);
            var r = vmm.CallMany(np.array(new[] { 10, 20, 30 }));
            r.Length.Should().Be(2);
            r[0].Should().BeOfValues(11, 21, 31);
            r[1].Should().BeOfValues(9, 19, 29);
        }

        /// <summary>Multi-output over two inputs broadcasts them, then produces the tuple components.</summary>
        [TestMethod]
        public void Elementwise_MultiOutput_TwoInputs()
        {
            var v = np.vectorize((long a, long b) => (a + b, a - b));
            var r = v.CallMany(np.array(new[] { 5L, 6L }), np.array(new[] { 1L, 2L }));
            r[0].Should().BeOfValues(6, 8);
            r[1].Should().BeOfValues(4, 4);
        }

        /// <summary>Calling <see cref="Vectorized.Call"/> on a multi-output function is a directed error.</summary>
        [TestMethod]
        public void Elementwise_MultiOutput_CallThrows()
        {
            var vmm = np.vectorize((int x) => (x + 1, x - 1));
            ((Action)(() => vmm.Call(np.array(new[] { 1, 2, 3 }))))
                .Should().Throw<InvalidOperationException>().WithMessage("*CallMany*");
        }

        /// <summary>
        ///     A function of several outputs runs once per element, in the memory order NumPy's ufunc visits, and all its outputs
        ///     are laid out alike: the k-th element of each comes from the same call.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when a call is missing, doubled or out of
        ///     order.</exception>
        /// <remarks>NumPy 2.5.4: <c>np.vectorize(f, otypes=[int, float])</c> with an f that returns its call's number and 10.5
        ///     times it.</remarks>
        [NDScoped]
        [TestMethod]
        public void Elementwise_MultiOutput_RunsOncePerElement_InMemoryOrder()
        {
            foreach (var (what, x, numbers, strides) in new (string, NDArray, long[], long[])[]
                     {
                         ("row-major", np.zeros(new Shape(2, 3)), new long[] { 1, 2, 3, 4, 5, 6 }, new long[] { 3, 1 }), ("column-major", np.asfortranarray(np.zeros(new Shape(2, 3))), new long[] { 1, 3, 5, 2, 4, 6 }, new long[] { 1, 2 }),
                         ("transposed", np.zeros(new Shape(2, 3, 4)).transpose(new[] { 2, 0, 1 }), new long[] { 1, 5, 9, 13, 17, 21, 2, 6, 10, 14, 18, 22, 3, 7, 11, 15, 19, 23, 4, 8, 12, 16, 20, 24 }, new long[] { 1, 12, 4 }),
                         ("one-dimensional", np.zeros(new Shape(4)), new long[] { 1, 2, 3, 4 }, new long[] { 1 }), ("0-d", NDArray.Scalar(1.0), new long[] { 1 }, new long[0]), ("empty", np.zeros(new Shape(0, 3)), new long[0], null),
                     })
            {
                long calls = 0;
                var r = np.vectorize((double _) => (++calls, calls * 10.5)).CallMany(x);
                calls.Should().Be(x.size, "one call per element ({0})", what);
                r[0].typecode.Should().Be(NPTypeCode.Int64);
                r[1].typecode.Should().Be(NPTypeCode.Double);
                r[0].flatten().ToArray<long>().Should().Equal(numbers, "the calls over a {0} array", what);
                r[1].flatten().ToArray<double>().Should().Equal(numbers.Select(n => n * 10.5), "the second output of the same calls ({0})", what);
                foreach (var output in r)
                {
                    output.shape.Should().Equal(x.shape, "{0}", what);
                    output.flags.owndata.Should().BeTrue("each output is an array of its own ({0})", what);
                    if (strides is not null)
                        output.Shape.strides.Should().Equal(strides, "NumPy's layout of the outputs ({0})", what);
                }
            }

            // operands that broadcast, one of them column-major beside a row
            long call = 0;
            var table = np.vectorize((double _, double _) => (++call, -call)).CallMany(np.zeros(new Shape(3, 1)), np.zeros(new Shape(4)));
            table[1].flatten().ToArray<long>().Should().Equal(Enumerable.Range(1, 12).Select(n => -(long)n), "a column and a row");
            call = 0;
            var columns = np.vectorize((double _, double _) => (++call, -call)).CallMany(np.asfortranarray(np.zeros(new Shape(2, 3))), np.zeros(new Shape(3)));
            columns[0].flatten().ToArray<long>().Should().Equal(new long[] { 1, 3, 5, 2, 4, 6 }, "a column-major array and a row");
            columns[1].Shape.strides.Should().Equal(new long[] { 1, 2 });
        }

        /// <summary>
        ///     Three outputs of different dtypes, up to four arguments or none, <c>otypes</c>, a delegate type of the caller's own,
        ///     arrays that do not broadcast, and a function that throws.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when an output, a dtype or an error
        ///     differs.</exception>
        /// <exception cref="InvalidOperationException">What one of the functions throws; the test expects it from the
        ///     call.</exception>
        [NDScoped]
        [TestMethod]
        public void Elementwise_MultiOutput_Forms()
        {
            var x = np.array(new[] { 1, 2, 3 });
            var r = np.vectorize((int v) => (v > 1, (byte)(v * 2), new System.Numerics.Complex(v, -v))).CallMany(x);
            r[0].ToArray<bool>().Should().Equal(false, true, true);
            r[1].ToArray<byte>().Should().Equal(new byte[] { 2, 4, 6 });
            r[2].ToArray<System.Numerics.Complex>().Should().Equal(new System.Numerics.Complex(1, -1), new System.Numerics.Complex(2, -2), new System.Numerics.Complex(3, -3));

            Func<int, int, int, int, (int, int)> sumAndProduct = (a, b, c, d) => (a + b + c + d, a * b * c * d);
            var four = np.vectorize((Delegate)sumAndProduct).CallMany(x, 2, 3, 4);
            four[0].ToArray<int>().Should().Equal(new[] { 10, 11, 12 });
            four[1].ToArray<int>().Should().Equal(new[] { 24, 48, 72 });
            Func<(int, double)> constants = () => (7, 2.5);
            var none = np.vectorize((Delegate)constants).CallMany();
            none.Select(o => o.ndim).Should().Equal(0, 0);
            (none[0].GetInt32(), none[1].GetDouble()).Should().Be((7, 2.5));

            Func<int, (int, double)> halves = v => (v, v + 0.75);
            var cast = np.vectorize((Delegate)halves, new DType[] { np.float32, np.int64 }).CallMany(x);
            cast[0].typecode.Should().Be(NPTypeCode.Single);
            cast[1].ToArray<long>().Should().Equal(new long[] { 1, 2, 3 }, "otypes cast, as np.asanyarray(outputs, dtype) does");

            var custom = np.vectorize((Delegate)new TwoOutputs(v => (v * 10, v * 100))).CallMany(x);
            custom[1].ToArray<int>().Should().Equal(new[] { 100, 200, 300 }, "a delegate type of its own");

            var pair = np.vectorize((int a, int b) => (a, b));
            ((Action)(() => pair.CallMany(x, np.arange(4).astype(np.int32)))).Should().Throw<IncorrectShapeException>().WithMessage("operands could not be broadcast together with shapes (3,) (4,) ");
            ((Action)(() => np.vectorize((int v) => v < 3 ? (v, v) : throw new InvalidOperationException("at three")).CallMany(x))).Should().ThrowExactly<InvalidOperationException>().WithMessage("at three");

            // the wrapper inside its own function: each call has arrays of its own
            Vectorized nested = null;
            nested = np.vectorize((int v) => v == 0 ? (0, 0) : (v, nested.CallMany(np.array(new[] { v - 1 }))[1].GetInt32(0) + v));
            nested.CallMany(np.array(new[] { 1, 2, 3, 4 }))[1].ToArray<int>().Should().Equal(new[] { 1, 3, 6, 10 }, "the sums up to each element");
        }

        /// <summary>A delegate type with two outputs.</summary>
        /// <param name="v">The element.</param>
        /// <returns>The outputs.</returns>
        private delegate ValueTuple<int, int> TwoOutputs(int v);

        // ---- signature (gufunc) mode ----

        /// <summary>signature "(n)->()" reduces each 1-D slice: sum of each row of a (2,3) → [3 12].</summary>
        [TestMethod]
        public void Signature_ReduceRows()
        {
            var vsum = np.vectorize((NDArray x) => np.sum(x), "(n)->()");
            var r = vsum.Call(np.arange(6).reshape(2, 3));
            r.Should().BeShaped(2);
            r.Should().BeOfValues(3L, 12L);
        }

        /// <summary>signature "(m,n),(n)->(m)" is a batched matrix-vector product.</summary>
        [TestMethod]
        public void Signature_Matvec()
        {
            var vmv = np.vectorize((NDArray A, NDArray x) => np.matmul(A, x), "(m,n),(n)->(m)");
            var r = vmv.Call(np.arange(6).reshape(2, 3).astype(np.float64), np.array(new[] { 1.0, 1.0, 1.0 }));
            r.Should().BeShaped(2);
            r.Should().BeOfValues(3.0, 12.0);
        }

        /// <summary>signature "(n),(m)->(k)" introduces a new output dimension (k), sized from the first result.</summary>
        [TestMethod]
        public void Signature_NewOutputDim_Convolve()
        {
            var vc = np.vectorize((NDArray a, NDArray v) => np.convolve(a, v), "(n),(m)->(k)");
            var r = vc.Call(np.eye(4), np.array(new[] { 1.0, 2.0, 1.0 }));
            r.Should().BeShaped(4, 6);
            r[0].Should().BeOfValues(1.0, 2.0, 1.0, 0.0, 0.0, 0.0);
        }

        /// <summary>A multi-output signature "(n)->(),()" returns two arrays (min and max per row).</summary>
        [TestMethod]
        public void Signature_MultiOutput()
        {
            var v = np.vectorize((Delegate)(Func<NDArray, (NDArray, NDArray)>)(x => (np.min(x), np.max(x))), "(n)->(),()");
            var r = v.CallMany(np.arange(6).reshape(2, 3));
            r.Length.Should().Be(2);
            r[0].Should().BeOfValues(0L, 3L);   // min
            r[1].Should().BeOfValues(2L, 5L);   // max
        }

        /// <summary>Signature mode broadcasts the non-core dimensions: a (1,4) key against two rows → 2 dot products.</summary>
        [TestMethod]
        public void Signature_BroadcastNonCore()
        {
            var vdot = np.vectorize((NDArray a, NDArray b) => np.dot(a, b), "(n),(n)->()");
            var r = vdot.Call(np.array(new long[,] { { 0, 1, 2, 3 } }),
                              np.array(new long[,] { { 1, 2, 3, 4 }, { 4, 3, 2, 1 } }));
            r.Should().BeShaped(2);
            r.Should().BeOfValues(20L, 10L);
        }

        // ---- frompyfunc (typed sibling) ----

        /// <summary>frompyfunc builds a broadcasting callable with typed output (not NumPy's object arrays).</summary>
        [TestMethod]
        public void Frompyfunc_Basic()
        {
            var sq = np.frompyfunc((Func<int, int>)(x => x * x), 1, 1);
            sq.nin.Should().Be(1);
            sq.nout.Should().Be(1);
            sq.Call(np.array(new[] { 2, 3, 4 })).Should().BeOfValues(4, 9, 16);
        }

        /// <summary>frompyfunc validates nin against the delegate's actual parameter count (C# knows the arity).</summary>
        [TestMethod]
        public void Frompyfunc_NinMismatch_Throws()
        {
            ((Action)(() => np.frompyfunc((Func<int, int>)(x => x), 2, 1)))
                .Should().Throw<ValueError>().WithMessage("*nin*");
        }

        /// <summary>frompyfunc validates nout against the delegate's return-component count.</summary>
        [TestMethod]
        public void Frompyfunc_NoutMismatch_Throws()
        {
            ((Action)(() => np.frompyfunc((Func<int, int>)(x => x), 1, 2)))
                .Should().Throw<ValueError>().WithMessage("*nout*");
        }

        // ---- error parity ----

        /// <summary>A malformed gufunc signature raises NumPy's verbatim "not a valid gufunc signature" ValueError.</summary>
        [TestMethod]
        public void Error_BadSignature()
        {
            ((Action)(() => np.vectorize((NDArray x) => np.sum(x), "(n)-()")))
                .Should().Throw<ValueError>().WithMessage("not a valid gufunc signature*");
        }

        /// <summary>A signature whose input arity differs from the delegate's is rejected at construction.</summary>
        [TestMethod]
        public void Error_SignatureArityMismatch()
        {
            ((Action)(() => np.vectorize((NDArray x) => np.sum(x), "(n),(m)->()")))
                .Should().Throw<ValueError>().WithMessage("*input argument*");
        }

        /// <summary>An otypes length that disagrees with the output count is rejected.</summary>
        [TestMethod]
        public void Error_OtypesLengthMismatch()
        {
            ((Action)(() => np.vectorize((int x) => x * 2, new DType[] { np.float64, np.int32 })))
                .Should().Throw<ValueError>().WithMessage("*otypes*");
        }

        /// <summary>An NDArray-typed parameter without a signature is a directed error (element-wise needs scalar types).</summary>
        [TestMethod]
        public void Error_NDArrayParamWithoutSignature()
        {
            ((Action)(() => np.vectorize((Delegate)(Func<NDArray, NDArray>)(x => x))))
                .Should().Throw<ArgumentException>().WithMessage("*signature*");
        }

        /// <summary>Signature mode with a delegate returning fewer outputs than the signature declares raises.</summary>
        [TestMethod]
        public void Error_SignatureOutputCountMismatch()
        {
            var v = np.vectorize((NDArray x) => np.min(x), "(n)->(),()");
            ((Action)(() => v.CallMany(np.arange(6).reshape(2, 3))))
                .Should().Throw<ValueError>().WithMessage("wrong number of outputs*");
        }

        /// <summary>A named core dimension with inconsistent sizes across inputs raises NumPy's verbatim message.</summary>
        [TestMethod]
        public void Error_InconsistentCoreDim()
        {
            var v = np.vectorize((NDArray a, NDArray b) => np.dot(a, b), "(n),(n)->()");
            ((Action)(() => v.Call(np.arange(3), np.arange(4))))
                .Should().Throw<ValueError>().WithMessage("inconsistent size for core dimension*");
        }

        /// <summary>Element-wise inputs that do not broadcast raise the shape error listing every operand.</summary>
        [TestMethod]
        public void Error_BroadcastMismatch()
        {
            var v = np.vectorize((long a, long b) => a + b);
            ((Action)(() => v(np.arange(3), np.arange(4))))
                .Should().Throw<IncorrectShapeException>();
        }

        /// <summary>Signature mode on size-0 input with no otypes raises NumPy's verbatim size-0 message.</summary>
        [TestMethod]
        public void Error_SignatureEmptyInput_NeedsOtypes()
        {
            var v = np.vectorize((NDArray a, NDArray b) => np.convolve(a, b), "(n),(m)->(k)");
            ((Action)(() => v.Call(np.zeros(new Shape(0, 4), np.float64), np.array(new[] { 1.0, 2.0 }))))
                .Should().Throw<ValueError>().WithMessage("cannot call `vectorize` on size 0 inputs*");
        }

        /// <summary>
        ///     Over a matrix every output is a matrix, of one output or several, whichever argument is one, and with <c>otypes</c>:
        ///     NumPy's vectorize wraps a ufunc, whose outputs have the class of its arguments. The values are those over the plain
        ///     array, in its memory order.
        /// </summary>
        /// <remarks>Expected classes and dtypes from NumPy 2.5.4: <c>np.vectorize(f)(np.matrix([[1., 2.], [3., 4.]]))</c>. The results
        ///     were plain arrays while np.evaluate dropped the class.</remarks>
        [NDScoped]
        [TestMethod]
        public void Elementwise_OverAMatrix_EveryOutputIsAMatrix()
        {
            NDArray a = np.array(new[,] { { 1.0, 2.0 }, { 3.0, 4.0 } }), m = np.asmatrix(a);
            var one = np.vectorize((double v) => v * 2);
            var cast = np.vectorize((double v) => v * 2, new DType[] { np.float32 });
            var two = np.vectorize((Func<double, (double, long)>)(v => (v * 2, (long)v)));
            var twoCast = np.vectorize((Func<double, (double, long)>)(v => (v * 2, (long)v)), new DType[] { np.float32, np.int32 });
            var mixed = np.vectorize((Func<double, double, (double, long)>)((v, w) => (v * 2, (long)w)));

            foreach (var (what, results, plain) in new (string, NDArray[], NDArray[])[]
                     {
                         ("one output", new[] { one(m) }, new[] { one(a) }),
                         ("one output, otypes", new[] { cast(m) }, new[] { cast(a) }),
                         ("two outputs", two.CallMany(m), two.CallMany(a)),
                         ("two outputs, otypes", twoCast.CallMany(m), twoCast.CallMany(a)),
                         ("a matrix among the arguments", mixed.CallMany(np.arange(2.0), m), mixed.CallMany(np.arange(2.0), a)),
                         ("a transposed matrix", two.CallMany(np.asmatrix(a.T)), two.CallMany(a.T)),
                     })
                for (int k = 0; k < results.Length; k++)
                {
                    results[k].Should().BeOfType<NDMatrix>($"output {k} of {what}");
                    results[k].dtype.Should().Be(plain[k].dtype, what);
                    results[k].tobytes().Should().Equal(plain[k].tobytes(), $"the values of output {k} of {what}");
                    results[k].flags.f_contiguous.Should().Be(plain[k].flags.f_contiguous, what);
                    plain[k].Should().NotBeOfType<NDMatrix>(what);
                }
        }

        /// <summary>A null delegate is rejected.</summary>
        [TestMethod]
        public void Error_NullDelegate()
        {
            ((Action)(() => np.vectorize((Delegate)null)))
                .Should().Throw<ArgumentNullException>();
        }

        /// <summary>Passing the wrong number of input arrays to a callable is rejected.</summary>
        [TestMethod]
        public void Error_WrongArgCount()
        {
            var v = np.vectorize((Delegate)(Func<int, int, int>)((a, b) => a + b));
            ((Action)(() => v.Call(np.array(new[] { 1, 2 }))))
                .Should().Throw<ArgumentException>().WithMessage("*expected 2 input*");
        }

        /// <summary>
        ///     Parity QA-43: NumPy's vectorize propagates whatever the function raises, unchanged; the signature mode's
        ///     reflection fallback (a multi-output signature, four or more core arguments) does too, instead of wrapping it
        ///     in a TargetInvocationException, so a catch for the function's own type sees it.
        /// </summary>
        /// <exception cref="InvalidOperationException">Never escapes the test: the callbacks throw it inside the calls,
        ///     where the assertions expect to observe it unwrapped.</exception>
        [TestMethod]
        public void SignatureFallback_PropagatesTheCallbacksException()
        {
            using var x = np.arange(4.0).reshape(2, 2);
            var twoOutputs = np.vectorize((Func<NDArray, (NDArray, NDArray)>)(v => throw new InvalidOperationException("boom")), "(n)->(),()");
            var fourInputs = np.vectorize(
                (Func<NDArray, NDArray, NDArray, NDArray, NDArray>)((p, q, r, s) => throw new InvalidOperationException("four")),
                "(n),(n),(n),(n)->()");

            ((Action)(() => twoOutputs.CallMany(x))).Should().ThrowExactly<InvalidOperationException>().WithMessage("boom");
            ((Action)(() => fourInputs.Call(x, x, x, x))).Should().ThrowExactly<InvalidOperationException>().WithMessage("four");
        }
    }
}
