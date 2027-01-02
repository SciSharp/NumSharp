using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;
using NumSharp.Backends;
using NumSharp.Backends.Unmanaged;

namespace NumSharp
{
    /// <summary>
    ///     Ambient reclamation scope for transient <see cref="NDArray"/> intermediates — the
    ///     library's standard way to make a composition method eagerly return its temporaries'
    ///     pooled buffers instead of waiting on the finalizer (see <c>DISPOSAL-GUIDELINES.md</c>).
    ///     Every <see cref="NDArray"/> constructed on the current thread while a scope is open is
    ///     tracked by it; disposing the scope disposes every tracked array that was not yielded
    ///     via <see cref="Returns{T}(T)"/>. Tracked disposal is ordinary ARC release (the buffer
    ///     frees only at refcount 0), so releasing a base whose view was yielded never corrupts —
    ///     the same safety as a hand-written <c>Dispose</c>, with the bookkeeping automated.
    /// </summary>
    /// <remarks>
    ///     <para><b>Usage.</b> Open at the top of a boundary method, keep the original body, and
    ///     route every egress through <see cref="Returns{T}(T)"/>:</para>
    ///     <code>
    ///     using var scope = NDScope.Open();
    ///     var b1 = x1.typecode == NPTypeCode.Boolean ? x1 : (x1 != 0);
    ///     var b2 = x2.typecode == NPTypeCode.Boolean ? x2 : (x2 != 0);
    ///     return scope.Returns((b1 &amp; b2).MakeGeneric&lt;bool&gt;());
    ///     </code>
    ///     <para><b>Ownership rules become structural.</b> Inputs were constructed BEFORE the
    ///     scope opened, so they are never tracked — a passthrough (<c>ravel()</c>/
    ///     <c>atleast_2d()</c> returning its operand, a caller-supplied <c>@out</c>) needs no
    ///     guard, and <see cref="Returns{T}(T)"/> on such an array is a provable no-op (rule R2
    ///     for free). The return value is the one egress and is yielded (rule R1); an
    ///     <c>out</c>-parameter egress is written as <c>result = scope.Returns(temp);</c>.
    ///     Everything else — however deep the helper-call tree below the scope — is reclaimed,
    ///     on exception paths included.</para>
    ///     <para><b>Nesting.</b> Scopes nest per thread; <see cref="Returns{T}(T)"/> re-tracks the
    ///     yielded array into the parent scope, so an enclosing scope still reclaims an inner
    ///     call's result if the caller drops it.</para>
    ///     <para><b>Threading.</b> The current scope is <c>[ThreadStatic]</c>: a scope is opened,
    ///     used and disposed on ONE thread (a <see cref="Dispose"/> on another thread throws
    ///     <see cref="InvalidOperationException"/> in every build and leaves the scope's arrays to the
    ///     finalizer; the other members assert it in debug builds; a HAND-WRITTEN scope must not
    ///     span <c>await</c> — the weaver's state-machine seam (driven by <c>[NDScopedAsync]</c> for
    ///     async methods/iterators and by <c>[NDScoped]</c> for synchronous iterators) is the one
    ///     thing that may carry a scope across suspensions, because it uninstalls the scope before
    ///     each continuation is scheduled and re-installs it on the resuming thread via
    ///     <see cref="OpenOrResume"/>/<see cref="Suspend"/>). Arrays constructed on other
    ///     threads (parallel kernel workers) see no scope and fall back to the finalizer
    ///     backstop — safe, just not eagerly reclaimed; a parallel region that wants eager
    ///     reclamation opens its own scope inside each worker body.</para>
    ///     <para><b>Granularity.</b> Scope a CALL, not a caller loop: temps a scope holds are all
    ///     alive simultaneously, and batch-disposing thousands of same-size buffers overflows
    ///     their pool bucket (the excess is freed, not pooled). Hot loops should still
    ///     <c>using</c> the results they receive — the two-audience contract is unchanged.</para>
    /// </remarks>
    public sealed class NDScope : IDisposable
    {
        [ThreadStatic] private static NDScope t_current;
        [ThreadStatic] private static NDScope t_pool;   // single-slot per-thread free list

        /// <summary>Tracked-list capacity above which a pooled scope trims before reuse.</summary>
        private const int TrimCapacity = 512;

        private NDScope _parent;
        private List<NDArray> _tracked;
        private bool _disposed;
        private int _threadId;

        // Set by ReturnsTask/ReturnsValueTask when the returned task is INCOMPLETE: disposal is
        // handed to a completion continuation instead of the method's finally, so tracked temps a
        // still-running awaited callee holds are not reclaimed under it. Read only by
        // CloseUnlessDeferred on the OPENING thread (written earlier on that same thread — the
        // completion continuation never writes it), so the flag is race-free by construction.
        private bool _deferred;

        private NDScope()
        {
            _tracked = new List<NDArray>(16);
        }

        /// <summary>
        ///     The innermost LIVE scope on the current thread, or <c>null</c>. A scope a foreign-thread
        ///     <see cref="Dispose"/> refused can still sit on top of this thread's chain; it is skipped (and popped, see
        ///     <see cref="SkipRefused"/>), so nothing reads it as open.
        /// </summary>
        private static NDScope Current
        {
            get
            {
                var s = t_current;
                return s is null || !s._disposed ? s : SkipRefused();
            }
        }

        /// <summary>Opens a scope on the current thread; nests (the previous scope resumes on dispose).</summary>
        public static NDScope Open()
        {
            var s = t_pool;
            if (s is null)
                s = new NDScope();
            else
            {
                t_pool = null;
                s._disposed = false;
            }

            s._threadId = Environment.CurrentManagedThreadId;
            s._deferred = false;
            s._parent = Current;   // never a refused scope: a child of one would re-track its yields into it
            t_current = s;
            return s;
        }

        /// <summary>
        ///     Pops every scope a foreign-thread <see cref="Dispose"/> REFUSED off the top of the current thread's
        ///     chain and returns the innermost live scope. Such a scope is still this thread's current one - the
        ///     refusal ran on the other thread and could not touch this thread's <c>[ThreadStatic]</c> chain - but it
        ///     must track nothing more: it will never be disposed, so whatever it held would be held forever.
        /// </summary>
        /// <remarks>
        ///     The rare path of <see cref="Track"/>, <see cref="Open"/>, <see cref="Attach"/>, <see cref="Current"/> and
        ///     the resume seam, kept out of line so the hot tracking path stays one null test and one flag test. A
        ///     refused scope keeps its <c>_parent</c> (the refusal throws before the unlink), which is what lets the
        ///     walk reach the opening thread's previous scope.
        /// </remarks>
        /// <returns>The innermost live scope on this thread (now also <c>t_current</c>), or <c>null</c> when none is open.</returns>
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static NDScope SkipRefused()
        {
            var s = t_current;
            while (s is not null && s._disposed)
                s = s._parent;
            t_current = s;
            return s;
        }

        /// <summary>
        ///     Constructor hook (called from <c>NDArray.InitializeArc</c>, the single funnel every
        ///     concrete ctor passes): tracks a freshly constructed array into the innermost open
        ///     scope, if any. No scope open — no cost beyond one thread-static read.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static void Track(NDArray nd)
        {
            var s = t_current;
            if (s is null)
                return;
            if (s._disposed)
            {
                // A scope a foreign-thread Dispose refused is still this thread's current one: skip past it. The flag
                // is written by that other thread and read here without a barrier; a stale read only tracks one more
                // array into the refused scope (left to the finalizer with the rest), it never frees one.
                s = SkipRefused();
                if (s is null)
                    return;
            }
            nd.TrackingScope = s;
            nd.TrackingIndex = s._tracked.Count;
            s._tracked.Add(nd);
        }

        /// <summary>
        ///     Marks <paramref name="nd"/> as this scope's yielded result (rule R1: never dispose
        ///     what you return): unregisters it here and re-tracks it into the parent scope, so an
        ///     enclosing scope still reclaims it if the caller drops it. An array this scope never
        ///     tracked — an input passthrough, a caller-owned <c>@out</c> — passes through as a
        ///     no-op, which is what makes "wrap every egress" a safe blanket rule. Also the egress
        ///     call for <c>out</c>-parameter assignments: <c>result = scope.Returns(temp);</c>.
        /// </summary>
        /// <returns><paramref name="nd"/>, with its static type preserved.</returns>
        public T Returns<T>(T nd) where T : NDArray
        {
            Debug.Assert(_threadId == Environment.CurrentManagedThreadId,
                "NDScope.Returns must run on the thread that opened the scope.");
            if (nd is null || !ReferenceEquals(nd.TrackingScope, this))
                return nd;   // not ours (never tracked, or owned elsewhere): pass through

            _tracked[nd.TrackingIndex] = null;   // O(1) unregister; Dispose skips holes
            var parent = _parent;
            // A parent a foreign-thread Dispose refused will never be disposed: re-tracking into it would hold the
            // yielded array forever, so the yield goes to the nearest live ancestor instead (a normally disposed
            // parent is spliced out of its children's chain, so only a refused one is met here).
            while (parent is not null && parent._disposed)
                parent = parent._parent;
            if (parent is null)
            {
                nd.TrackingScope = null;
            }
            else
            {
                nd.TrackingScope = parent;
                nd.TrackingIndex = parent._tracked.Count;
                parent._tracked.Add(nd);
            }

            return nd;
        }

        /// <summary>Yields every element of a tuple-style result (nonzero, meshgrid, split, …).</summary>
        public T[] Returns<T>(T[] nds) where T : NDArray
        {
            if (nds is not null)
                for (int i = 0; i < nds.Length; i++)
                    Returns(nds[i]);
            return nds;
        }

        // ---- ValueTuple egress (the shape NumPy's factorisations and modf/average/polydiv return) ----
        // A method returning `(NDArray, NDArray[, …])` has more than one egress, so the weaver (and a
        // hand-written scope) yields EACH component. A null component — an omitted `returned`/`compute_uv`
        // output — is a safe no-op. The tuple is returned unchanged (its references are re-parented, not
        // rewritten), so `return scope.Returns((q, r));` reads exactly like the single-array form. The
        // [NDScoped] weaver targets these overloads by generic arity (see ScopeWeaver.ResolveRefs).

        /// <summary>Yields both components of a two-array tuple result (e.g. <c>modf</c>, <c>polydiv</c>, <c>qr</c>, <c>eig</c>, <c>slogdet</c>, <c>average(returned)</c>).</summary>
        public (T1, T2) Returns<T1, T2>((T1, T2) tuple)
            where T1 : NDArray
            where T2 : NDArray
        {
            Returns(tuple.Item1);
            Returns(tuple.Item2);
            return tuple;
        }

        /// <summary>Yields all three components of a three-array tuple result (e.g. <c>svd</c>).</summary>
        public (T1, T2, T3) Returns<T1, T2, T3>((T1, T2, T3) tuple)
            where T1 : NDArray
            where T2 : NDArray
            where T3 : NDArray
        {
            Returns(tuple.Item1);
            Returns(tuple.Item2);
            Returns(tuple.Item3);
            return tuple;
        }

        /// <summary>Yields all four components of a four-array tuple result (e.g. <c>lstsq</c>).</summary>
        public (T1, T2, T3, T4) Returns<T1, T2, T3, T4>((T1, T2, T3, T4) tuple)
            where T1 : NDArray
            where T2 : NDArray
            where T3 : NDArray
            where T4 : NDArray
        {
            Returns(tuple.Item1);
            Returns(tuple.Item2);
            Returns(tuple.Item3);
            Returns(tuple.Item4);
            return tuple;
        }

        /// <summary>
        ///     Yields every <see cref="NDArray"/> a tuple result CARRIES, at any arity (Rest-packed
        ///     8+ included) and ANY mix — the general <see cref="ITuple"/> egress that also covers a
        ///     reference-type <see cref="System.Tuple"/>. Each component dispatches by its RUNTIME
        ///     type through the same family the weaver emits for direct returns: a bare
        ///     <see cref="NDArray"/>, an <c>NDArray[]</c> (every element), a NESTED tuple
        ///     (recursively — <c>((a, b), c)</c> yields all three), an <see cref="INDArrayCarrier"/>
        ///     struct (its <c>YieldTo</c>), and a bare <see cref="IArraySlice"/>/<see cref="UnmanagedStorage"/>
        ///     (counted-ref protection). Components carrying no NDArray (a scalar, a count, …) are
        ///     skipped; a null tuple is a no-op. This is the weaver's egress for a tuple the
        ///     strongly-typed overloads above don't cover (arity 5+, a non-NDArray component, or a
        ///     boxed/reference tuple). It indexes through <see cref="ITuple"/>, so value-type
        ///     components box — negligible on the once-per-call return path; hand-scope a hot
        ///     all-NDArray tuple through the typed overloads to avoid it.
        /// </summary>
        public ITuple Returns(ITuple tuple)
        {
            if (tuple is not null)
                for (int i = 0; i < tuple.Length; i++)
                    YieldBoxed(tuple[i]);
            return tuple;
        }

        // ---- Lower-layer buffer egress (a returned IArraySlice / UnmanagedStorage NOT wrapped in an NDArray) ----
        //
        // The scope's reclamation unit is the NDArray, which owns the ONE counted ARC reference on its
        // buffer; a bare IArraySlice / UnmanagedStorage (e.g. from GetData(), or an intermediate NDArray's
        // Storage) is an UNCOUNTED alias (see the ARC contract: only deterministic Dispose/NDScope Release
        // eagerly frees at refcount 0, "asserting no alias outlives"). So a boundary
        // method that RETURNS a bare buffer would have it freed out from under the caller the moment the
        // scope Releases the intermediate NDArray that shares it. Yielding it here takes a counted reference
        // (TryAddRef) so the scope's Release can no longer reach 0 — the buffer survives — and that reference
        // is deliberately never Released, so the block's finalizer reclaims it on unreachability,
        // the same non-deterministic backstop a bare buffer already relies on. A null buffer is a no-op.

        /// <summary>Protects a returned bare <see cref="IArraySlice"/> from this scope's reclamation of an NDArray that shares its buffer.</summary>
        public IArraySlice Returns(IArraySlice slice)
        {
            slice?.TryAddRef();
            return slice;
        }

        /// <summary>Protects a returned bare <see cref="UnmanagedStorage"/> from this scope's reclamation of an NDArray that shares its buffer.</summary>
        public UnmanagedStorage Returns(UnmanagedStorage storage)
        {
            storage?.InternalArray?.TryAddRef();
            return storage;
        }

        /// <summary>
        ///     Permanently removes <paramref name="nd"/> from whatever scope tracks it WITHOUT
        ///     re-tracking into a parent — for arrays that must outlive every scope (an array
        ///     being cached into a static / long-lived field from inside a scoped call). Must run
        ///     on the scope's owning thread (it always does: detachment happens at the caching
        ///     site, on the constructing thread). No-op for untracked arrays. Also the runtime egress
        ///     the <see cref="NDScopedExitAttribute"/> weaves at the entry of a method that RETAINS an
        ///     <see cref="NDArray"/> parameter (the callee runs inside the caller's ambient scope, so
        ///     this reaches into that scope with no call-site re-plumbing).
        /// </summary>
        public static void Detach(NDArray nd)
        {
            var s = nd?.TrackingScope;
            if (s is null)
                return;
            Debug.Assert(s._threadId == Environment.CurrentManagedThreadId,
                "NDScope.Detach must run on the thread that owns the array's scope.");
            s._tracked[nd.TrackingIndex] = null;
            nd.TrackingScope = null;
        }

        /// <summary>
        ///     Detaches every element of an <see cref="NDArray"/> array — the <c>NDArray[]</c> egress of
        ///     an <see cref="NDScopedExitAttribute"/> parameter (a callee that retains a whole tuple/list
        ///     of arrays). A null array and null elements are skipped; each element is detached exactly as
        ///     <see cref="Detach(NDArray)"/>.
        /// </summary>
        public static void Detach(NDArray[] nds)
        {
            if (nds is null)
                return;
            for (int i = 0; i < nds.Length; i++)
                Detach(nds[i]);
        }

        /// <summary>
        ///     Detaches every <see cref="NDArray"/> a tuple carries — the <c>ValueTuple</c>/<c>Tuple</c>
        ///     egress of an <see cref="NDScopedExitAttribute"/> parameter, any arity (Rest-packed 8+
        ///     included) and any component mix: bare <see cref="NDArray"/>s, whole <c>NDArray[]</c>
        ///     components, and NESTED tuples (recursively) all detach; components carrying no
        ///     NDArray are skipped, and a null tuple is a no-op. Indexing through
        ///     <see cref="ITuple"/> boxes value-type components, negligible on the once-per-call
        ///     escape path; it mirrors <see cref="Returns(ITuple)"/>.
        /// </summary>
        public static void Detach(ITuple tuple)
        {
            if (tuple is null)
                return;
            for (int i = 0; i < tuple.Length; i++)
            {
                switch (tuple[i])
                {
                    case NDArray nd:
                        Detach(nd);
                        break;
                    case NDArray[] nds:
                        Detach(nds);
                        break;
                    case ITuple nested:
                        Detach(nested);
                        break;
                }
            }
        }

        /// <summary>
        ///     Adopts <paramref name="nd"/> into the CURRENT (innermost) scope, so it is reclaimed
        ///     at that scope's exit unless yielded — the inverse of <see cref="Detach"/>. For an
        ///     array the scope did not construct: one a caller received before opening its scope
        ///     (the hot-loop pattern — attach instead of a per-result <c>using</c>), or one built
        ///     on another thread and handed over. Moves the array if some other scope tracked it
        ///     (the old registration is cleared first — an array is owned by at most ONE scope).
        ///     No-op when no scope is open or the array is already tracked here. Must run on the
        ///     thread that owns both the current scope and any previous tracking scope.
        /// </summary>
        public static void Attach(NDArray nd)
        {
            var s = Current;   // the live scope: a refused one adopts nothing (it is never disposed)
            if (nd is null || s is null || ReferenceEquals(nd.TrackingScope, s))
                return;
            var old = nd.TrackingScope;
            if (old is not null)
            {
                Debug.Assert(old._threadId == Environment.CurrentManagedThreadId,
                    "NDScope.Attach must move an array on the thread that owns its current scope.");
                old._tracked[nd.TrackingIndex] = null;   // clear the stale slot: one owner only
            }
            nd.TrackingScope = s;
            nd.TrackingIndex = s._tracked.Count;
            s._tracked.Add(nd);
        }

        /// <summary>
        ///     Keeps <paramref name="reference"/> reachable up to the point of this call: the parameter root the IL weaver
        ///     emits before every return of an <see cref="NDScopedAttribute"/> or <see cref="NDAnchoredAttribute"/>
        ///     method, so an operand the CALLER passed as a temporary cannot be collected (and its buffer pooled or freed)
        ///     while a kernel inside the call still reads it. Not meant to be called by hand: mark the method instead.
        /// </summary>
        /// <param name="reference">
        ///     The value to keep reachable: a parameter (or <c>this</c>) the weaver copied into a shadow local at method
        ///     entry. Null is allowed (an omitted optional operand) and does nothing.
        /// </param>
        /// <remarks>
        ///     <para><b>Why a scope alone does not root an operand.</b> A scope roots only the arrays it TRACKS, the ones
        ///     constructed while it is open; an operand was constructed by the caller before the scope opened, so it is
        ///     never tracked (which is what makes a passthrough safe from the scope's disposal). In optimized code the JIT
        ///     reports a parameter to the GC only up to its last use, and a method that reads an operand's raw address
        ///     (<c>a.Address</c>, <c>Storage.Address</c>) and then runs a kernel has no later use: a caller that passed a
        ///     temporary (<c>np.take(a, np.arange(n))</c>) leaves the operand reachable from nothing, so a collection
        ///     during the kernel finalizes it, its ARC reference is abandoned, and the buffer returns to the pool under
        ///     the kernel (wrong values, spurious errors, access violations). The weaver therefore copies every parameter
        ///     that can reach an <see cref="NDArray"/> into a shadow local at entry and passes each shadow to this
        ///     method before every <c>ret</c>: the shadows are live from entry to exit on every path, whatever the body
        ///     does with the parameters (a reassigned parameter keeps its ORIGINAL value rooted).</para>
        ///     <para><b>Cost.</b> None at run time beyond the shadow locals: the call inlines to
        ///     <see cref="GC.KeepAlive(object)"/>, a JIT intrinsic that emits no code and only extends the reported
        ///     lifetime of its argument.</para>
        ///     <para><b>Idempotence marker.</b> The weaver leaves a method that already calls this method untouched, so a
        ///     second weave over the same assembly adds nothing.</para>
        /// </remarks>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static void Anchor(object reference) => GC.KeepAlive(reference);

        /// <summary>
        ///     Takes the arrays over one buffer out of the scopes that are open on this thread, so that a collection shows whether
        ///     anything else reaches them: a scope holds every array until it closes, also one that nobody can use any more.
        /// </summary>
        /// <param name="owner">The buffer's owner (<see cref="IArraySlice.Owner"/>).</param>
        /// <returns>What was taken out, to be handed to <see cref="TakeBack"/> before anything else happens in the scopes; null when
        ///     none of them holds such an array.</returns>
        /// <remarks>Scopes of other threads, and the suspended one of an async method that awaits, keep what they have. An array that
        ///     was disposed inside its scope stays on the list, and holds its storage like any other.</remarks>
        [MethodImpl(MethodImplOptions.NoInlining)]
        internal static List<(NDScope Scope, int Index, GCHandle Array, bool IsCounted)> LetGoOfArraysOver(object owner)
        {
            List<(NDScope Scope, int Index, GCHandle Array, bool IsCounted)> taken = null;
            for (var s = Current; s is not null; s = s._parent)
                for (int i = 0; i < s._tracked.Count; i++)
                    if (s._tracked[i] is { } nd && ReferenceEquals(nd.Storage?.BufferOwner?.Owner, owner))
                    {
                        (taken ??= new()).Add((s, i, GCHandle.Alloc(nd, GCHandleType.Weak), !nd.IsDisposed));
                        s._tracked[i] = null;
                    }

            return taken;
        }

        /// <summary>Puts those arrays back that something else has kept.</summary>
        /// <param name="taken">What <see cref="LetGoOfArraysOver"/> gave out, or null.</param>
        /// <returns>How many are gone that had not been disposed. Their scopes cannot dispose them any more, so the caller owes the
        ///     buffer their references.</returns>
        [MethodImpl(MethodImplOptions.NoInlining)]
        internal static int TakeBack(List<(NDScope Scope, int Index, GCHandle Array, bool IsCounted)> taken)
        {
            int owed = 0;
            if (taken is null)
                return owed;
            foreach (var (scope, index, array, isCounted) in taken)
            {
                if (array.Target is NDArray nd)
                    scope._tracked[index] = nd;
                else if (isCounted)
                    owed++;
                array.Free();
            }

            return owed;
        }

        /// <summary>Disposes every tracked non-yielded array and reinstates the parent scope.</summary>
        /// <remarks>
        ///     Must run on the thread that opened the scope (or, for the weaver's seams, the thread that re-stamped it on
        ///     resumption). On any other thread it is REFUSED in every build: the scope is marked disposed so its
        ///     opening thread stops tracking into it, nothing is unlinked, freed or pooled, its tracked arrays are left
        ///     to the finalizer, and the call throws.
        /// </remarks>
        /// <exception cref="InvalidOperationException">
        ///     The call runs on a thread other than the scope's own - typically a hand-written scope held across an
        ///     <c>await</c>, whose end runs on the continuation's thread. A second call on any thread is a no-op.
        /// </exception>
        public void Dispose()
        {
            if (_disposed) return;
            // Held across an `await`, a hand-written scope reaches its end on the CONTINUATION's thread (F83 of the
            // bridge QA). Disposing it there unlinked nothing on the opening thread - its chain is [ThreadStatic] - so
            // that thread kept the scope as its current one and tracked its later arrays into it; the scope was then
            // pooled on the foreign thread, reused by the next scope opened there, and its close freed the opening
            // thread's arrays (7.0 read back as 9.0): a cross-thread use-after-free that the Debug-only assert this
            // replaces never caught in Release. So the foreign thread refuses, BEFORE anything is unlinked, freed or
            // pooled:
            //  - _disposed is set first: the opening thread skips the scope from now on (Track / Open / Attach /
            //    Current / the resume seam via SkipRefused, Returns' parent walk);
            //  - the tracked list is not touched, because the opening thread may still be appending to it: its arrays
            //    fall to the finalizer backstop, safe and merely not eager;
            //  - the scope is never pooled, so no scope opened on any thread can ever be this object again.
            // The weaver's seams re-stamp _threadId before they dispose on a resuming thread (DisposeSlot and the
            // ReturnsTask continuations), so this refuses only a scope carried across threads by hand.
            if (_threadId != Environment.CurrentManagedThreadId)
            {
                _disposed = true;
                throw new InvalidOperationException(
                    "NDScope.Dispose ran on a different thread than the one that opened the scope: a hand-written scope " +
                    "held across an 'await' ends on the continuation's thread. NumSharp refused to close it there, because " +
                    "closing it would free arrays the opening thread still uses; its arrays are left to the finalizer. " +
                    "Close the scope before the 'await' and open another after it, or mark the async method " +
                    "[NDScopedAsync], which carries one scope across awaits correctly.");
            }
            _disposed = true;

            // Unlink from the thread's scope stack. In-order disposal — the weaver's
            // try/finally and every `using` — is the fast path: this IS the innermost
            // scope, so pop to the parent (new constructions during the sweep, of which
            // there are none in Dispose paths, then track into the parent, never into us).
            // A hand-managed scope disposed OUT OF ORDER (a public IDisposable can be) is
            // spliced out of the middle of the chain instead, so t_current is never left
            // pointing at — or through — a disposed scope. A SUSPENDED scope (async
            // state-machine seam) was already unlinked, so the splice walk finds nothing
            // and the chain is untouched.
            UnlinkFromChain();
            _parent = null;

            var list = _tracked;
            for (int i = 0; i < list.Count; i++)
            {
                var nd = list[i];
                if (nd is null)
                    continue;          // yielded via Returns / Detach
                nd.TrackingScope = null;
                nd.Dispose();
            }

            list.Clear();
            if (list.Capacity > TrimCapacity)
                _tracked = new List<NDArray>(16);   // don't let one giant call pin a huge list

            if (t_pool is null)
                t_pool = this;
        }

        /// <summary>
        ///     Removes this scope from the CURRENT thread's scope chain (innermost pop, or an
        ///     out-of-order splice), leaving <c>t_current</c> never pointing at — or through — it.
        ///     Shared by <see cref="Dispose"/> and <see cref="Suspend"/>; a scope that is not in
        ///     this thread's chain at all (already suspended) is a no-op walk.
        /// </summary>
        private void UnlinkFromChain()
        {
            if (ReferenceEquals(t_current, this))
            {
                t_current = _parent;
            }
            else
            {
                for (var s = t_current; s != null; s = s._parent)
                {
                    if (ReferenceEquals(s._parent, this))
                    {
                        s._parent = _parent;
                        break;
                    }
                }
            }
        }

        // ---- State-machine seam (the weaver's async/iterator egress: [NDScopedAsync] for async
        //      methods + async iterators, [NDScoped] for synchronous iterators) --------------------
        //
        // An async method compiles to a state machine whose MoveNext runs once per synchronous
        // SEGMENT, each possibly on a different thread — so a thread-static scope cannot simply span
        // the method. The weaver therefore gives the state machine ONE scope for the WHOLE logical
        // invocation, held in a weaver-added field (the "slot"): OpenOrResume installs it at every
        // MoveNext entry, Suspend UNINSTALLS it right before the builder schedules a continuation
        // (after that call the continuation may already be running on another thread — suspending in
        // the finally would race it, which is why the seam is a pre-schedule call), and
        // DisposeSlot/ExitIterator reclaim at completion. Tracked temps thus stay ALIVE across an
        // await — an in-flight awaited callee may still be using them — and are reclaimed when the
        // async method (not the segment) finishes. These members are PUBLIC because woven consumer
        // assemblies call them cross-assembly (the same reason INDArrayCarrier is public); they are
        // weaver infrastructure, not an API to call by hand.

        /// <summary>
        ///     State-machine prologue (weaver seam): installs the invocation's scope on the current
        ///     thread — opening a fresh one into <paramref name="slot"/> on the first MoveNext, and
        ///     RE-INSTALLING the suspended one (re-stamping its owning thread; segments of one state
        ///     machine are sequenced, so the handoff is race-free) on every resumption.
        /// </summary>
        public static NDScope OpenOrResume(ref NDScope slot)
        {
            var s = slot;
            if (s is null || s._disposed)
            {
                s = Open();
                slot = s;
            }
            else
                Resume(s);

            return s;
        }

        private static void Resume(NDScope s)
        {
            s._threadId = Environment.CurrentManagedThreadId;
            s._parent = Current;   // never a refused scope (see SkipRefused)
            t_current = s;
        }

        /// <summary>
        ///     Uninstalls <paramref name="scope"/> from the current thread WITHOUT disposing it
        ///     (weaver seam): emitted immediately BEFORE the builder's
        ///     <c>Await[Unsafe]OnCompleted</c> — once that call is made the continuation may already
        ///     be resuming on another thread, so the scope must be off this thread's chain first.
        ///     Everything tracked stays alive until the state machine completes. Also the deferral
        ///     seam of <see cref="ReturnsTask{TResult}(Task{TResult})"/>. No-op for null/disposed.
        /// </summary>
        public static void Suspend(NDScope scope)
        {
            if (scope is null || scope._disposed)
                return;
            Debug.Assert(scope._threadId == Environment.CurrentManagedThreadId,
                "NDScope.Suspend must run on the thread the scope is installed on.");
            scope.UnlinkFromChain();
            scope._parent = null;
        }

        /// <summary>
        ///     State-machine completion (weaver seam): disposes the slot's scope and clears the slot
        ///     — the async SetResult/SetException exit, the iterator's final <c>false</c>, and the
        ///     iterator enumerator's <c>Dispose()</c> (mid-iteration abandonment, which may land on
        ///     a different thread than the last MoveNext; that call is sequenced after it, so the
        ///     thread stamp is re-taken rather than asserted). No-op for an empty slot.
        /// </summary>
        public static void DisposeSlot(ref NDScope slot)
        {
            var s = slot;
            if (s is null)
                return;
            slot = null;
            s._threadId = Environment.CurrentManagedThreadId;
            s.Dispose();
        }

        /// <summary>
        ///     Iterator-yield exit (weaver seam): a <c>MoveNext</c> that produced a value
        ///     (<paramref name="hasMore"/>) suspends the invocation scope for the next resumption; a
        ///     finished one disposes it. For async iterators the weaver emits this BEFORE the
        ///     promise's <c>SetResult(hasMore)</c> — the consumer can re-enter MoveNext the instant
        ///     that signal lands, so the scope must already be off this thread.
        /// </summary>
        public static void ExitIterator(ref NDScope slot, bool hasMore)
        {
            if (hasMore)
                Suspend(slot);
            else
                DisposeSlot(ref slot);
        }

        /// <summary>
        ///     Task-returning-method epilogue (weaver seam): the finally of a woven method whose
        ///     return is <c>Task</c>-like — disposes unless <see cref="ReturnsTask{TResult}(Task{TResult})"/>/
        ///     <see cref="ReturnsValueTask{TResult}(ValueTask{TResult})"/> deferred disposal to the
        ///     task's completion (the exception path never defers, so a throw still reclaims eagerly).
        /// </summary>
        public static void CloseUnlessDeferred(NDScope scope)
        {
            if (scope is not null && !scope._deferred)
                scope.Dispose();
        }

        // ---- Task-shaped egress (a NON-async method returning Task/ValueTask) ----------------------
        //
        // A synchronous method returning a task has TWO reclamation moments to reconcile: its own
        // return (where the scope would normally dispose) and the task's completion (until which an
        // in-flight callee may still be USING tracked temps passed to it — `return BarAsync(t)`).
        // A task already completed at the return is the synchronous case: yield its result now, let
        // the finally dispose. An INCOMPLETE task defers: the scope is suspended off the thread and
        // a completion continuation yields the result (so the caller never receives a reclaimed
        // array) and only then disposes — after the in-flight work is done with the temps. The
        // continuation is the only writer after the method returns, so there is no concurrent access
        // to the tracked list; a task that never completes pins the scope until the task itself is
        // collectable, whereupon the arrays fall to the ordinary finalizer backstop.

        /// <summary>
        ///     Yields a task-shaped result (weaver seam for <c>[NDScopedAsync]</c> NON-async methods
        ///     returning <see cref="Task{TResult}"/>): a completed task's result is yielded
        ///     immediately; an incomplete one defers BOTH the yield and this scope's disposal to the
        ///     task's completion. Returns the task unchanged.
        /// </summary>
        public Task<TResult> ReturnsTask<TResult>(Task<TResult> task)
        {
            if (task is null)
                return null;
            if (task.IsCompleted)
            {
                if (task.Status == TaskStatus.RanToCompletion)
                    YieldBoxed(task.Result);
                return task;
            }

            _deferred = true;
            Suspend(this);
            task.ContinueWith(static (t, state) =>
            {
                var scope = (NDScope)state;
                scope._threadId = Environment.CurrentManagedThreadId;
                if (t.Status == TaskStatus.RanToCompletion)
                    scope.YieldBoxed(t.Result);
                scope.Dispose();
            }, this, CancellationToken.None, TaskContinuationOptions.ExecuteSynchronously, TaskScheduler.Default);
            return task;
        }

        /// <summary>
        ///     Task egress without a DECLARED result (weaver seam for <c>[NDScopedAsync]</c> NON-async
        ///     methods returning bare <see cref="Task"/>): defers this scope's disposal to the
        ///     task's completion when it is still running — the in-flight work may hold tracked
        ///     temps. The runtime task may still be a <see cref="Task{TResult}"/> UP-CAST to
        ///     <c>Task</c> (<c>Task&lt;T&gt; : Task</c> is implicit, so
        ///     <c>[NDScopedAsync] Task M() =&gt; ComputeAsync();</c> compiles) — a caller can recover
        ///     that result by casting back, so a carried result is sniffed and yielded rather than
        ///     handed back disposed.
        /// </summary>
        public Task ReturnsTask(Task task)
        {
            if (task is null)
                return null;
            if (task.IsCompleted)
            {
                if (task.Status == TaskStatus.RanToCompletion)
                    YieldCarriedResult(task);
                return task;
            }

            _deferred = true;
            Suspend(this);
            task.ContinueWith(static (t, state) =>
            {
                var scope = (NDScope)state;
                scope._threadId = Environment.CurrentManagedThreadId;
                if (t.Status == TaskStatus.RanToCompletion)
                    scope.YieldCarriedResult(t);
                scope.Dispose();
            }, this, CancellationToken.None, TaskContinuationOptions.ExecuteSynchronously, TaskScheduler.Default);
            return task;
        }

        /// <summary>
        ///     Yields the result hiding inside a <see cref="Task{TResult}"/> that reached this
        ///     scope up-cast to plain <see cref="Task"/>. The result type is erased at the
        ///     call-site, so it is recovered reflectively — acceptable because this runs at most
        ///     once per plain-<c>Task</c>-declared call, and only for a generic runtime task (an
        ///     <c>async Task</c> method's internal <c>Task&lt;VoidTaskResult&gt;</c> passes through
        ///     <see cref="YieldBoxed"/> with nothing to match).
        /// </summary>
        private void YieldCarriedResult(Task task)
        {
            var t = task.GetType();
            if (!t.IsGenericType)
                return;
            var result = t.GetProperty(nameof(Task<object>.Result))?.GetValue(task);
            if (result is not null)
                YieldBoxed(result);
        }

        /// <summary>
        ///     <see cref="ValueTask{TResult}"/> egress (weaver seam). A ValueTask is single-consumption
        ///     — observing its result or registering a continuation would corrupt the caller's own
        ///     await — so the scope first <see cref="ValueTask{TResult}.Preserve"/>s it and RETURNS
        ///     THE PRESERVED task (multi-observable by contract; a plain-value or Task-backed
        ///     ValueTask preserves to itself at no cost). The preserved form is then handled exactly
        ///     like <see cref="ReturnsTask{TResult}(Task{TResult})"/>.
        /// </summary>
        public ValueTask<TResult> ReturnsValueTask<TResult>(ValueTask<TResult> task)
        {
            var preserved = task.Preserve();
            if (preserved.IsCompleted)
            {
                if (preserved.IsCompletedSuccessfully)
                    YieldBoxed(preserved.Result);
                return preserved;
            }

            ReturnsTask<TResult>(preserved.AsTask());
            return preserved;
        }

        /// <summary>Bare <see cref="ValueTask"/> egress (weaver seam) — the resultless twin of <see cref="ReturnsValueTask{TResult}(ValueTask{TResult})"/>.</summary>
        public ValueTask ReturnsValueTask(ValueTask task)
        {
            var preserved = task.Preserve();
            if (!preserved.IsCompleted)
                ReturnsTask(preserved.AsTask());
            return preserved;
        }

        /// <summary>
        ///     Late-bound egress dispatch for a task's completed result, whose static type is erased
        ///     by the time it is observable: routes to the same <c>Returns</c>/<c>YieldTo</c> family
        ///     the weaver emits for direct returns. Boxing is once-per-call on a completion path.
        /// </summary>
        internal void YieldBoxed(object value)
        {
            switch (value)
            {
                case null:
                    break;
                case NDArray nd:
                    Returns(nd);
                    break;
                case NDArray[] arr:
                    Returns(arr);
                    break;
                case NDMaskedArray masked:
                    MaskedArrayModule.Yield(this, masked);
                    break;
                case INDArrayCarrier carrier:
                    carrier.YieldTo(this);
                    break;
                case ITuple tuple:
                    Returns(tuple);
                    break;
                case IArraySlice slice:
                    Returns(slice);
                    break;
                case UnmanagedStorage storage:
                    Returns(storage);
                    break;
            }
        }
    }

    /// <summary>
    ///     Opt-in seam a tuple-standin result struct (<see cref="np.UniqueResult"/>,
    ///     <see cref="np.MeshgridResult"/>, <see cref="PolyfitResult"/>, …) implements so the
    ///     <see cref="NDScopedAttribute"/> weaver can weave a boundary method that RETURNS it:
    ///     <see cref="YieldTo"/> hands every <see cref="NDArray"/> the struct carries back to the ambient
    ///     scope (via <see cref="NDScope.Returns{T}(T)"/>), so the method's temporaries are reclaimed
    ///     while its results survive.
    /// </summary>
    /// <remarks>
    ///     Implemented EXPLICITLY (the member stays off the struct's public API); the weaver calls it
    ///     through a boxing-free constrained call at each return. The members are yielded from INSIDE the
    ///     struct rather than decomposed by the weaver because a struct's own method can read its private
    ///     fields (auto-property backing fields, <c>_grids</c>, …) while the enclosing type's woven method
    ///     cannot — the CLR grants nested→enclosing private access, not the reverse. A carrier struct
    ///     WITHOUT this interface reports build error NDW003 and must be hand-scoped.
    ///     PUBLIC because the opt-in is consumer-facing too: a project that installs the
    ///     <c>NumSharp.Build</c> package implements it on its own result structs so its
    ///     <see cref="NDScopedAttribute"/> methods can return them (and the woven cross-assembly
    ///     <c>YieldTo</c> call must pass the CLR's accessibility check).
    /// </remarks>
    public interface INDArrayCarrier
    {
        /// <summary>Yields every <see cref="NDArray"/> this carrier holds into <paramref name="scope"/>.</summary>
        void YieldTo(NDScope scope);
    }
}
