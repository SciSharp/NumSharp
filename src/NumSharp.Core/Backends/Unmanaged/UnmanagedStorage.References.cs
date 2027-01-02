using System;
using System.Collections.Generic;
using System.Runtime;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

// =============================================================================
// UnmanagedStorage.References.cs — whether another array still uses an array's buffer
// =============================================================================
//
// NumPy does not resize an array that a view uses, and reads that from its reference count, which CPython keeps exactly: the view
// in np.sum(a[1:]) is gone when the statement ends. NumSharp counts the arrays over a buffer as well (IArraySlice.TryAddRef), and
// Dispose, using and a scope give a reference back at once. An array that is dropped gives nothing back, because an NDArray has
// no finalizer (NDArray.cs says why). So a count of one says that nobody shares the buffer, and a larger one that somebody did.
//
// Whether somebody still does, only the garbage collector knows. It is asked by letting go: the array takes another storage, the
// open scopes of the thread forget their arrays over the buffer, and a collection shows whether anything reaches its owner. If
// something does, the array and the scopes get back what they had.
//
// WHAT THE COLLECTOR SEES. A view in a field, a list, a closure, on another thread, and in a variable that is read later. In a
// Debug build, and in a method that the JIT has not optimized yet, it also sees every temporary of a method that has not returned: a
// view that was dropped by the very method that resizes still counts there. One that was dropped by a method it called does not.
//
// NO FRAME MAY HOLD THE BUFFER. Unoptimized code keeps in its frame whatever it has loaded. So each step here that touches the
// old storage is a method of its own, is not inlined, and has returned before the collection.
// =============================================================================

namespace NumSharp.Backends
{
    public partial class UnmanagedStorage
    {
        /// <summary>
        ///     Whether another array uses the buffer of an array that owns it, which is what NumPy asks its reference count. The
        ///     count answers when nobody has shared the buffer. When somebody has, a collection answers, and the array's elements
        ///     move to a new buffer if the old one turns out to be nobody else's.
        /// </summary>
        /// <param name="self">The array. It keeps its values and its layout; its address may change.</param>
        /// <returns>True while a view or another array over the buffer is reached by anything but an open scope of this thread. For a slice
        ///     from outside the library the count alone answers.</returns>
        /// <remarks>For a caller that must know before it does anything else. <see cref="Resize"/> itself has a new buffer to offer
        ///     and calls <see cref="TryExchange"/>, which saves the copy.</remarks>
        internal static bool IsUsedByAnotherArray(NDArray self)
            => CountsAnother(self) && !TryExchange(self, CopyOf(self));

        /// <summary>Whether the count of an array's buffer says that something besides the array took a reference and did not give it
        ///     back.</summary>
        /// <param name="self">The array.</param>
        /// <returns>False when nobody shares the buffer. True proves nothing: a view that was dropped still counts.</returns>
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static bool CountsAnother(NDArray self) => !self.Storage.InternalArray.IsUniquelyReferenced;

        /// <summary>A copy of an array's elements in the array's own layout.</summary>
        /// <param name="self">The array, contiguous in one order or the other.</param>
        /// <returns>The storage, with one reference counted for the array that takes it over.</returns>
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static UnmanagedStorage CopyOf(NDArray self)
        {
            var shape = self.Shape;
            char order = MemoryOrderOf(shape);
            long bytes = self.size * self.Storage.ItemBytes;
            return Reallocated(self, shape.dimensions, self.size, order, bytes, bytes);
        }

        /// <summary>
        ///     Gives an array another storage, unless something else still uses the buffer it has.
        /// </summary>
        /// <param name="self">The array.</param>
        /// <param name="replacement">The storage it is offered, with one reference counted for it. When the array does not take it, that
        ///     reference is given back here.</param>
        /// <returns>True when the array has the new storage; the old buffer then goes to its finalizer. False when it has its old one
        ///     back.</returns>
        /// <remarks>
        ///     <para><b>Cost.</b> It collects the generation that the buffer's owner is in, a tenth of a millisecond or a few for a young
        ///     one, and the whole heap when the owner is old or still reached after that: 14 to 60 ms beside a million live objects.
        ///     So ask the count first (<see cref="CountsAnother"/>).</para>
        ///     <para><b>Other threads.</b> They stop for the collection. One that used the array meanwhile would see the
        ///     replacement; a resize has never been safe beside a reader.</para>
        /// </remarks>
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static bool TryExchange(NDArray self, UnmanagedStorage replacement)
        {
            if (!LetGo(self, replacement, out var owner, out var old, out var inScopes))
            {
                replacement.InternalArray.Release();
                return false;
            }

            int generation = GenerationOf(owner);
            GC.Collect(generation, GCCollectionMode.Forced, blocking: true);
            // A dropped view in an older generation than the owner's keeps it through a collection of the younger ones.
            if (generation < GC.MaxGeneration && IsReached(owner))
                GC.Collect(GC.MaxGeneration, GCCollectionMode.Forced, blocking: true);

            bool isUsed = TryTakeBack(self, replacement, owner, old, NDScope.TakeBack(inScopes));
            owner.Free();
            old.Dispose();
            return !isUsed;
        }

        /// <summary>Puts the replacement in place and lets go of the old storage, keeping only what does not keep it alive.</summary>
        /// <param name="self">The array.</param>
        /// <param name="replacement">Its new storage.</param>
        /// <param name="owner">Receives a weak handle to the owner of the old buffer. It is empty from the collection on that finds
        ///     nothing that reaches the owner, before its finalizer runs.</param>
        /// <param name="old">Receives the old storage, which does not outlive the owner. (Nor does it say when that is gone: such a
        ///     handle holds a finalizable object until its finalizer has run.)</param>
        /// <param name="inScopes">Receives what the open scopes of this thread held over the buffer; null for nothing.</param>
        /// <returns>False, with nothing changed, for a slice from outside the library, whose owner is not known.</returns>
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static bool LetGo(NDArray self, UnmanagedStorage replacement, out GCHandle owner, out DependentHandle old,
            out List<(NDScope Scope, int Index, GCHandle Array, bool IsCounted)> inScopes)
        {
            (owner, old, inScopes) = (default, default, null);
            var storage = self.Storage;
            if (storage.InternalArray.Owner is not { } ownerOfOld)
                return false;
            owner = GCHandle.Alloc(ownerOfOld, GCHandleType.Weak);
            old = new DependentHandle(ownerOfOld, storage);
            self.Storage = replacement;
            inScopes = NDScope.LetGoOfArraysOver(ownerOfOld);
            return true;
        }

        /// <summary>Gives an array the storage back that it had, if something still uses it.</summary>
        /// <param name="self">The array.</param>
        /// <param name="replacement">The storage it was offered; its reference is given back when the array does not keep it.</param>
        /// <param name="owner">What <see cref="LetGo"/> gave out: the owner of the old buffer.</param>
        /// <param name="old">Likewise, the old storage.</param>
        /// <param name="owed">How many arrays over the buffer only the scopes of this thread held. They are gone, so nobody else gives
        ///     their references back.</param>
        /// <returns>False when nothing uses it: the array keeps the replacement.</returns>
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static bool TryTakeBack(NDArray self, UnmanagedStorage replacement, GCHandle owner, DependentHandle old, int owed)
        {
            // Held first and looked at second. From here on this frame keeps the storage and the storage its owner, so an owner that is
            // still reached stays so, whatever another thread lets go of meanwhile.
            var storage = (UnmanagedStorage)old.Dependent;
            if (owner.Target is null)
                return false;
            self.Storage = storage;
            replacement.InternalArray.Release();
            // Never the last one: the array's own is still counted.
            for (; owed > 0; owed--)
                storage.InternalArray.Release();
            return true;
        }

        /// <summary>The generation of a weak handle's object.</summary>
        /// <param name="owner">The handle.</param>
        /// <returns>The generation; 0 for an object that is gone.</returns>
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static int GenerationOf(GCHandle owner) => owner.Target is { } target ? GC.GetGeneration(target) : 0;

        /// <summary>Whether something still reaches a weak handle's object.</summary>
        /// <param name="owner">The handle.</param>
        /// <returns>True while it does. No reference to the object is left on the caller's stack.</returns>
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static bool IsReached(GCHandle owner) => owner.Target is not null;
    }
}
