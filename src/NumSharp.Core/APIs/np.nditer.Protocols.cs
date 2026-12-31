namespace NumSharp
{
    public static partial class np
    {
        public unsafe partial class NDIterator
        {
            /// <summary>Copies the iterator and its position. The copy is closed independently.</summary>
            public NDIterator __copy__() => copy();

            /// <summary>Returns the operand count, or zero after the iterator closes.</summary>
            public int __len__() => _state == null ? 0 : _state->NOp;

            /// <summary>Advances the cursor and returns an array for one operand or an array tuple for multiple operands.</summary>
            public object __next__()
            {
                if (!MoveNext())
                    throw new StopIteration();

                NDArray[] operands = Current;
                return operands.Length == 1 ? operands[0] : (object)operands;
            }
        }
    }
}
