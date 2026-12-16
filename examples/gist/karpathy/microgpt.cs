// The most atomic way to train and run inference for a GPT in C# with NumSharp.
// This file is the complete algorithm.
// Everything else is just efficiency.
//
// @karpathy's microgpt.py (https://gist.github.com/karpathy/8627fe009c40f57531cb18360106ce95, raw file f42a9440,
// sha256 d47d88c2...), statement for statement, with one change: a Value holds an NDArray (a vector or a matrix), so one
// node does the work of a list of scalar nodes. Run from this folder, `dotnet run microgpt.cs` prints what
// `python microgpt.py` prints, byte for byte (microgpt-output.txt; input.txt is makemore's names.txt).
#:project ../../../src/NumSharp.Core
#:property PublishAot=false
#:property InvariantGlobalization=true

using NumSharp;     // import numpy as np
using static Value; // sum, stack, concat: Python's built-in sum, and lists of Values made into one Value

var random = new PythonRandom(); // random.seed, random.choices, random.gauss, random.shuffle
random.seed(42); // Let there be order among chaos

// Let there be a Dataset `docs`: List<string> of documents (e.g. a list of names)
if (!File.Exists("input.txt"))
{
    var names_url = "https://raw.githubusercontent.com/karpathy/makemore/988aa59/names.txt";
    File.WriteAllBytes("input.txt", await new HttpClient().GetByteArrayAsync(names_url));
}
var docs = File.ReadLines("input.txt").Where(line => line.Trim() != "").Select(line => line.Trim()).ToList();
random.shuffle(docs);
Console.WriteLine($"num docs: {docs.Count}");

// Let there be a Tokenizer to translate strings to sequences of integers ("tokens") and back
var uchars = string.Concat(docs).Distinct().Order().ToList(); // unique characters in the dataset become token ids 0..n-1
var BOS = uchars.Count; // token id for a special Beginning of Sequence (BOS) token
var vocab_size = uchars.Count + 1; // total number of unique tokens, +1 is for BOS
Console.WriteLine($"vocab size: {vocab_size}");

// Let there be Autograd to recursively apply the chain rule through a computation graph
// (class Value is at the end of the file: C# declares types after the top-level statements)

// Initialize the parameters, to store the knowledge of the model
var n_layer = 1;     // depth of the transformer neural network (number of layers)
var n_embd = 16;     // width of the network (embedding dimension)
var block_size = 16; // maximum context length of the attention window (note: the longest name is 15 characters)
var n_head = 4;      // number of attention heads
var head_dim = n_embd / n_head; // derived dimension of each head
var matrix = (int nout, int nin, double std = 0.08) => new Value(np.array(Enumerable.Range(0, nout * nin).Select(_ => random.gauss(0, std)).ToArray()).reshape(nout, nin));
var state_dict = new Dictionary<string, Value> { ["wte"] = matrix(vocab_size, n_embd), ["wpe"] = matrix(block_size, n_embd), ["lm_head"] = matrix(vocab_size, n_embd) };
for (int i = 0; i < n_layer; i++)
{
    state_dict[$"layer{i}.attn_wq"] = matrix(n_embd, n_embd);
    state_dict[$"layer{i}.attn_wk"] = matrix(n_embd, n_embd);
    state_dict[$"layer{i}.attn_wv"] = matrix(n_embd, n_embd);
    state_dict[$"layer{i}.attn_wo"] = matrix(n_embd, n_embd);
    state_dict[$"layer{i}.mlp_fc1"] = matrix(4 * n_embd, n_embd);
    state_dict[$"layer{i}.mlp_fc2"] = matrix(n_embd, 4 * n_embd);
}
var @params = state_dict.Values.ToList(); // the parameter matrices, a Value each where his list holds a Value per number
Console.WriteLine($"num params: {@params.Sum(p => p.data.size)}");

// Define the model architecture: a function mapping tokens and parameters to logits over what comes next
// Follow GPT-2, blessed among the GPTs, with minor differences: layernorm -> rmsnorm, no biases, GeLU -> ReLU
Value linear(Value x, Value w)
{
    return w.matmul(x);
}

Value softmax(Value logits)
{
    var max_val = np.max(logits.data);
    var exps = (logits - max_val).exp();
    var total = exps.sum();
    return exps / total;
}

Value rmsnorm(Value x)
{
    var ms = (x * x).sum() / x.data.size;
    var scale = (ms + 1e-5).pow(-0.5);
    return x * scale;
}

Value gpt(int token_id, int pos_id, List<List<Value>> keys, List<List<Value>> values)
{
    var tok_emb = state_dict["wte"][token_id]; // token embedding
    var pos_emb = state_dict["wpe"][pos_id]; // position embedding
    var x = tok_emb + pos_emb; // joint token and position embedding
    x = rmsnorm(x); // note: not redundant due to backward pass via the residual connection

    for (int li = 0; li < n_layer; li++)
    {
        // 1) Multi-head Attention block
        var x_residual = x;
        x = rmsnorm(x);
        var q = linear(x, state_dict[$"layer{li}.attn_wq"]);
        var k = linear(x, state_dict[$"layer{li}.attn_wk"]);
        var v = linear(x, state_dict[$"layer{li}.attn_wv"]);
        keys[li].Add(k);
        values[li].Add(v);
        var x_attn = new List<Value>();
        for (int h = 0; h < n_head; h++)
        {
            var hs = h * head_dim;
            var q_h = q[hs..(hs + head_dim)];
            var k_h = stack(keys[li].Select(ki => ki[hs..(hs + head_dim)]));
            var v_h = stack(values[li].Select(vi => vi[hs..(hs + head_dim)]));
            var attn_logits = k_h.matmul(q_h) / Math.Pow(head_dim, 0.5);
            var attn_weights = softmax(attn_logits);
            var head_out = attn_weights.matmul(v_h);
            x_attn.Add(head_out);
        }
        x = linear(concat(x_attn), state_dict[$"layer{li}.attn_wo"]);
        x = x + x_residual;
        // 2) MLP block
        x_residual = x;
        x = rmsnorm(x);
        x = linear(x, state_dict[$"layer{li}.mlp_fc1"]);
        x = x.relu();
        x = linear(x, state_dict[$"layer{li}.mlp_fc2"]);
        x = x + x_residual;
    }

    var logits = linear(x, state_dict["lm_head"]);
    return logits;
}

// Let there be Adam, the blessed optimizer and its buffers
var (learning_rate, beta1, beta2, eps_adam) = (0.01, 0.85, 0.99, 1e-8);
var m = @params.Select(p => np.zeros_like(p.data)).ToList(); // first moment buffer
var v = @params.Select(p => np.zeros_like(p.data)).ToList(); // second moment buffer

// Repeat in sequence
var num_steps = 1000; // number of training steps
for (int step = 0; step < num_steps; step++)
{

    // Take single document, tokenize it, surround it with BOS special token on both sides
    var doc = docs[step % docs.Count];
    List<int> tokens = [BOS, .. doc.Select(ch => uchars.IndexOf(ch)), BOS];
    var n = Math.Min(block_size, tokens.Count - 1);

    // Forward the token sequence through the model, building up the computation graph all the way to the loss
    var (keys, values) = (Enumerable.Range(0, n_layer).Select(_ => new List<Value>()).ToList(), Enumerable.Range(0, n_layer).Select(_ => new List<Value>()).ToList());
    var losses = new List<Value>();
    for (int pos_id = 0; pos_id < n; pos_id++)
    {
        var (token_id, target_id) = (tokens[pos_id], tokens[pos_id + 1]);
        var logits = gpt(token_id, pos_id, keys, values);
        var probs = softmax(logits);
        var loss_t = -probs[target_id].log();
        losses.Add(loss_t);
    }
    var loss = (1.0 / n) * sum(losses); // final average loss over the document sequence. May yours be low.

    // Backward the loss, calculating the gradients with respect to all model parameters
    loss.backward();

    // Adam optimizer update: update the model parameters based on the corresponding gradients
    var lr_t = learning_rate * (1 - (double)step / num_steps); // linear learning rate decay
    foreach (var (i, p) in @params.Index())
    {
        m[i] = beta1 * m[i] + (1 - beta1) * p.grad;
        v[i] = beta2 * v[i] + (1 - beta2) * np.power(p.grad, 2);
        var m_hat = m[i] / (1 - Math.Pow(beta1, step + 1));
        var v_hat = v[i] / (1 - Math.Pow(beta2, step + 1));
        p.data -= lr_t * m_hat / (np.power(v_hat, 0.5) + eps_adam);
        p.grad = 0;
    }

    Console.Write($"step {step + 1,4} / {num_steps,4} | loss {loss.data.item<double>():F4}\r");
}

// Inference: may the model babble back to us
var temperature = 0.5; // in (0, 1], control the "creativity" of generated text, low to high
Console.WriteLine("\n--- inference (new, hallucinated names) ---");
for (int sample_idx = 0; sample_idx < 20; sample_idx++)
{
    var (keys, values) = (Enumerable.Range(0, n_layer).Select(_ => new List<Value>()).ToList(), Enumerable.Range(0, n_layer).Select(_ => new List<Value>()).ToList());
    var token_id = BOS;
    var sample = new List<char>();
    for (int pos_id = 0; pos_id < block_size; pos_id++)
    {
        var logits = gpt(token_id, pos_id, keys, values);
        var probs = softmax(logits / temperature);
        token_id = random.choices(Enumerable.Range(0, vocab_size).ToList(), weights: [.. probs.data.ToArray<double>()])[0];
        if (token_id == BOS)
        {
            break;
        }
        sample.Add(uchars[token_id]);
    }
    Console.WriteLine($"sample {sample_idx + 1,2}: {string.Concat(sample)}");
}

// Let there be Autograd to recursively apply the chain rule through a computation graph
class Value(NDArray data, Value[]? children = null, Func<NDArray, NDArray>[]? local_grads = null)
{
    public NDArray data = data;                                         // array value of this node calculated during forward pass
    public NDArray grad = 0.0;                                          // derivative of the loss w.r.t. this node, calculated in backward pass
    readonly Value[] _children = children ?? [];                        // children of this node in the computation graph
    readonly Func<NDArray, NDArray>[] _local_grads = local_grads ?? []; // local derivative of this node w.r.t. its children, applied to its grad

    public static Value operator +(Value self, Value other) => new(self.data + other.data, [self, other], [g => fit(g, self), g => fit(g, other)]);
    public static Value operator *(Value self, Value other) => new(self.data * other.data, [self, other], [g => fit(other.data * g, self), g => fit(self.data * g, other)]);

    public Value pow(double other) => new(np.power(data, other), [this], [g => other * np.power(data, other - 1) * g]);
    public Value log() => new(np.log(data), [this], [g => 1 / data * g]);
    public Value exp() => new(np.exp(data), [this], [g => np.exp(data) * g]);
    public Value relu() => new(np.maximum(data, 0.0), [this], [g => (data > 0) * g]);
    public static Value operator -(Value self) => self * -1;
    public static Value operator +(Value self, NDArray other) => self + new Value(other);
    public static Value operator +(NDArray other, Value self) => self + other;
    public static Value operator -(Value self, Value other) => self + (-other);
    public static Value operator -(Value self, NDArray other) => self + (-other);
    public static Value operator -(NDArray other, Value self) => other + (-self);
    public static Value operator *(Value self, NDArray other) => self * new Value(other);
    public static Value operator *(NDArray other, Value self) => self * other;
    public static Value operator /(Value self, Value other) => self * other.pow(-1);
    public static Value operator /(Value self, NDArray other) => self * np.power(other, -1.0);
    public static Value operator /(NDArray other, Value self) => other * self.pow(-1);

    /// <summary>
    ///     The vector forms of microgpt.py's list comprehensions over rows: <c>linear</c>'s
    ///     <c>[sum(wi * xi ...) for wo in w]</c> (a matrix times a vector) and attention's
    ///     <c>[sum(attn_weights[t] * v_h[t][j] ...) for j ...]</c> (a vector times a matrix).
    /// </summary>
    /// <param name="other">The right operand: a vector when this node is a matrix, a matrix when it is a vector.</param>
    /// <returns>The product vector, with each operand's share of the gradient as its local derivative.</returns>
    /// <exception cref="ArgumentException">Neither shape pair above (only these two occur in the model).</exception>
    public Value matmul(Value other)
    {
        if (data.ndim == 2 && other.data.ndim == 1)
        {
            // (m, k) @ (k,): d/dA = outer(g, b), d/db = A.T @ g.
            return new(np.matmul(data, other.data), [this, other], [g => np.outer(g, other.data), g => np.matmul(data.T, g)]);
        }
        if (data.ndim == 1 && other.data.ndim == 2)
        {
            // (t,) @ (t, k): d/da = B @ g, d/dB = outer(a, g).
            return new(np.matmul(data, other.data), [this, other], [g => np.matmul(other.data, g), g => np.outer(data, g)]);
        }
        throw new ArgumentException("matmul takes a matrix and a vector, in either order");
    }

    /// <summary>Python's <c>w[i]</c>: row <paramref name="i"/> of a matrix, element <paramref name="i"/> of a vector.</summary>
    /// <param name="i">The row or element.</param>
    /// <returns>A node whose gradient lands back in that row or element only.</returns>
    public Value this[int i] => new(data[i], [this], [g => { var full = np.zeros_like(data); full[i] = g; return full; }]);

    /// <summary>Python's <c>x[a:b]</c> on a vector (the heads' slices of q, k and v).</summary>
    /// <param name="r">A range of non-negative bounds.</param>
    /// <returns>A node whose gradient lands back in that slice only.</returns>
    public Value this[Range r] => new(data[$"{r.Start.Value}:{r.End.Value}"], [this], [g => { var full = np.zeros_like(data); full[$"{r.Start.Value}:{r.End.Value}"] = g; return full; }]);

    /// <summary>Python's <c>sum(...)</c> over this vector's elements, as one scalar node.</summary>
    /// <returns>A 0-d node; its gradient flows back to every element unchanged.</returns>
    public Value sum() => new(np.sum(data), [this], [g => g * np.ones_like(data)]);

    public void backward()
    {
        var topo = new List<Value>();
        var visited = new HashSet<Value>();
        void build_topo(Value v)
        {
            if (!visited.Contains(v))
            {
                visited.Add(v);
                foreach (var child in v._children)
                {
                    build_topo(child);
                }
                topo.Add(v);
            }
        }
        build_topo(this);
        grad = 1.0;
        foreach (var v in Enumerable.Reverse(topo))
        {
            foreach (var (child, local_grad) in v._children.Zip(v._local_grads))
            {
                child.grad += local_grad(v.grad);
            }
        }
    }

    /// <summary>Folds a gradient back to an operand's shape: a 0-d operand that broadcast receives the sum.</summary>
    /// <param name="g">The gradient in the result's shape.</param>
    /// <param name="operand">The operand it flows to.</param>
    /// <returns><paramref name="g"/>, or its total when <paramref name="operand"/> is a scalar and <paramref name="g"/> is not.</returns>
    static NDArray fit(NDArray g, Value operand) => operand.data.ndim == 0 && g.ndim != 0 ? np.sum(g) : g;

    /// <summary>
    ///     Python's built-in <c>sum</c> over Values: it starts from the integer 0, so the first item goes through
    ///     <c>__radd__</c> (<c>item + Value(0)</c>) and every later one through <c>__add__</c>, left to right.
    /// </summary>
    /// <param name="items">The Values to add, enumerated once; at least one.</param>
    /// <returns>The node of the last addition.</returns>
    /// <exception cref="InvalidOperationException"><paramref name="items"/> is empty.</exception>
    public static Value sum(IEnumerable<Value> items)
    {
        Value? total = null;
        foreach (var item in items)
        {
            total = total is null ? 0.0 + item : total + item;
        }
        return total ?? throw new InvalidOperationException("sum() of no Values");
    }

    /// <summary>A list of equal-length vectors as the rows of one matrix (the heads' <c>k_h</c> and <c>v_h</c> lists).</summary>
    /// <param name="items">The row vectors, in order.</param>
    /// <returns>A matrix node; row <c>t</c> of its gradient flows back to vector <c>t</c>.</returns>
    public static Value stack(IEnumerable<Value> items)
    {
        var rows = items.ToArray();
        return new(np.stack(rows.Select(r => r.data).ToArray()), rows, [.. rows.Select((_, t) => (Func<NDArray, NDArray>)(g => g[t]))]);
    }

    /// <summary>Vectors joined end to end (<c>x_attn.extend(head_out)</c> for each head).</summary>
    /// <param name="items">The vectors, in order.</param>
    /// <returns>One vector node; each part's slice of its gradient flows back to that part.</returns>
    public static Value concat(IEnumerable<Value> items)
    {
        var parts = items.ToArray();
        var starts = new long[parts.Length + 1];
        for (int j = 0; j < parts.Length; j++)
        {
            starts[j + 1] = starts[j] + parts[j].data.size;
        }
        return new(np.concatenate(parts.Select(p => p.data).ToArray()), parts, [.. parts.Select((_, j) => (Func<NDArray, NDArray>)(g => g[$"{starts[j]}:{starts[j + 1]}"]))]);
    }
}

/// <summary>
///     CPython 3.12's <c>random</c> module, the four functions microgpt.py calls (<c>seed</c>, <c>shuffle</c>,
///     <c>gauss</c>, <c>choices</c>), drawing the numbers Python draws for the same seed.
/// </summary>
/// <remarks>
///     CPython's generator is the Mersenne Twister MT19937, which is NumPy's legacy engine too, so NumSharp's
///     <see cref="MT19937"/> supplies the 32-bit words: <c>random.seed(42)</c> seeds it with <c>init_by_array([42])</c>,
///     which NumPy calls legacy seeding by array. Everything above the words is ported statement by statement from
///     <c>Lib/random.py</c> and <c>Modules/_randommodule.c</c>; one draw more or less anywhere changes every name the
///     model samples afterwards.
/// </remarks>
sealed class PythonRandom
{
    /// <summary>The word source; its state is the whole state of Python's generator.</summary>
    readonly MT19937 _mt = np.random.MT19937();

    /// <summary>The next words of the stream, read one twist (624 words) at a time.</summary>
    ulong[] _words = [];

    /// <summary>Index of the next unread word in <see cref="_words"/>.</summary>
    int _next;

    /// <summary>The second Box–Muller value, kept for the next <see cref="gauss"/> call (Python's <c>gauss_next</c>).</summary>
    double? _gauss_next;

    /// <summary>Python's <c>random.seed(a)</c> for a non-negative integer below 2**32.</summary>
    /// <param name="a">The seed; CPython splits its absolute value into 32-bit words, one word here.</param>
    /// <remarks>Also forgets the cached Gaussian, as <c>Random.seed</c> does.</remarks>
    public void seed(uint a)
    {
        _mt._legacy_seeding(new[] { a });
        _words = [];
        _next = 0;
        _gauss_next = null;
    }

    /// <summary>One tempered 32-bit word (CPython's <c>genrand_uint32</c>).</summary>
    /// <returns>The next word of the stream.</returns>
    /// <remarks>
    ///     Python consumes whole words in stream order, so taking them from NumSharp a twist at a time and handing them
    ///     out in order is the same stream; it only saves one 0-d array per word.
    /// </remarks>
    uint genrand_uint32()
    {
        if (_next == _words.Length)
        {
            using var raw = _mt.random_raw(new Shape(624));
            _words = raw.ToArray<ulong>();
            _next = 0;
        }
        return (uint)_words[_next++];
    }

    /// <summary>Python's <c>random.random()</c>: 53 bits from two words, in <c>[0, 1)</c>.</summary>
    /// <returns><c>(a*67108864.0+b)*(1.0/9007199254740992.0)</c> with <c>a</c> the first word's top 27 bits.</returns>
    public double random()
    {
        var a = genrand_uint32() >> 5;
        var b = genrand_uint32() >> 6;
        return (a * 67108864.0 + b) * (1.0 / 9007199254740992.0);
    }

    /// <summary>Python's <c>getrandbits(k)</c> for <c>0 &lt; k &lt;= 32</c>: the top <paramref name="k"/> bits of one word.</summary>
    /// <param name="k">Bit count, 1 to 32 (every caller here passes <c>n.bit_length()</c> of a list length).</param>
    /// <returns>A value in <c>[0, 2**k)</c>.</returns>
    long getrandbits(int k) => genrand_uint32() >> (32 - k);

    /// <summary>Python's <c>_randbelow_with_getrandbits(n)</c>: rejection sampling on <c>n.bit_length()</c> bits.</summary>
    /// <param name="n">The exclusive bound, at least 1.</param>
    /// <returns>A value in <c>[0, n)</c>; every rejected draw still consumes a word, as in Python.</returns>
    int _randbelow(int n)
    {
        var k = 32 - System.Numerics.BitOperations.LeadingZeroCount((uint)n);
        var r = getrandbits(k);
        while (r >= n)
        {
            r = getrandbits(k);
        }
        return (int)r;
    }

    /// <summary>Python's <c>random.shuffle(x)</c>: Fisher–Yates from the last element down.</summary>
    /// <typeparam name="T">The element type.</typeparam>
    /// <param name="x">The list, shuffled in place.</param>
    public void shuffle<T>(List<T> x)
    {
        for (int i = x.Count - 1; i >= 1; i--)
        {
            // pick an element in x[:i+1] with which to exchange x[i]
            var j = _randbelow(i + 1);
            (x[i], x[j]) = (x[j], x[i]);
        }
    }

    /// <summary>Python's <c>random.gauss(mu, sigma)</c>: Box–Muller, two values per two uniforms, the second cached.</summary>
    /// <param name="mu">The mean.</param>
    /// <param name="sigma">The standard deviation.</param>
    /// <returns><c>mu + z * sigma</c> for a standard normal <c>z</c>.</returns>
    /// <remarks>Uses <see cref="Math.Cos"/>, <see cref="Math.Sin"/> and <see cref="Math.Log"/>, the C runtime's functions Python calls too.</remarks>
    public double gauss(double mu = 0.0, double sigma = 1.0)
    {
        var z = _gauss_next;
        _gauss_next = null;
        if (z is null)
        {
            var x2pi = random() * (2.0 * Math.PI);
            var g2rad = Math.Sqrt(-2.0 * Math.Log(1.0 - random()));
            z = Math.Cos(x2pi) * g2rad;
            _gauss_next = Math.Sin(x2pi) * g2rad;
        }
        return mu + z.Value * sigma;
    }

    /// <summary>Python's <c>random.choices(population, weights=weights, k=k)</c>.</summary>
    /// <typeparam name="T">The element type.</typeparam>
    /// <param name="population">The candidates.</param>
    /// <param name="weights">One relative weight per candidate, accumulated left to right as <c>itertools.accumulate</c> does.</param>
    /// <param name="k">How many draws.</param>
    /// <returns><paramref name="k"/> candidates, each found by <c>bisect_right(cum_weights, random() * total, 0, n - 1)</c>.</returns>
    /// <exception cref="ArgumentException">The weights do not match the population, or their total is not a positive finite number (Python's ValueError).</exception>
    public List<T> choices<T>(List<T> population, List<double> weights, int k = 1)
    {
        var n = population.Count;
        var cum_weights = new List<double>(weights.Count);
        foreach (var w in weights)
        {
            cum_weights.Add(cum_weights.Count == 0 ? w : cum_weights[^1] + w);
        }
        if (cum_weights.Count != n)
        {
            throw new ArgumentException("The number of weights does not match the population");
        }
        var total = cum_weights[^1] + 0.0;
        if (!(total > 0.0) || !double.IsFinite(total))
        {
            throw new ArgumentException("Total of weights must be greater than zero and finite");
        }
        var hi = n - 1;
        var result = new List<T>(k);
        for (int i = 0; i < k; i++)
        {
            // bisect.bisect_right over cum_weights[0:hi]: the first index whose cumulative weight exceeds the draw.
            var x = random() * total;
            int lo = 0, high = hi;
            while (lo < high)
            {
                var mid = (lo + high) / 2;
                if (x < cum_weights[mid])
                {
                    high = mid;
                }
                else
                {
                    lo = mid + 1;
                }
            }
            result.Add(population[lo]);
        }
        return result;
    }
}
