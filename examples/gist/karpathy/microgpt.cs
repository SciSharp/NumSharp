// The most atomic way to train and run inference for a GPT in C# with NumSharp.
// This file is the complete algorithm.
// Everything else is just efficiency.
//
// @karpathy, https://gist.github.com/karpathy/8627fe009c40f57531cb18360106ce95
#:project ../../../src/NumSharp.Core
#:property PublishAot=false
#:property InvariantGlobalization=true

using NumSharp;
using static Value; // sum, stack, concat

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
var @params = state_dict.Values.ToList();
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
partial class Value(NDArray data, Value[]? children = null, Func<NDArray, NDArray>[]? local_grads = null)
{
    public NDArray data = data;                                         // array value of this node calculated during forward pass
    public NDArray grad = 0.0;                                          // derivative of the loss w.r.t. this node, calculated in backward pass
    readonly Value[] _children = children ?? [];                        // children of this node in the computation graph
    readonly Func<NDArray, NDArray>[] _local_grads = local_grads ?? []; // local derivative of this node w.r.t. its children, as a function of its grad

    public static Value operator +(Value self, Value other) => new(self.data + other.data, [self, other], [g => fit(g, self), g => fit(g, other)]);
    public static Value operator +(Value self, NDArray other) => self + new Value(other);

    public static Value operator *(Value self, Value other) => new(self.data * other.data, [self, other], [g => fit(other.data * g, self), g => fit(self.data * g, other)]);
    public static Value operator *(Value self, NDArray other) => self * new Value(other);

    public Value pow(double other) => new(np.power(data, other), [this], [g => other * np.power(data, other - 1) * g]);
    public Value log() => new(np.log(data), [this], [g => 1 / data * g]);
    public Value exp() => new(np.exp(data), [this], [g => np.exp(data) * g]);
    public Value relu() => new(np.maximum(data, 0.0), [this], [g => (data > 0) * g]);
    public static Value operator -(Value self) => self * -1;
    public static Value operator +(NDArray other, Value self) => self + other;
    public static Value operator -(Value self, Value other) => self + (-other);
    public static Value operator -(Value self, NDArray other) => self + (-other);
    public static Value operator -(NDArray other, Value self) => other + (-self);
    public static Value operator *(NDArray other, Value self) => self * other;
    public static Value operator /(Value self, Value other) => self * other.pow(-1);
    public static Value operator /(Value self, NDArray other) => self * np.power(other, -1.0);
    public static Value operator /(NDArray other, Value self) => other * self.pow(-1);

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
}

// Only in C#: the vector forms of his per-number list comprehensions, and Python's built-in sum
partial class Value
{
    public Value matmul(Value other)
    {
        if (data.ndim == 2 && other.data.ndim == 1)
        {
            // (m, k) @ (k,): d/dA = outer(g, b), d/db = A.T @ g
            return new(np.matmul(data, other.data), [this, other], [g => np.outer(g, other.data), g => np.matmul(data.T, g)]);
        }
        if (data.ndim == 1 && other.data.ndim == 2)
        {
            // (t,) @ (t, k): d/da = B @ g, d/dB = outer(a, g)
            return new(np.matmul(data, other.data), [this, other], [g => np.matmul(other.data, g), g => np.outer(data, g)]);
        }
        throw new ArgumentException("matmul takes a matrix and a vector, in either order");
    }

    public Value this[int i] => new(data[i], [this], [g => { var full = np.zeros_like(data); full[i] = g; return full; }]);

    public Value this[Range r] => new(data[$"{r.Start.Value}:{r.End.Value}"], [this], [g => { var full = np.zeros_like(data); full[$"{r.Start.Value}:{r.End.Value}"] = g; return full; }]);

    public Value sum() => new(np.sum(data), [this], [g => g * np.ones_like(data)]);

    // a 0-d operand that was broadcast gets the gradient's sum
    static NDArray fit(NDArray g, Value operand) => operand.data.ndim == 0 && g.ndim != 0 ? np.sum(g) : g;

    // Python's sum: 0 + the first item, then left to right
    public static Value sum(IEnumerable<Value> items)
    {
        Value? total = null;
        foreach (var item in items)
        {
            total = total is null ? 0.0 + item : total + item;
        }
        return total ?? throw new InvalidOperationException("sum() of no Values");
    }

    public static Value stack(IEnumerable<Value> items)
    {
        var rows = items.ToArray();
        return new(np.stack(rows.Select(r => r.data).ToArray()), rows, [.. rows.Select((_, t) => (Func<NDArray, NDArray>)(g => g[t]))]);
    }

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

// Only in C#: CPython 3.12's random (seed, shuffle, gauss, choices), drawing the numbers Python draws for the same seed.
// Its words come from NumSharp's MT19937, which Python seeds the same way (init_by_array).
sealed class PythonRandom
{
    readonly MT19937 _mt = np.random.MT19937();
    ulong[] _words = [];
    int _next;
    double? _gauss_next;

    public void seed(uint a)
    {
        _mt._legacy_seeding(new[] { a });
        _words = [];
        _next = 0;
        _gauss_next = null;
    }

    // Python takes whole words in stream order, so reading them a twist (624) at a time gives the same stream.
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

    public double random()
    {
        var a = genrand_uint32() >> 5;
        var b = genrand_uint32() >> 6;
        return (a * 67108864.0 + b) * (1.0 / 9007199254740992.0);
    }

    long getrandbits(int k) => genrand_uint32() >> (32 - k);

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

    public void shuffle<T>(List<T> x)
    {
        for (int i = x.Count - 1; i >= 1; i--)
        {
            var j = _randbelow(i + 1);
            (x[i], x[j]) = (x[j], x[i]);
        }
    }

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
            // bisect.bisect_right(cum_weights, x, 0, hi)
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

// nodoc-check: the comments are microgpt.py's own; XML docs are left out on purpose (the owner's choice)
