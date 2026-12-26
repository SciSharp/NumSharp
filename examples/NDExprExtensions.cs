// Run from the repository root with the .NET 10 SDK:
// dotnet run -c Release --file examples/NDExprExtensions.cs
#:project ../src/NumSharp.Core
#:property PublishAot=false

using System;
using NumSharp;
using NumSharp.Backends.Iteration;
using MyMath;

using var data = np.array(new[] { 1.0, 2.0, 3.0 });
NDExpr x = data;

// The argument type selects eager arithmetic or a reusable expression.
using var eager = np.squared_norm(data);
NDExpr loss = np.squared_norm(x);
using var compiledValue = loss.Compile().Evaluate();
using var gradient = loss.Backward(x)[0];
Console.WriteLine($"eager {eager}, compiled {compiledValue}, gradient {gradient}");

// The reverse rule applies only to this path. Both losses have the same value.
NDExpr reversedLoss = NDExpr.SquaredNorm(new ReverseGradient(x));
using var reversed = reversedLoss.Backward(x)[0];
Console.WriteLine($"reversed gradient {reversed}");

// The same constructor also works with positional inputs.
var plan = NDExpr.SquaredNorm(NDExpr.Input(0)).Compile(NPTypeCode.Double);
using var other = np.array(new[] { 3.0, 4.0 });
using var result = plan.Evaluate(new[] { other });
Console.WriteLine($"second input {result}");

namespace MyMath
{
    public sealed class SquaredNormExpr(NDExpr x) : NDExpr(NDExpr.Sum(NDExpr.Square(x))) { }

    public sealed class ReverseGradient(NDExpr x) : NDExpr(x)
    {
        protected override NDExpr PropagateGradient(NDExpr upstream) => -upstream;
    }

    public static class ExpressionExtensions
    {
        extension(NDExpr)
        {
            public static NDExpr SquaredNorm(NDExpr x) => new SquaredNormExpr(x);
        }

        extension(np)
        {
            public static NDExpr squared_norm(NDExpr x) => NDExpr.SquaredNorm(x);
            public static NDArray squared_norm(NDArray x) => np.evaluate(NDExpr.SquaredNorm(x));
        }
    }
}
