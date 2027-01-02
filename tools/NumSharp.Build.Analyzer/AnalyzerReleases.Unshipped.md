; Unshipped analyzer release
; https://github.com/dotnet/roslyn-analyzers/blob/main/src/Microsoft.CodeAnalysis.Analyzers/ReleaseTrackingAnalyzers.Help.md

### New Rules

Rule ID | Category | Severity | Notes
--------|----------|----------|-------
NDW032 | NumSharp.Build | Warning | Arithmetic on NDArrays converted to an NDExpr runs before np.evaluate (a forgotten cast)

