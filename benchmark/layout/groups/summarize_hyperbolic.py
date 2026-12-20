"""Reproduce the Hyperbolic group results from the paired per-case ledger."""
from summarize_unary import run, summarize_unary


def summarize(rows, screen):
    return summarize_unary(rows, screen, "Hyperbolic", ("sinh", "cosh", "tanh"), 26)


if __name__ == "__main__":
    run(summarize, "hyperbolic-journey5-cases.csv", __doc__)
