"""Reproduce the Logarithms group results from the paired per-case ledger."""
from summarize_unary import run, summarize_unary


def summarize(rows, screen):
    return summarize_unary(rows, screen, "Logarithms", ("log", "log2", "log10", "log1p"), 34)


if __name__ == "__main__":
    run(summarize, "logarithms-journey5-cases.csv", __doc__)
