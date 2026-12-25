"""Metaheuristic feature-engineering + ensemble pipeline for Benchmark 2.

Everything here is *row-wise*: Benchmark 2 rows are shuffled, lookback is 1,
and each prediction may only use that row's features plus preprocessing
fitted on training data (see docs/METHOD.md).
"""
