"""Final M5 evaluation (M5 test protocol, EXPERIMENTAL_PROTOCOL.md §9).

``metrics`` and ``stats`` are pure NumPy; ``inference`` and ``probes`` need PyTorch; ``analysis``
aggregates saved per-slice records.
CLI: ``python -m brainsight.evaluation freeze|test|probe|analyze``.
"""
