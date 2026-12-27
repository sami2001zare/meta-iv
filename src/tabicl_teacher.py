"""TabICL-teacher member with a deployable distilled student.

TabICL (Qu et al., ICML 2025; TabICLv2, ICML 2026) is an open tabular
foundation model: column-wise then row-wise attention builds row
embeddings, then in-context learning over the labelled context.
Like TabPFN it is an *offline* teacher here -- per-row server
inference over a stored context does not fit the package budget --
so we reuse the TabPFN distillation machinery exactly: fit the
teacher on a stratified context subsample inside each fold, label
non-context rows with teacher probabilities, and train the same
deployable multi-output HistGB student on them.  Packaging ships
only the student (src/train.convert_member, kind "tabpfn_distilled"
-- the sibling teachers share the student dispatch).

Why a second teacher: TabICL's architecture and pretraining differ
from TabPFN's, so its errors are decorrelated -- a diverse member
the combiner can exploit.  Its code/weights are also permissively
licensed (unlike TabPFN's non-commercial newer weights).

Training-only and opt-in::

    pip install tabicl        # pulls torch; training machine only
    ... --members ...,tabicl
"""
from __future__ import annotations

from .tabpfn_teacher import TabPFNDistilledClassifier


class TabICLDistilledClassifier(TabPFNDistilledClassifier):
    """TabICL teacher + deployable HistGB student (see module doc)."""

    def _new_teacher(self):
        try:
            from tabicl import TabICLClassifier
        except Exception as exc:  # training-only dependency
            raise RuntimeError(
                "The 'tabicl' member needs the training-only `tabicl` package "
                "(pip install tabicl; pulls torch). The teacher is never "
                "shipped in the submission package -- only its distilled "
                "student is. Omit 'tabicl' from --members to run without it."
            ) from exc
        try:
            return TabICLClassifier()
        except TypeError:
            return TabICLClassifier(device="cpu")
