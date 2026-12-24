from lunarlearn.train.metrics.basemetric import BaseMetric
from lunarlearn.core import Tensor
from lunarlearn.train.metrics.utils import _lcs_length



class RougeL(BaseMetric):
    """Sentence ROUGE-L from longest common subsequence precision and recall.

    beta (float, 1.2) weights recall in F_beta and eps (float, 1e-12)
    stabilizes divisions. Each update scores one pair of token sequences.
    value() averages these sentence scores. Use CorpusRougeL or
    CorpusRougeLMultiRef for batches of sentences.
    """

    def __init__(self, beta: float = 1.2, eps: float = 1e-12):
        super().__init__(expect_vector=False)
        self.beta = beta
        self.eps = eps

    def compute(self, preds: Tensor, targets: Tensor, **kwargs):
        """Return F_beta for two token sequences or 1-D integer tensors or arrays."""
        lcs = _lcs_length(preds, targets)

        m = len(preds)
        n = len(targets)

        if m == 0 or n == 0:
            return 0.0

        # LCS-based precision & recall
        R_lcs = lcs / (n + self.eps)
        P_lcs = lcs / (m + self.eps)

        # F-measure with β
        num = (1 + self.beta**2) * R_lcs * P_lcs
        den = R_lcs + self.beta**2 * P_lcs + self.eps

        return float(num / den)