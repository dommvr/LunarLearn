import lunarlearn.core.backend.backend as backend
from lunarlearn.train.metrics.basemetric import BaseMetric
from lunarlearn.train.metrics.utils import _gaussian_filter
from lunarlearn.core import Tensor



class SSIM(BaseMetric):
    """Mean structural similarity for (N, C, H, W) image pairs.

    Use Gaussian windows (kernel_size int, 11, sigma float, 1.5).
    Each score is (2 mu_x mu_y + C1)(2 cov_xy + C2) divided by
    (mu_x^2 + mu_y^2 + C1)(var_x + var_y + C2) + eps (float, 1e-12).
    C1 and C2 are the squares of 1% and 3% of data_range (float, 1.0).
    Sum maps and count elements across batches before dividing.
    """

    def __init__(self,
                 data_range: float = 1.0,
                 kernel_size: int = 11,
                 sigma: float = 1.5,
                 eps: float = 1e-12):
        super().__init__(expect_vector=False)
        self.data_range = data_range
        self.kernel_size = kernel_size
        self.sigma = sigma
        self.eps = eps

    def compute(self, img1: Tensor, img2: Tensor):
        """Return the mean SSIM map value for one batch of tensors or arrays."""
        return self._result(*self._statistics(img1, img2))

    def _statistics(self, img1, img2):
        x = img1.data if isinstance(img1, Tensor) else img1
        y = img2.data if isinstance(img2, Tensor) else img2
        xp = backend.get_array_module(x, y)
        x = x.astype(xp.float64, copy=False)
        y = y.astype(xp.float64, copy=False)

        # Gaussian blur for local statistics
        mu_x = _gaussian_filter(x, self.kernel_size, self.sigma)
        mu_y = _gaussian_filter(y, self.kernel_size, self.sigma)

        mu_x2 = mu_x * mu_x
        mu_y2 = mu_y * mu_y
        mu_xy = mu_x * mu_y

        sigma_x2 = _gaussian_filter(x * x, self.kernel_size, self.sigma) - mu_x2
        sigma_y2 = _gaussian_filter(y * y, self.kernel_size, self.sigma) - mu_y2
        sigma_xy = _gaussian_filter(x * y, self.kernel_size, self.sigma) - mu_xy

        C1 = (0.01 * self.data_range) ** 2
        C2 = (0.03 * self.data_range) ** 2

        ssim_map = ((2 * mu_xy + C1) * (2 * sigma_xy + C2)) / \
                ((mu_x2 + mu_y2 + C1) * (sigma_x2 + sigma_y2 + C2) + self.eps)

        return float(ssim_map.sum()), ssim_map.size

    def _result(self, total, count):
        return total / count if count else 0.0
