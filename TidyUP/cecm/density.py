import numpy as np
from scipy.spatial import KDTree
#TODO: Look into implementing a fit function with a KDTree for faster nearest neighbour search and calculation of the kernel density estimate

VALID_METRICS = ["disagreement", "euclidean", "manhattan", "jaccard"]
KERNEL_LIMITS = [0.5, 1.0]

class BDE:
    def __init__(self,
                 lambda_: float = .7,
                 metric: str = "euclidean" 
                 ) -> None:
        
        self.lambda_ = lambda_
        self.metric = metric # currently only supports euclidean distance because of KDTree's limitations
        self.dim = None
        self.kdtree = None

        assert self.lambda_ >= KERNEL_LIMITS[0] and self.lambda_ <= KERNEL_LIMITS[1], \
        "Invalid lambda value. It must be between 0.5 and 1.0"

        assert self.metric in VALID_METRICS, \
        "Invalid metric. It must be one of the following: 'disagreement', 'euclidean', 'manhattan', 'jaccard'"

    def score_sample(self, distances: np.ndarray) -> float:
        return np.sum([self._AA_kernel(d) for d in distances])/distances.shape[0]

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        """ Calculate the kernel density estimate for each sample in X. Scores computed over a single dataset."""
        self.dim = X.shape[1]
        distances, _ = self.kdtree.query(X, k=max(X.shape[0], 10), workers=-1)
        return np.array([self.score_sample(dists) for dists in distances])

    def fit(self, X: np.ndarray) -> object:
        """ Fit the BDE model to the data. """
        self.dim = X.shape[1]
        self.kdtree = KDTree(X, leafsize=30)

        return self

    def _AA_kernel(self, d: np.float64) -> float:
        d = float(d)
        return self.lambda_ ** (self.dim - d) * (1 - self.lambda_) ** d