import numpy as np


def compute_ause(
    pred_depth: np.ndarray,
    gt_depth: np.ndarray,
    uncertainty: np.ndarray,
    mask: np.ndarray | None = None,
    error_type: str = "absrel",
    num_steps: int = 100,
    eps: float = 1e-12,
):
    """
    Compute AUSE (Area Under the Sparsification Error) for monocular depth estimation.

    Parameters
    ----------
    pred_depth : np.ndarray
        Predicted depth map. Shape: (H, W) or any broadcastable shape.
    gt_depth : np.ndarray
        Ground-truth depth map. Same shape as pred_depth.
    uncertainty : np.ndarray
        Predicted uncertainty map. Same shape as pred_depth.
        Larger value means "more uncertain".
    mask : np.ndarray | None
        Optional boolean mask of valid pixels. True means valid.
    error_type : str
        Per-pixel error definition.
        Supported:
            - "ae"     : absolute error = |pred - gt|
            - "se"     : squared error = (pred - gt)^2
            - "absrel" : absolute relative error = |pred - gt| / gt
    num_steps : int
        Number of sparsification points between 0 and 1.
    eps : float
        Small constant for numerical stability.

    Returns
    -------
    result : dict
        {
            "ause": float,
            "fractions": np.ndarray,          # alpha values
            "sparsification": np.ndarray,     # S_u(alpha)
            "oracle": np.ndarray,             # S_oracle(alpha)
            "sparsification_error": np.ndarray
        }

    Notes
    -----
    - Lower AUSE is better.
    - This implementation assumes an error-like quantity where lower is better.
    - For accuracy-style metrics such as delta < 1.25, convert them into a per-pixel
      loss first, e.g. bad_i = 1[ max(pred/gt, gt/pred) >= 1.25 ].
    """

    pred = np.asarray(pred_depth, dtype=np.float64)
    gt = np.asarray(gt_depth, dtype=np.float64)
    unc = np.asarray(uncertainty, dtype=np.float64)

    if pred.shape != gt.shape or pred.shape != unc.shape:
        raise ValueError("pred_depth, gt_depth, uncertainty must have the same shape.")

    if mask is None:
        valid = np.isfinite(pred) & np.isfinite(gt) & np.isfinite(unc)
    else:
        valid = np.asarray(mask, dtype=bool)
        if valid.shape != pred.shape:
            raise ValueError("mask must have the same shape as the inputs.")
        valid = valid & np.isfinite(pred) & np.isfinite(gt) & np.isfinite(unc)

    pred = pred[valid]
    gt = gt[valid]
    unc = unc[valid]

    if pred.size == 0:
        raise ValueError("No valid pixels remain after masking.")

    # Per-pixel error
    if error_type == "ae":
        err = np.abs(pred - gt)
    elif error_type == "se":
        err = (pred - gt) ** 2
    elif error_type == "absrel":
        gt_safe = np.maximum(np.abs(gt), eps)
        err = np.abs(pred - gt) / gt_safe
    else:
        raise ValueError(f"Unsupported error_type: {error_type}")

    # Sort indices
    idx_unc_desc = np.argsort(-unc)   # highest uncertainty first
    idx_err_desc = np.argsort(-err)   # oracle: highest true error first

    err_by_unc = err[idx_unc_desc]
    err_by_oracle = err[idx_err_desc]

    # Prefix sums for fast "remove top-k, average remainder"
    csum_unc = np.concatenate([[0.0], np.cumsum(err_by_unc)])
    csum_oracle = np.concatenate([[0.0], np.cumsum(err_by_oracle)])

    total_err = err.sum()
    n = err.size

    fractions = np.linspace(0.0, 1.0, num_steps + 1)
    sparsification = np.zeros_like(fractions)
    oracle = np.zeros_like(fractions)

    base_metric = total_err / n

    for t, alpha in enumerate(fractions):
        k = int(np.floor(alpha * n))

        # keep at least 1 element to avoid empty-set metric
        if k >= n:
            k = n - 1

        remain = n - k

        rem_err_unc = total_err - csum_unc[k]
        rem_err_oracle = total_err - csum_oracle[k]

        metric_unc = rem_err_unc / max(remain, 1)
        metric_oracle = rem_err_oracle / max(remain, 1)

        # normalized curves
        sparsification[t] = metric_unc / max(base_metric, eps)
        oracle[t] = metric_oracle / max(base_metric, eps)

    sparsification_error = sparsification - oracle
    ause = np.trapz(sparsification_error, fractions)

    return {
        "ause": float(ause),
        "fractions": fractions,
        "sparsification": sparsification,
        "oracle": oracle,
        "sparsification_error": sparsification_error,
    }