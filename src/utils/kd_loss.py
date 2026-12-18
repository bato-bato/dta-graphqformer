"""
Exact (K+1)-Bucket Top-K Knowledge Distillation Losses for Generative LLMs
and Pure-Python / PyTorch Teacher Top-K Cache Utilities.

Mathematical Formulation:
  Given Student full-vocabulary logits z_S in R^{L x V} and cached Privileged Teacher
  Top-K logits (I_K, z_T_K) in R^{L x K} at temperature tau:
    1. Student probabilities on the full vocabulary:
         log P_S^{full} = log_softmax(z_S / tau)
         P_S^{topk}     = exp(gather(log P_S^{full}, I_K))
         P_S^{tail}     = clamp(1 - sum_k P_S^{topk}, min=eps)
       -> P_S^{tilde} = [P_S^{topk}, P_S^{tail}] in Delta^{K+1}
    2. Teacher probabilities over the same (K+1) outcomes:
         P_T^{topk}     = softmax(z_T_K / tau)
       -> P_T^{tilde} = [(1 - eps_T) * P_T^{topk}, eps_T] in Delta^{K+1}
    3. Divergence scaled by tau^2 (Hinton et al., 2015):
       - 'jsd'        : Symmetric Jensen-Shannon Divergence (bounded in [0, ln 2], SOTA for NLG)
       - 'forward_kl' : KL(P_T || P_S) (mass-covering)
       - 'reverse_kl' : KL(P_S || P_T) (mode-seeking)

  Crucially, because P_S^{topk} comes from the FULL-vocabulary softmax, the (K+1)-th
  tail bucket automatically penalizes Student hallucinations outside the Teacher's Top-K!
"""

import math


def compute_topk_kd_loss_torch(
    student_logits,
    teacher_topk_indices,
    teacher_topk_values,
    temperature=2.0,
    loss_type="jsd",
    eps=1e-6,
):
    """
    Computes exact (K+1)-bucket Top-K Knowledge Distillation loss in PyTorch.

    Args:
        student_logits: Tensor [L, V] — Student causal next-token logits aligned 1-to-1 with target tokens.
        teacher_topk_indices: LongTensor [L, K] — Teacher Top-K vocabulary indices.
        teacher_topk_values: Tensor [L, K] — Teacher raw Top-K logits.
        temperature: float > 0 — Softmax distillation temperature tau.
        loss_type: str in {'jsd', 'forward_kl', 'reverse_kl'}.
        eps: float — Small numerical floor & teacher tail mass for valid (K+1) simplex.

    Returns:
        Scalar Tensor: tau^2 * mean_t D(P_T || P_S) over L target positions.
    """
    import torch
    import torch.nn.functional as F

    if student_logits.shape[0] == 0:
        return student_logits.new_zeros(())

    tau = float(temperature)
    if tau <= 0:
        raise ValueError(f"KD temperature must be > 0, got {tau}.")

    # Compute in FP32 for exact numerical precision
    z_s = student_logits.float() / tau                         # [L, V]
    log_p_s_full = F.log_softmax(z_s, dim=-1)                  # [L, V]

    idx = teacher_topk_indices.to(device=z_s.device, dtype=torch.long)  # [L, K]
    z_t_topk = teacher_topk_values.to(device=z_s.device, dtype=torch.float32) / tau

    # Student (K+1) distribution keeping exact log_p_s_topk gradients even for tiny probabilities
    log_p_s_topk = torch.gather(log_p_s_full, dim=-1, index=idx)          # [L, K]
    p_s_topk = log_p_s_topk.exp()                                         # [L, K]
    p_s_tail = (1.0 - p_s_topk.sum(dim=-1, keepdim=True)).clamp(min=eps)  # [L, 1]
    log_p_s = F.log_softmax(torch.cat([log_p_s_topk, p_s_tail.log()], dim=-1), dim=-1)
    p_s = log_p_s.exp()

    # Teacher (K+1) distribution on matching Top-K + tail floor
    log_p_t_topk = F.log_softmax(z_t_topk, dim=-1) + math.log(max(1e-12, 1.0 - eps))  # [L, K]
    log_p_t_tail = torch.full_like(p_s_tail, math.log(eps))                           # [L, 1]
    log_p_t = F.log_softmax(torch.cat([log_p_t_topk, log_p_t_tail], dim=-1), dim=-1)
    p_t = log_p_t.exp()

    if loss_type == "forward_kl":
        # KL(P_T || P_S) = sum P_T * (log P_T - log P_S)
        term = torch.where(p_t > 0, p_t * (log_p_t - log_p_s), torch.zeros_like(p_t))
        div = term.sum(dim=-1).clamp(min=0.0)
    elif loss_type == "reverse_kl":
        # KL(P_S || P_T) = sum P_S * (log P_S - log P_T)
        term = torch.where(p_s > 0, p_s * (log_p_s - log_p_t), torch.zeros_like(p_s))
        div = term.sum(dim=-1).clamp(min=0.0)
    elif loss_type == "jsd":
        # Exact log-space mixture: log M = log((P_T + P_S) / 2) = logaddexp(log P_T, log P_S) - ln 2
        log_m = torch.logaddexp(log_p_t, log_p_s) - math.log(2.0)
        kl_t = torch.where(p_t > 0, p_t * (log_p_t - log_m), torch.zeros_like(p_t)).sum(dim=-1).clamp(min=0.0)
        kl_s = torch.where(p_s > 0, p_s * (log_p_s - log_m), torch.zeros_like(p_s)).sum(dim=-1).clamp(min=0.0)
        div = 0.5 * (kl_t + kl_s)
    else:
        raise ValueError(f"Unsupported kd_loss_type '{loss_type}'. Choose from 'jsd', 'forward_kl', 'reverse_kl'.")

    return (tau * tau) * div.mean()


def compute_topk_kd_loss_pure_python(
    student_logits_row,
    teacher_topk_indices_row,
    teacher_topk_values_row,
    temperature=2.0,
    loss_type="jsd",
    eps=1e-6,
):
    """
    Pure-Python reference implementation of the exact same (K+1)-bucket Top-K KD math
    (used for dependency-free mathematical unit verification).
    """
    tau = float(temperature)
    scaled_s = [float(x) / tau for x in student_logits_row]
    max_s = max(scaled_s)
    exp_s = [math.exp(x - max_s) for x in scaled_s]
    sum_s = sum(exp_s)
    p_s_full = [e / sum_s for e in exp_s]

    p_s_topk = [p_s_full[i] for i in teacher_topk_indices_row]
    p_s_tail = max(eps, 1.0 - sum(p_s_topk))
    p_s = [max(eps, p) for p in p_s_topk] + [max(eps, p_s_tail)]
    norm_s = sum(p_s)
    p_s = [p / norm_s for p in p_s]

    scaled_t = [float(x) / tau for x in teacher_topk_values_row]
    max_t = max(scaled_t)
    exp_t = [math.exp(x - max_t) for x in scaled_t]
    sum_t = sum(exp_t)
    p_t_topk = [(e / sum_t) * (1.0 - eps) for e in exp_t]
    p_t = [max(eps, p) for p in p_t_topk] + [eps]
    norm_t = sum(p_t)
    p_t = [p / norm_t for p in p_t]

    if loss_type == "forward_kl":
        div = sum(pt * (math.log(pt) - math.log(ps)) for pt, ps in zip(p_t, p_s))
    elif loss_type == "reverse_kl":
        div = sum(ps * (math.log(ps) - math.log(pt)) for pt, ps in zip(p_t, p_s))
    elif loss_type == "jsd":
        m = [0.5 * (pt + ps) for pt, ps in zip(p_t, p_s)]
        kl_t = sum(pt * (math.log(pt) - math.log(mi)) for pt, mi in zip(p_t, m))
        kl_s = sum(ps * (math.log(ps) - math.log(mi)) for ps, mi in zip(p_s, m))
        div = 0.5 * (kl_t + kl_s)
    else:
        raise ValueError(f"Unsupported loss_type: {loss_type}")

    return (tau * tau) * max(0.0, div)


class FlatTeacherTopKCache:
    """
    O(1) RAM-resident flat tensor cache for offline Privileged Teacher Top-K logits.

    Stores the entire WebNLG training split (~35k samples, K=64) in ~350 MB as a single
    flat file (`indices: int32 [T, K]`, `values: float16 [T, K]`, `target_ids: int32 [T]`,
    `sample_spans: dict[int, (start, end)]`) for zero disk seeks during Student training.
    """

    def __init__(self, cache_path):
        import torch

        self.cache_path = cache_path
        blob = torch.load(cache_path, map_location="cpu", weights_only=False)
        self.meta = blob["meta"]
        self.indices = blob["indices"]         # int32 [TotalTokens, K]
        self.values = blob["values"]           # float16 [TotalTokens, K]
        self.target_ids = blob["target_ids"]   # int32 [TotalTokens]
        self.sample_spans = blob["sample_spans"]  # dict[int, (start, end)]

    def __len__(self):
        return len(self.sample_spans)

    def __contains__(self, sample_id):
        return int(sample_id) in self.sample_spans

    def get(self, sample_id):
        span = self.sample_spans.get(int(sample_id))
        if span is None:
            return None
        start, end = span
        return {
            "indices": self.indices[start:end],        # int32 [L, K]
            "values": self.values[start:end],          # float16 [L, K]
            "target_ids": self.target_ids[start:end],  # int32 [L]
        }
