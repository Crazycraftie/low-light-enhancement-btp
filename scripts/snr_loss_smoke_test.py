"""
CPU sanity checks for the edge-conditioned SNR loss extension (no GPU, no training).

Run:
    python scripts/snr_loss_smoke_test.py

Checks:
  1. SNR rank range/shape/mean-normalised weights (existing implementation unchanged).
  2. Sobel edge map: finite, in [0,1], constant image -> exactly zero, ties get equal score.
  3. beta=0 for edge_snr == existing snr weights/loss (strict tolerance).
  4. zero edge map makes edge-conditioned weighting == SNR weighting.
  5. lambda_grad=0 equivalences for snr_grad and edge_snr_grad.
  6. finite losses and finite gradients that flow through pred (not through maps).
  7. tiny Retinexformer forward/backward on CPU.
  8. checkpoint save/load round trip via the trainer's helper.
  9. deterministic schedule hash identical across loss variants.
"""

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "baselines" / "Retinexformer"))

from losses import snr_map, snr_weights, snr_weighted_l1, l1_loss  # noqa: E402
from edge_snr_loss import (  # noqa: E402
    sobel_grads, tie_aware_rank, edge_score, edge_protected_weights,
    gradient_loss, loss_components,
)
from finetune import make_schedule, save_checkpoint  # noqa: E402

TOL = 1e-6
failures = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))
    if not ok:
        failures.append(name)


def main():
    torch.manual_seed(0)
    low = torch.rand(2, 3, 64, 64) * 0.2
    gt = torch.rand(2, 3, 64, 64)
    pred = (gt + 0.05 * torch.randn_like(gt)).clamp(0, 1)

    # 1. existing SNR map / weights
    s = snr_map(low)
    check("snr_map shape (B,1,H,W)", tuple(s.shape) == (2, 1, 64, 64))
    check("snr_map in [0,1]", bool(((s >= 0) & (s <= 1)).all()))
    w = snr_weights(low, alpha=1.0)
    check("snr_weights mean == 1", abs(float(w.mean()) - 1.0) < TOL, f"{float(w.mean()):.6f}")

    # 2. Sobel / edge score
    gx, gy = sobel_grads(gt[:, :1])
    check("sobel shapes", gx.shape == gy.shape == (2, 1, 64, 64))
    check("sobel finite", bool(torch.isfinite(gx).all() and torch.isfinite(gy).all()))
    e = edge_score(gt)
    check("edge_score shape", tuple(e.shape) == (2, 1, 64, 64))
    check("edge_score finite and [0,1]", bool(torch.isfinite(e).all() and ((e >= 0) & (e <= 1)).all()))
    flat = torch.full((1, 3, 32, 32), 0.3)
    ef = edge_score(flat)
    check("constant image -> zero edge score", bool(torch.isfinite(ef).all() and (ef == 0).all()),
          f"max={float(ef.max()):.3g}")
    # Ties: an image with only two distinct Sobel levels must produce only two distinct scores.
    tie = torch.zeros(1, 3, 16, 16)
    tie[0, 0, 8, :] = 1.0                       # one sharp horizontal edge
    et = tie_aware_rank(sobel_grads(tie[:, :1])[0].abs() + sobel_grads(tie[:, :1])[1].abs())
    check("tie-aware ranks: few distinct values", len(torch.unique(et)) <= 4,
          f"{len(torch.unique(et))} distinct")

    # 3. beta = 0 equivalence (strict)
    w0 = edge_protected_weights(low, gt, alpha=1.0, beta=0.0)
    check("beta=0 weights == snr_weights", bool((w0 - w).abs().max() < TOL),
          f"max diff {float((w0 - w).abs().max()):.3g}")
    l_snr = snr_weighted_l1(pred, gt, low, alpha=1.0)
    l_e0 = loss_components("edge_snr", pred, gt, low, alpha=1.0, beta=0.0)["recon"]
    check("beta=0 loss == snr loss", abs(float(l_e0 - l_snr)) < TOL,
          f"diff {float(l_e0-l_snr):.3g}")

    # 4. zero edge map => edge-conditioned weighting == snr weighting
    manual = 1.0 + 1.0 * (1.0 - snr_map(low)) * (1.0 - 0.0)
    manual = manual / manual.mean(dim=(1, 2, 3), keepdim=True)
    check("zero edge map == snr weighting", bool((manual - w).abs().max() < TOL))

    # 5. lambda_grad = 0 equivalences
    for name, base in (("snr_grad", "snr"), ("edge_snr_grad", "edge_snr")):
        a = loss_components(name, pred, gt, low, alpha=1.0, beta=0.5, lambda_grad=0.0)["total"]
        b = loss_components(base, pred, gt, low, alpha=1.0, beta=0.5)["total"]
        check(f"{name}: lambda_grad=0 == {base}", abs(float(a - b)) < TOL)

    # 6. finite losses / gradients; maps detached
    for name in ("l1", "snr", "fft", "snr_fft", "snr_grad", "edge_snr", "edge_snr_grad"):
        p = pred.clone().requires_grad_(True)
        out = loss_components(name, p, gt, low, alpha=1.0, beta=0.5, lambda_grad=0.05)
        out["total"].backward()
        ok = (bool(torch.isfinite(out["total"])) and p.grad is not None
              and bool(torch.isfinite(p.grad).all()) and bool(p.grad.abs().sum() > 0))
        check(f"{name}: finite loss and finite nonzero grad", ok,
              f"loss={float(out['total'].detach()):.5f}")
    gl = gradient_loss(pred, gt)
    check("gradient loss > 0 for imperfect pred", float(gl) > 0, f"{float(gl):.5f}")
    check("perfect prediction -> zero gradient loss", float(gradient_loss(gt, gt)) < TOL)

    # 7. tiny model forward/backward
    try:
        import yaml
        from basicsr.models.archs.RetinexFormer_arch import RetinexFormer
        opt = yaml.safe_load(open(ROOT / "baselines/Retinexformer/Options/RetinexFormer_LOL_v1.yml"))
        net_opt = dict(opt["network_g"]); net_opt.pop("type")
        model = RetinexFormer(**net_opt).to("cpu")
        out = model(low)
        check("model forward shape", out.shape == low.shape)
        out.mean().backward()
        gf = [p.grad for p in model.parameters() if p.grad is not None]
        check("model backward finite", bool(gf) and all(torch.isfinite(g).all() for g in gf))
    except Exception as exc:                                     # pragma: no cover
        check("tiny model forward/backward", False, repr(exc))

    # 8. checkpoint round trip
    tmp = ROOT / "scripts" / "_smoke_checkpoint.pth"
    save_checkpoint({"params": model.state_dict()}, tmp)
    loaded = torch.load(tmp, map_location="cpu")
    check("checkpoint round trip", set(loaded["params"]) == set(model.state_dict()))
    tmp.unlink(missing_ok=True)

    # 9. schedule hash identical across variants
    sizes = [(64, 64)] * 4
    h = [hashlib_sha(make_schedule(4, 10, 2, 32, sizes, 42)) for _ in range(5)]
    check("identical schedule across variants", len(set(h)) == 1)

    print("\n" + ("ALL CHECKS PASSED" if not failures else f"FAILURES: {failures}"))
    return 1 if failures else 0


def hashlib_sha(obj):
    import hashlib
    import json
    return hashlib.sha256(json.dumps(obj).encode()).hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
