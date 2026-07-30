from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build VPTQ InvHessian files from QuIP-style Hessian files.")
    parser.add_argument("--hessian-path", required=True, help="Directory containing {layer}_{qkv,o,up,down}.pt Hessian files.")
    parser.add_argument("--output-path", required=True, help="Directory to write matching InvHessian files.")
    parser.add_argument("--pattern", default="*.pt", help="Input glob under --hessian-path.")
    parser.add_argument("--device", default="cuda", help="Device used for Cholesky, e.g. cuda or cpu.")
    parser.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    parser.add_argument("--sigma-reg", type=float, default=1e-2, help="Regularization used by VPTQ load_hessian().")
    parser.add_argument("--percdamp", type=float, default=0.01, help="Damping fraction used by VPTQ.vptq().")
    parser.add_argument("--enable-perm", action="store_true", help="Save invH in descending-Hessian-diagonal permutation order.")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def flat_to_sym(vector: torch.Tensor, n: int) -> torch.Tensor:
    matrix = torch.zeros(n, n, dtype=vector.dtype, device=vector.device)
    idxs = torch.tril_indices(n, n, device=vector.device)
    matrix[idxs.unbind()] = vector
    matrix[idxs[1, :], idxs[0, :]] = vector
    return matrix


def load_vptq_hessian(path: Path, dtype: torch.dtype, sigma_reg: float) -> tuple[torch.Tensor, torch.Tensor]:
    data = torch.load(path, map_location="cpu", weights_only=False)
    hessian = flat_to_sym(data["flatH"].to(dtype), int(data["n"]))
    mu = data["mu"].to(dtype)

    hessian.add_(mu[None, :] * mu[:, None])
    mean_diag = torch.diag(hessian).mean()
    if not torch.isfinite(mean_diag) or mean_diag.abs().item() == 0:
        raise ValueError(f"Invalid Hessian diagonal mean in {path}: {mean_diag}")
    hessian.div_(mean_diag)
    idx = torch.arange(hessian.shape[0])
    hessian[idx, idx] += sigma_reg
    return hessian, mu


def make_inv_hessian(
    hessian: torch.Tensor,
    device: torch.device,
    percdamp: float,
    enable_perm: bool,
) -> dict[str, torch.Tensor]:
    zero_idx = torch.diag(hessian) == 0
    hessian[zero_idx, zero_idx] = 1

    if enable_perm:
        perm = torch.argsort(torch.diag(hessian), descending=True)
        hessian = hessian[perm][:, perm]
        zero_idx = zero_idx[perm]
    else:
        perm = torch.arange(hessian.shape[0])

    hessian = hessian.to(device)
    diag = torch.arange(hessian.shape[0], device=device)
    damp = percdamp * torch.mean(torch.diag(hessian))
    if not torch.isfinite(damp):
        raise ValueError(f"Invalid damping value: {damp}")
    hessian[diag, diag] += damp

    chol = torch.linalg.cholesky(hessian)
    inv = torch.cholesky_inverse(chol)
    inv_chol = torch.linalg.cholesky(inv, upper=True)
    return {
        "invH": inv_chol.cpu(),
        "perm": perm.cpu(),
        "zero_idx": zero_idx.cpu(),
    }


def main() -> None:
    args = parse_args()
    hessian_dir = Path(args.hessian_path)
    output_dir = Path(args.output_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    dtype = {"float32": torch.float32, "float64": torch.float64}[args.dtype]
    device = torch.device(args.device)
    paths = sorted(p for p in hessian_dir.glob(args.pattern) if p.name != "dev_activations.pt")
    if not paths:
        raise FileNotFoundError(f"No Hessian files found in {hessian_dir} matching {args.pattern}")

    for path in tqdm(paths, desc="VPTQ InvHessian"):
        output_path = output_dir / path.name
        if output_path.exists() and not args.overwrite:
            continue

        hessian, _ = load_vptq_hessian(path, dtype=dtype, sigma_reg=args.sigma_reg)
        if not torch.isfinite(hessian).all():
            raise ValueError(f"Non-finite Hessian values in {path}")
        result = make_inv_hessian(
            hessian,
            device=device,
            percdamp=args.percdamp,
            enable_perm=args.enable_perm,
        )
        result["source_hessian"] = str(path)
        result["percdamp"] = args.percdamp
        result["sigma_reg"] = args.sigma_reg
        result["enable_perm"] = args.enable_perm
        result["dtype"] = args.dtype
        torch.save(result, output_path)

    print(f"Wrote InvHessian files to {output_dir}")


if __name__ == "__main__":
    main()
