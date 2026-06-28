import argparse
import csv
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms

from model import MultiPairedGroupImageFolder, ScaleHyperprior_hol


def finite_stats(t: torch.Tensor, name: str):
    """Tensorの有限性と統計量を返す。NaN/Inf混入の位置特定用。"""
    t_detached = t.detach()
    finite = torch.isfinite(t_detached)
    finite_count = int(finite.sum().item())
    total_count = t_detached.numel()

    stats = {
        "name": name,
        "shape": tuple(t_detached.shape),
        "finite": finite_count == total_count,
        "finite_ratio": finite_count / total_count if total_count > 0 else 0.0,
        "nan_count": int(torch.isnan(t_detached).sum().item()),
        "posinf_count": int(torch.isposinf(t_detached).sum().item()),
        "neginf_count": int(torch.isneginf(t_detached).sum().item()),
        "min": None,
        "max": None,
        "mean": None,
        "std": None,
    }

    if finite_count > 0:
        ft = t_detached[finite].float()
        stats["min"] = float(ft.min().item())
        stats["max"] = float(ft.max().item())
        stats["mean"] = float(ft.mean().item())
        stats["std"] = float(ft.std(unbiased=False).item()) if ft.numel() > 1 else 0.0

    return stats


def print_stats(stats, prefix=""):
    print(
        f"{prefix}{stats['name']:>18s} | shape={stats['shape']} | "
        f"finite={stats['finite']} | finite_ratio={stats['finite_ratio']:.6f} | "
        f"nan={stats['nan_count']} | +inf={stats['posinf_count']} | -inf={stats['neginf_count']} | "
        f"min={stats['min']} | max={stats['max']} | mean={stats['mean']} | std={stats['std']}"
    )


def psnr_from_mse(mse: float, data_range: float = 1.0):
    if not math.isfinite(mse):
        return float("nan")
    if mse == 0:
        return float("inf")
    if mse < 0:
        return float("nan")
    return 10.0 * math.log10((data_range ** 2) / mse)


def count_bits(obj):
    """CompressAIのstringsからbit数を数える。"""
    if isinstance(obj, (bytes, bytearray)):
        return len(obj) * 8
    if isinstance(obj, (list, tuple)):
        return sum(count_bits(x) for x in obj)
    raise TypeError(f"Unsupported type in strings: {type(obj)}")


def inspect_forward_scale_hyperprior(model, x):
    """
    ScaleHyperprior_hol専用に中間テンソルを順番に検査する。
    どこでNaN/Infが出るかを見る。
    """
    records = []

    def add(name, tensor):
        s = finite_stats(tensor, name)
        records.append(s)
        return s

    with torch.no_grad():
        add("input_x", x)

        y = model.g_a(x)
        add("y = g_a(x)", y)

        z = model.h_a(torch.abs(y))
        add("z = h_a(abs(y))", z)

        z_hat, z_likelihoods = model.entropy_bottleneck(z)
        add("z_hat", z_hat)
        add("z_likelihoods", z_likelihoods)

        scales_hat = model.h_s(z_hat)
        add("scales_hat", scales_hat)

        y_hat, y_likelihoods = model.gaussian_conditional(y, scales_hat)
        add("y_hat", y_hat)
        add("y_likelihoods", y_likelihoods)

        x_hat = model.g_s(y_hat)
        add("x_hat = g_s(y_hat)", x_hat)

        mse = F.mse_loss(x_hat, x).item()
        records.append({
            "name": "forward_mse",
            "shape": "",
            "finite": math.isfinite(mse),
            "finite_ratio": 1.0 if math.isfinite(mse) else 0.0,
            "nan_count": 0 if math.isfinite(mse) else 1,
            "posinf_count": 0,
            "neginf_count": 0,
            "min": mse,
            "max": mse,
            "mean": mse,
            "std": 0.0,
        })

    return records, x_hat, mse


def inspect_compress_decompress(model, x):
    """
    実際のcompress/decompressでNaNが出るか確認する。
    forwardは正常で，compress/decompressだけNaNならCDF/updateやエントロピー符号化側が怪しい。
    """
    with torch.no_grad():
        compressed = model.compress(x)
        out_dec = model.decompress(compressed["strings"], compressed["shape"])
        x_hat_dec = out_dec["x_hat"]
        mse_dec = F.mse_loss(x_hat_dec, x).item()
        bits = count_bits(compressed["strings"])

    return compressed, x_hat_dec, mse_dec, bits


def save_bad_group_images(x_cpu, filenames, out_dir: Path, idx: int):
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({
        "idx": idx,
        "filenames": filenames,
        "tensor": x_cpu,
    }, out_dir / f"bad_input_group_{idx:05d}.pt")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default="/mnt/c/Users/ooish/compression/me/")
    parser.add_argument("--z_range", type=str, default="0.20-1.00")
    parser.add_argument("--num_inputs", type=int, default=512)
    parser.add_argument("--N", type=int, default=128)
    parser.add_argument("--M", type=int, default=192)
    parser.add_argument("--lmbda", type=float, default=0.01)
    parser.add_argument("--num_epochs", type=int, default=1500)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--max_samples", type=int, default=-1, help="-1なら全件検査")
    parser.add_argument("--start_idx", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--check_compress", action="store_true")
    parser.add_argument("--save_bad_inputs", action="store_true")
    parser.add_argument("--out_dir", type=str, default=None)
    parser.add_argument("--ckpt", type=str, default=None)
    args = parser.parse_args()

    root = Path(args.root)
    real_dir = root / f"dataset/re_im/z={args.z_range}/hol_split_256/real"
    imag_dir = root / f"dataset/re_im/z={args.z_range}/hol_split_256/imag"

    model_name = "ScaleHyperprior_hol"

    if args.ckpt is None:
        ckpt_path = root / f"{model_name}_multi/z={args.z_range}/{args.num_inputs}ch/model/{model_name}_{args.num_epochs}_lmbda={args.lmbda}.pth"
    else:
        ckpt_path = Path(args.ckpt)

    if args.out_dir is None:
        out_dir = root / f"{model_name}_multi/z={args.z_range}/{args.num_inputs}ch/nan_debug_lmbda={args.lmbda}"
    else:
        out_dir = Path(args.out_dir)

    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")

    print("========== Config ==========")
    print("root       :", root)
    print("real_dir   :", real_dir)
    print("imag_dir   :", imag_dir)
    print("ckpt       :", ckpt_path)
    print("num_inputs :", args.num_inputs)
    print("group_size :", int(args.num_inputs / 2))
    print("N, M       :", args.N, args.M)
    print("split      :", args.split)
    print("device     :", device)
    print("out_dir    :", out_dir)
    print("============================")

    dataset = MultiPairedGroupImageFolder(
        root=str(root),
        split=args.split,
        dir_real=str(real_dir),
        dir_imag=str(imag_dir),
        transform=transforms.ToTensor(),
        group_size=int(args.num_inputs / 2),
    )

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    print("dataset length:", len(dataset))

    model = ScaleHyperprior_hol(args.num_inputs, args.N, args.M).to(device)

    state_dict = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    if args.check_compress:
        model.update(force=True)

    rows = []
    bad_indices = []

    checked = 0
    end_idx = len(dataset) if args.max_samples < 0 else min(len(dataset), args.start_idx + args.max_samples)

    for idx, x in enumerate(loader):
        if idx < args.start_idx:
            continue
        if idx >= end_idx:
            break

        checked += 1
        filenames = dataset.grouped_filenames[idx] if hasattr(dataset, "grouped_filenames") else []

        x = x.to(device)

        input_stats = finite_stats(x, "input_x")
        records, x_hat, mse = inspect_forward_scale_hyperprior(model, x)
        psnr = psnr_from_mse(mse)

        xhat_stats = finite_stats(x_hat, "forward_x_hat")

        has_problem = (
            (not input_stats["finite"])
            or (not xhat_stats["finite"])
            or (not math.isfinite(mse))
        )

        compress_mse = None
        compress_psnr = None
        compress_bits = None
        compress_bpp_hw = None
        compress_bpp_ch = None
        compress_xhat_finite = None

        if args.check_compress and input_stats["finite"]:
            try:
                compressed, x_hat_dec, mse_dec, bits = inspect_compress_decompress(model, x)
                dec_stats = finite_stats(x_hat_dec, "decompress_x_hat")
                compress_mse = mse_dec
                compress_psnr = psnr_from_mse(mse_dec)
                compress_bits = bits
                B, C, H, W = x.shape
                compress_bpp_hw = bits / (B * H * W)
                compress_bpp_ch = bits / (B * C * H * W)
                compress_xhat_finite = dec_stats["finite"]
                if (not dec_stats["finite"]) or (not math.isfinite(mse_dec)):
                    has_problem = True
            except Exception as e:
                compress_mse = f"ERROR: {repr(e)}"
                has_problem = True

        if has_problem:
            bad_indices.append(idx)
            print("\n" + "=" * 80)
            print(f"[BAD] idx={idx}")
            print("filenames:")
            for fn in filenames[:20]:
                print("  ", fn)
            if len(filenames) > 20:
                print(f"  ... and {len(filenames) - 20} more")

            for s in records:
                print_stats(s, prefix="  ")

            print(f"  forward mse  : {mse}")
            print(f"  forward psnr : {psnr}")

            if args.check_compress:
                print(f"  compress mse      : {compress_mse}")
                print(f"  compress psnr     : {compress_psnr}")
                print(f"  compress bits     : {compress_bits}")
                print(f"  compress bpp_hw   : {compress_bpp_hw}")
                print(f"  compress bpp_ch   : {compress_bpp_ch}")
                print(f"  decompress finite : {compress_xhat_finite}")

            if args.save_bad_inputs:
                save_bad_group_images(x.detach().cpu(), filenames, out_dir / "bad_inputs", idx)

        rows.append({
            "idx": idx,
            "num_files_in_group": len(filenames),
            "first_filename": filenames[0] if len(filenames) > 0 else "",
            "last_filename": filenames[-1] if len(filenames) > 0 else "",
            "input_finite": input_stats["finite"],
            "input_min": input_stats["min"],
            "input_max": input_stats["max"],
            "xhat_finite": xhat_stats["finite"],
            "xhat_min": xhat_stats["min"],
            "xhat_max": xhat_stats["max"],
            "forward_mse": mse,
            "forward_psnr": psnr,
            "compress_mse": compress_mse,
            "compress_psnr": compress_psnr,
            "compress_bits": compress_bits,
            "compress_bpp_hw": compress_bpp_hw,
            "compress_bpp_ch": compress_bpp_ch,
            "compress_xhat_finite": compress_xhat_finite,
            "has_problem": has_problem,
            "filenames_joined": "|".join(filenames),
        })

        if idx % 50 == 0:
            print(f"[progress] idx={idx}, checked={checked}, bad={len(bad_indices)}")

    csv_path = out_dir / "nan_debug_results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        fieldnames = list(rows[0].keys()) if len(rows) > 0 else ["idx", "has_problem"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary_path = out_dir / "nan_debug_summary.txt"
    valid_mses = [
        r["forward_mse"] for r in rows
        if isinstance(r["forward_mse"], float) and math.isfinite(r["forward_mse"])
    ]
    avg_mse = sum(valid_mses) / len(valid_mses) if valid_mses else float("nan")
    avg_psnr_from_avg_mse = psnr_from_mse(avg_mse)

    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("========== NaN Debug Summary ==========\n")
        f.write(f"checked samples: {checked}\n")
        f.write(f"bad count      : {len(bad_indices)}\n")
        f.write(f"bad indices    : {bad_indices}\n")
        f.write(f"valid mse count: {len(valid_mses)}\n")
        f.write(f"avg mse valid  : {avg_mse}\n")
        f.write(f"psnr valid avg : {avg_psnr_from_avg_mse}\n")
        f.write(f"csv path       : {csv_path}\n")

    print("\n========== Done ==========")
    print("checked samples:", checked)
    print("bad count      :", len(bad_indices))
    print("bad indices    :", bad_indices)
    print("CSV saved      :", csv_path)
    print("Summary saved  :", summary_path)


if __name__ == "__main__":
    main()
