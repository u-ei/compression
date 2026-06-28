import os
import math
import csv
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.utils import save_image

from model import MultiPairedGroupImageFolder
from model import ScaleHyperprior_hol


def count_bits(obj):
    """
    CompressAIの strings から実際のbit数を数える。
    strings は [y_strings, z_strings] のような入れ子listになっている。
    """
    if isinstance(obj, (bytes, bytearray)):
        return len(obj) * 8
    if isinstance(obj, (list, tuple)):
        return sum(count_bits(x) for x in obj)
    raise TypeError(f"Unsupported type in strings: {type(obj)}")


def psnr_from_mse(mse, data_range=1.0):
    if mse == 0:
        return float("inf")
    return 10 * math.log10((data_range ** 2) / mse)


def main():
    # =========================
    # 設定
    # =========================
    path = "/mnt/c/Users/ooish/compression/me/"
    z_range = "0.20-1.00"

    num_inputs = 16
    N = 128
    M = 160
    num_epochs = 100

    # 複数lambdaに対応
    lambda_list = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]

    batch_size = 1
    num_workers = 4

    model_name = "ScaleHyperprior_hol"

    real_dir = path + f"dataset/re_im/z={z_range}/hol_split_256/real/"
    imag_dir = path + f"dataset/re_im/z={z_range}/hol_split_256/imag/"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    # =========================
    # Dataset
    # =========================
    test_dataset = MultiPairedGroupImageFolder(
        root=path,
        split="test",
        dir_real=real_dir,
        dir_imag=imag_dir,
        transform=transforms.ToTensor(),
        group_size=int(num_inputs / 2),
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    print("Test samples:", len(test_dataset))

    # 全lambdaのsummaryをまとめる用
    all_summary_rows = []

    # =========================
    # Lambda loop
    # =========================
    for lmbda in lambda_list:
        print("\n" + "=" * 60)
        print(f"Start evaluation: lambda={lmbda}")
        print("=" * 60)

        ckpt_path = (
            Path(path)
            / f"{model_name}_multi/z={z_range}/{num_inputs}ch_lambda/model/"
            / f"{model_name}_{num_epochs}_lmbda={lmbda}.pth"
        )

        out_dir = (
            Path(path)
            / f"{model_name}_multi/z={z_range}/{num_inputs}ch_lambda/"
            / f"eval_lmbda={lmbda}"
        )

        compressed_dir = out_dir / "compressed"
        recon_dir = out_dir / "recon"

        os.makedirs(out_dir, exist_ok=True)
        os.makedirs(compressed_dir, exist_ok=True)
        os.makedirs(recon_dir, exist_ok=True)

        print("checkpoint:", ckpt_path)

        if not ckpt_path.exists():
            print(f"[WARN] checkpoint not found, skip: {ckpt_path}")
            continue

        # =========================
        # Model load
        # =========================
        model = ScaleHyperprior_hol(num_inputs, N, M).to(device)

        state = torch.load(ckpt_path, map_location=device)

        # 普通のstate_dict保存にも，checkpoint辞書保存にも対応
        if isinstance(state, dict) and "model_state_dict" in state:
            state_dict = state["model_state_dict"]
        else:
            state_dict = state

        model.load_state_dict(state_dict)
        model.eval()

        # compress/decompressする前に必須
        model.update(force=True)

        # =========================
        # Evaluation
        # =========================
        rows = []
        skipped_rows = []

        total_bits = 0
        total_mse = 0.0
        total_psnr = 0.0
        total_pixels_hw = 0
        total_pixels_chw = 0

        valid_count = 0
        skipped_count = 0

        with torch.no_grad():
            for idx, x in enumerate(test_loader):
                x = x.to(device)

                # --- 実際に圧縮 ---
                compressed = model.compress(x)

                # 圧縮データ保存
                compressed_save_path = compressed_dir / f"compressed_{idx:05d}.pt"
                torch.save(
                    {
                        "strings": compressed["strings"],
                        "shape": compressed["shape"],
                        "num_inputs": num_inputs,
                        "N": N,
                        "M": M,
                        "lambda": lmbda,
                    },
                    compressed_save_path,
                )

                # --- 復号 ---
                out_dec = model.decompress(compressed["strings"], compressed["shape"])
                x_hat = out_dec["x_hat"].clamp(0, 1)

                B, C, H, W = x.shape
                bits = count_bits(compressed["strings"])

                # =========================
                # NaN / inf チェック
                # =========================
                if not torch.isfinite(x).all() or not torch.isfinite(x_hat).all():
                    print(f"[WARN] idx={idx}: x or x_hat contains NaN/inf. skipped.")

                    skipped_rows.append({
                        "idx": idx,
                        "reason": "x_or_xhat_contains_nan_or_inf",
                        "bits": bits,
                        "compressed_path": str(compressed_save_path),
                    })

                    skipped_count += B
                    continue

                mse = F.mse_loss(x_hat, x).item()
                psnr = psnr_from_mse(mse, data_range=1.0)

                if not math.isfinite(mse) or not math.isfinite(psnr):
                    print(f"[WARN] idx={idx}: mse={mse}, psnr={psnr}. skipped.")

                    skipped_rows.append({
                        "idx": idx,
                        "reason": f"non_finite_mse_or_psnr_mse={mse}_psnr={psnr}",
                        "bits": bits,
                        "compressed_path": str(compressed_save_path),
                    })

                    skipped_count += B
                    continue

                # =========================
                # 有効サンプルのみ保存・集計
                # =========================
                x_hat_cpu = x_hat.cpu()

                # 復元テンソル保存
                torch.save(x_hat_cpu, recon_dir / f"xhat_{idx:05d}.pt")

                # 先頭だけ確認用PNG保存
                if idx < 10:
                    for ch in range(min(C, 8)):
                        save_image(
                            x_hat_cpu[0, ch:ch + 1],
                            recon_dir / f"xhat_{idx:05d}_ch{ch:03d}.png"
                        )

                bpp_hw = bits / (B * H * W)
                bpp_ch = bits / (B * C * H * W)

                rows.append({
                    "idx": idx,
                    "bits": bits,
                    "bpp_hw": bpp_hw,
                    "bpp_ch": bpp_ch,
                    "mse": mse,
                    "psnr": psnr,
                    "compressed_path": str(compressed_save_path),
                })

                total_bits += bits
                total_mse += mse * B
                total_psnr += psnr * B
                total_pixels_hw += B * H * W
                total_pixels_chw += B * C * H * W
                valid_count += B

                if idx < 10:
                    print(
                        f"[{idx + 1}/{len(test_loader)}] "
                        f"bits={bits}, bpp_hw={bpp_hw:.4f}, bpp_ch={bpp_ch:.6f}, "
                        f"mse={mse:.6f}, psnr={psnr:.3f}"
                    )

        # =========================
        # Average
        # =========================
        if valid_count == 0:
            print("[WARN] No valid samples. All samples were skipped.")

            avg_mse = float("nan")
            avg_psnr = float("nan")
            psnr_from_avg_mse = float("nan")
            avg_bpp_hw = float("nan")
            avg_bpp_ch = float("nan")
        else:
            avg_mse = total_mse / valid_count

            # 各サンプルPSNRの平均
            avg_psnr = total_psnr / valid_count

            # 平均MSEから計算したPSNR
            psnr_from_avg_mse = psnr_from_mse(avg_mse, data_range=1.0)

            avg_bpp_hw = total_bits / total_pixels_hw
            avg_bpp_ch = total_bits / total_pixels_chw

        print("========== Evaluation Result ==========")
        print(f"lambda              : {lmbda}")
        print(f"Valid samples       : {valid_count}")
        print(f"Skipped samples     : {skipped_count}")
        print(f"Average bpp_hw      : {avg_bpp_hw:.6f}")
        print(f"Average bpp_ch      : {avg_bpp_ch:.8f}")
        print(f"Average MSE         : {avg_mse:.8f}")
        print(f"Mean PSNR           : {avg_psnr:.3f} dB")
        print(f"PSNR from avg MSE   : {psnr_from_avg_mse:.3f} dB")

        # =========================
        # CSV保存
        # =========================
        csv_path = out_dir / "eval_results.csv"
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "idx",
                    "bits",
                    "bpp_hw",
                    "bpp_ch",
                    "mse",
                    "psnr",
                    "compressed_path",
                ],
            )
            writer.writeheader()
            writer.writerows(rows)

        skipped_csv_path = out_dir / "skipped_results.csv"
        with open(skipped_csv_path, "w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "idx",
                    "reason",
                    "bits",
                    "compressed_path",
                ],
            )
            writer.writeheader()
            writer.writerows(skipped_rows)

        # =========================
        # summary保存
        # =========================
        summary_path = out_dir / "summary.txt"
        with open(summary_path, "w") as f:
            f.write("========== Evaluation Result ==========\n")
            f.write(f"checkpoint        : {ckpt_path}\n")
            f.write(f"num_inputs        : {num_inputs}\n")
            f.write(f"N, M              : {N}, {M}\n")
            f.write(f"lambda            : {lmbda}\n")
            f.write(f"Valid samples     : {valid_count}\n")
            f.write(f"Skipped samples   : {skipped_count}\n")
            f.write(f"Average bpp_hw    : {avg_bpp_hw:.6f}\n")
            f.write(f"Average bpp_ch    : {avg_bpp_ch:.8f}\n")
            f.write(f"Average MSE       : {avg_mse:.8f}\n")
            f.write(f"Mean PSNR         : {avg_psnr:.3f} dB\n")
            f.write(f"PSNR from avg MSE : {psnr_from_avg_mse:.3f} dB\n")

        print("CSV saved to:", csv_path)
        print("Skipped CSV saved to:", skipped_csv_path)
        print("Summary saved to:", summary_path)

        all_summary_rows.append({
            "lambda": lmbda,
            "checkpoint": str(ckpt_path),
            "valid_count": valid_count,
            "skipped_count": skipped_count,
            "avg_bpp_hw": avg_bpp_hw,
            "avg_bpp_ch": avg_bpp_ch,
            "avg_mse": avg_mse,
            "avg_psnr": avg_psnr,
            "psnr_from_avg_mse": psnr_from_avg_mse,
        })

        # λごとにメモリ解放
        del model
        torch.cuda.empty_cache()

    # =========================
    # 全lambdaまとめCSV
    # =========================
    summary_all_path = (
        Path(path)
        / f"{model_name}_multi/z={z_range}/{num_inputs}ch_lambda/"
        / "eval_summary_all_lambdas.csv"
    )

    with open(summary_all_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "lambda",
                "checkpoint",
                "valid_count",
                "skipped_count",
                "avg_bpp_hw",
                "avg_bpp_ch",
                "avg_mse",
                "avg_psnr",
                "psnr_from_avg_mse",
            ],
        )
        writer.writeheader()
        writer.writerows(all_summary_rows)

    print("\n========== All lambda evaluation finished ==========")
    print("All summary saved to:", summary_all_path)


if __name__ == "__main__":
    main()