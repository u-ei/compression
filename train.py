import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader


import argparse
import random
import shutil
import sys
import os
import warnings
import numpy as np
from torchvision import transforms

import torch.nn.functional as F
import matplotlib.pyplot as plt

from tqdm.notebook import tqdm
import types

from model import MultiPairedGroupImageFolder
from model import ScaleHyperprior_hol
from model import ComplexScaleHyperprior_hol

# 学習・評価用の関数群
def train_one_epoch(
    model, 
    criterion, 
    train_loader, 
    optimizer, 
    aux_optimizer, 
    device, 
    epoch=0, 
    clip_max_norm=1.0
):
    model.train()
    loss_meter = []
    mse_meter = []
    bpp_meter = []
    aux_meter = []

    # ここを変更 ↓
    # for d in tqdm(train_loader, desc=f"Epoch {epoch}"):
    for d in train_loader:             # tqdmを外す
        d = d.to(device)
        optimizer.zero_grad()
        aux_optimizer.zero_grad()
        out_net = model(d)
        out_criterion = criterion(out_net, d)
        out_criterion["loss"].backward()
        if clip_max_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_max_norm)
        optimizer.step()
        aux_loss = model.aux_loss()
        aux_loss.backward()
        aux_optimizer.step()
        loss_meter.append(out_criterion["loss"].item())
        mse_meter.append(out_criterion["mse_loss"].item())
        bpp_meter.append(out_criterion["bpp_loss"].item())
        aux_meter.append(aux_loss.item())

    print(
        f"Train epoch {epoch} - loss: {sum(loss_meter)/len(loss_meter):.3f} |"
        f" mse: {sum(mse_meter)/len(mse_meter):.3f} |"
        f" bpp: {sum(bpp_meter)/len(bpp_meter):.3f} |"
        f" aux: {sum(aux_meter)/len(aux_meter):.3f}"
    )
    return {
        "loss": loss_meter,
        "mse": mse_meter,
        "bpp": bpp_meter,
        "aux": aux_meter,
    }

def test_epoch(model, criterion, test_loader, device):
    model.eval()
    loss_meter = []
    mse_meter = []
    bpp_meter = []
    aux_meter = []

    with torch.no_grad():
        for d in test_loader:
            d = d.to(device)
            out_net = model(d)
            out_criterion = criterion(out_net, d)
            aux_loss = model.aux_loss()

            loss_meter.append(out_criterion["loss"].item())
            mse_meter.append(out_criterion["mse_loss"].item())
            bpp_meter.append(out_criterion["bpp_loss"].item())
            aux_meter.append(aux_loss.item())
        
    avg_loss = sum(loss_meter) / len(loss_meter)
    avg_mse = sum(mse_meter) / len(mse_meter)
    avg_bpp = sum(bpp_meter) / len(bpp_meter)
    avg_aux = sum(aux_meter) / len(aux_meter)

    print(
        f"Test - loss: {avg_loss:.3f} | mse: {avg_mse:.3f} | bpp: {avg_bpp:.3f} | aux: {avg_aux:.3f}"
    )

    return {
        "loss": loss_meter,
        "mse": mse_meter,
        "bpp": bpp_meter,
        "aux": aux_meter,
    }

def plot_training_history(
        epochs, train_histories, test_histories, model_name, num_epochs, lmbda, history_path
    ):
    """
    学習履歴の可視化プロットを保存する関数

    Args:
        epochs (list or array): エポック数のリスト
        train_histories (dict or list): 学習履歴（訓練）
        test_histories (dict or list): 学習履歴（テスト）
        model_name (str): モデル名
        num_epochs (int): エポック数
        lmbda (float): ラムダ
        history_path (Path or str): 保存パス
    """
    metrics = [("loss", "Total loss", "Loss"),
            ("mse", "MSE loss", "MSE"),
            ("bpp", "Bits per pixel", "bpp")]

    plt.figure(figsize=(12, 4))
    for i, (key, title, ylabel) in enumerate(metrics, 1):
        plt.subplot(1, 3, i)
        plt.plot(epochs, avg_history(train_histories, key), label="train")
        plt.plot(epochs, avg_history(test_histories, key), label="test")
        plt.title(title)
        plt.xlabel("Epoch")
        plt.ylabel(ylabel)
        plt.legend()

    plt.tight_layout()
    plt.savefig(
        history_path.parent / f"training_history_{model_name}_{num_epochs}_lmbda={lmbda}.png",
        dpi=300
    )
    plt.close()

def get_epochs_for_5steps_normal(i):
    if i in [1, 2]:
        return 30
    elif i == 3:
        return 50
    elif i == 4:
        return 75
    elif i == 5:
        return 150
    elif i == 6:
        return 600
    elif i == 7:
        return 1000
    else:
        return 1200
    
def get_epochs_for_5steps_blank(i):
    if i in [1, 2]:
        return 20
    elif i == 3:
        return 30
    elif i == 4:
        return 75
    elif i == 5:
        return 200
    elif i == 6:
        return 750
    elif i == 7:
        return 1200
    else:
        return 1500

def get_epochs_for_1steps(i):
    if i == 1:
        return 50
    elif i == 2:
        return 80
    elif i == 3:
        return 150
    elif i == 4:
        return 300
    elif i == 5:
        return 600
    elif i == 6:
        return 1200
    elif i == 7:
        return 1500
    else:
        return 1800
    


# 学習の実行

from torchvision import transforms
from torch.utils.data import DataLoader

import os
import torch
from pathlib import Path
from compressai.losses import RateDistortionLoss
from compressai.optimizers import net_aux_optimizer

for i in range(4, 5):
    num_inputs = 2**i  # Number of input channels (e.g., grayscale images)
    print(f"Processing {num_inputs} input channels...")
    
    z_range = "0.20-1.00"
    # p = 0.3
    path = "/mnt/c/Users/ooish/compression/me/"
    real_dir = path + f"dataset/re_im/z={z_range}/hol_split_256/real/"
    imag_dir = path + f"dataset/re_im/z={z_range}/hol_split_256/imag/"

    patch_size = (256, 256)             # トレーニング画像の切り出しサイズ
    # patch_size = (2048, 2048)             # トレーニング画像の切り出しサイズ
    batch_size = 8                    # 学習バッチサイズ
    test_batch_size = batch_size                # テストバッチサイズ
    num_workers = 4                    # DataLoaderのワーカ数（CPUコア数や環境による）

    # --- 変換 ---
    train_transforms = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.RandomCrop(patch_size),
        transforms.ToTensor(),
    ])

    test_transforms = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.CenterCrop(patch_size),
        transforms.ToTensor(),
    ])

    # 8チャネルに増やした場合のデータセット
    train_dataset = MultiPairedGroupImageFolder(
        root=path,
        split="train",
        dir_real=real_dir,
        dir_imag=imag_dir,
        transform=transforms.ToTensor(),   # 例: transforms.ToTensor()
        group_size=int(num_inputs / 2)
    )

    test_dataset = MultiPairedGroupImageFolder(
        root=path,
        split="test",
        dir_real=real_dir,
        dir_imag=imag_dir,
        transform=transforms.ToTensor(),   # 例: transforms.ToTensor()
        group_size=int(num_inputs / 2)
    )

    # --- データローダ作成 ---
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    test_loader  = DataLoader(test_dataset,  batch_size=test_batch_size, shuffle=False, num_workers=num_workers)

    print(f"Train samples: {len(train_dataset)}")
    print(f"Test samples:  {len(test_dataset)}")


    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # === λのリスト ===
    lambda_list = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
    #lambda_list = [0.01]
    # p_list = [0.3, 0.5, 0.7]  # pのリスト

    # === 定数設定 ===
    N = 128
    M = 160
    num_epochs = 100
    learning_rate = 1e-4
    aux_learning_rate = 1e-3

    # model = FactorizedPrior_hol(num_inputs, N, M)
    model = ScaleHyperprior_hol(num_inputs, N, M)
    """
    model = ComplexScaleHyperprior_hol(
    num_inputs,  # real, imag の2chなら2
    N,
    M,
)
    """
    # model = MeanScaleHyperprior_hol(num_inputs, N, M)
    # model = JointAutoregressiveHierarchicalPriors_hol(N, M)
    # model = Cheng2020Attention(num_inputs, N=192)
    # model = Cheng2020AnchorCheckerboard(num_inputs, N=192)
    # model = Elic2022Official(num_inputs, N=192, M=320)
    # model = Elic2022Chandelier(num_inputs, N=192, M=320)
    
    model_name = model.__class__.__name__
    save_base_path = path + rf"{model_name}_multi/z={z_range}/{num_inputs}ch_complex/"
    os.makedirs(save_base_path, exist_ok=True)

    print(f"Model: {model.__class__.__name__} (N={N}, M={M})")
    print(f"Using device: {device}")
    print(f"Main optimizer: Adam, learning_rate={learning_rate}")
    print(f"Aux optimizer: Adam, aux_learning_rate={aux_learning_rate}")
    print(f"Number of epochs: {num_epochs}")

    for lmbda in lambda_list:
        print(f"===== Start training for lambda={lmbda} =====")

        # --- モデル再初期化 ---
        model = globals()[model_name](num_inputs, N, M).to(device)
        model_name = model.__class__.__name__

        # --- 損失関数・optimizer再構築 ---
        criterion = RateDistortionLoss(lmbda=lmbda)
        optim_conf = {
            "net": {"type": "Adam", "lr": learning_rate},
            "aux": {"type": "Adam", "lr": aux_learning_rate},
        }
        optimizers = net_aux_optimizer(model, optim_conf)
        optimizer = optimizers["net"]
        aux_optimizer = optimizers["aux"]

        # --- 学習・検証用履歴 ---
        train_histories = []
        test_histories = []

        best_loss = float("inf")
        best_epoch = -1
        best_model_wts = None

        # --- 学習ループ ---
        for epoch in range(1, num_epochs + 1):
            print(f"\n===== Epoch {epoch}/{num_epochs} (lambda={lmbda}) =====")
            train_history = train_one_epoch(
                model, criterion, train_loader, optimizer, aux_optimizer, device, epoch, clip_max_norm=1.0
            )
            train_histories.append(train_history)

            test_history = test_epoch(model, criterion, test_loader, device)
            test_histories.append(test_history)

            avg_test_loss = sum(test_history["loss"]) / len(test_history["loss"])
            if avg_test_loss < best_loss:
                best_loss = avg_test_loss
                best_epoch = epoch
                best_model_wts = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                print(f">>> Best model updated (loss={best_loss:.4f}, epoch={best_epoch})")
            torch.cuda.empty_cache()

        # --- モデル保存 ---
        model_path = Path(save_base_path) / f"model/{model_name}_{num_epochs}_lmbda={lmbda}.pth"
        os.makedirs(model_path.parent, exist_ok=True)
        torch.save(best_model_wts, model_path)
        print(f"モデルを {model_path} に保存しました。")

        # --- 学習履歴保存 ---
        history_path = Path(save_base_path) / f"history/{model_name}_{num_epochs}_lmbda={lmbda}.pth"
        os.makedirs(history_path.parent, exist_ok=True)
        torch.save({
            "train": train_histories,
            "test": test_histories,
            "best_epoch": best_epoch,
            "best_loss": best_loss,
        }, history_path)
        print(f"学習履歴を {history_path} に保存しました。")

        # --- 結果表示 ---
        print(f"=== Epoch {epoch} finished for lambda={lmbda} ===")
        print(f"Best loss: {best_loss:.4f} at epoch {best_epoch}")
        print(f"Model saved to: {model_path}")
        print(f"History saved to: {history_path}")

        import matplotlib.pyplot as plt

        # トレーニング・テストループで保存した履歴から平均値リストを取り出す
        def avg_history(history_list, key):
            return [sum(h[key])/len(h[key]) for h in history_list]

        epochs = range(1, len(train_histories) + 1)
        plot_training_history(epochs, train_histories, test_histories, model_name, num_epochs, lmbda, history_path)

    #     # --- メモリ解放 ---
    # del model, optimizer, aux_optimizer, train_history, test_history
    # torch.cuda.empty_cache()  # GPUメモリ解放

    print("\n=== すべてのlambdaでの学習が完了しました ===")