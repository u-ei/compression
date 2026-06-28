import os
import skimage.io
import skimage.util
import numpy as np
import glob
import shutil

# ----------------------------- #
#     パラメータ設定
# ----------------------------- #
image_size = 2048
split_pixel = 256
num_image = 300
typ = ["real", "imag"]
path = "/mnt/c/Users/ooish/compression/me/"
distances = np.round(np.arange(0.20, 1.00+0.001, 0.20), 2)
# distances = [0.10]
# z_range = "0.10"  # zの範囲
z_range = "0.20-1.00"
# p = 0.7  # frftのパラメータ

# ----------------------------- #
#    各distance, 各画像でループ
# ----------------------------- #
for typ_name in typ:
    print(f"Processing type: {typ_name}")
    input_dir_base  = os.path.join(path, f"data/re_im/z={z_range}/hol", typ_name, "img")
    output_dir_base = os.path.join(path, f"dataset/re_im/z={z_range}/hol_split_{split_pixel}", typ_name, "img")
    # input_dir_base  = os.path.join(path, f"data/re_im/random_phase/z={z_range}/hol", typ_name, "img")
    # output_dir_base = os.path.join(path, f"dataset/re_im/random_phase/z={z_range}/hol_split_{split_pixel}", typ_name, "img")
    # input_dir_base  = os.path.join(path, f"data/frft/random_phase/z={z_range}/p={p}", typ_name, "img")
    # output_dir_base = os.path.join(path, f"dataset/frft/random_phase/z={z_range}/p={p}/hol_split_{split_pixel}", typ_name, "img")
    os.makedirs(output_dir_base, exist_ok=True)

    for distance in distances:
        distance_str = f"{distance:.2f}"  # 例: "0.10"
        for idx in range(num_image):
            filename = f"z{distance_str}_idx{idx:03d}.png"
            img_path = os.path.join(input_dir_base, filename)

            if not os.path.exists(img_path):
                print(f"Warning: File not found: {img_path}")
                continue

            img = skimage.io.imread(img_path)
            if img.shape != (image_size, image_size):
                raise ValueError(f"Image size is not {image_size}x{image_size} ({filename}): {img.shape}")

            # 分割
            blocks = skimage.util.view_as_blocks(img, block_shape=(split_pixel, split_pixel))

            for r in range(blocks.shape[0]):
                for c in range(blocks.shape[1]):
                    output_filename = f"z{distance_str}_{idx:03d}_{r}_{c}.png"
                    output_path = os.path.join(output_dir_base, output_filename)
                    skimage.io.imsave(output_path, blocks[r, c], check_contrast=False)
            print(f"Processed {filename}")

print("全分割完了")


# train/test split for real/imag images
# 事前にreal/imagの画像が分割されていることを前提とする


# 設定
seed = 42
train_ratio = 0.8
# split_pixel = 256
# path = "/home/sekiguchi/.local/bin/myenv/image_compression/"
# z_range = "0.30-1.50"  # zの範囲（例: "0.30-1.50"）
# z_range = "0.10"  # zの範囲（例: "0.10"）
# p = 0.3

# ディレクトリ定義（入力と出力）
# real_dir = os.path.join(path, f"data/re_im/z=0.10/hol", "real", "img")
# imag_dir = os.path.join(path, f"data/re_im/z=0.10/hol", "imag", "img")
real_dir = os.path.join(path, f"dataset/re_im/z={z_range}/hol_split_{split_pixel}", "real", "img")
imag_dir = os.path.join(path, f"dataset/re_im/z={z_range}/hol_split_{split_pixel}", "imag", "img")
# real_dir = os.path.join(path, f"dataset/re_im/random_phase/z={z_range}/hol_split_{split_pixel}", "real", "img")
# imag_dir = os.path.join(path, f"dataset/re_im/random_phase/z={z_range}/hol_split_{split_pixel}", "imag", "img")
# real_dir = os.path.join(path, f"data/frft/z={z_range}/p={p}", "real", "npy")
# imag_dir = os.path.join(path, f"data/frft/z={z_range}/p={p}", "imag", "npy")
# real_dir = os.path.join(path, f"dataset/frft/random_phase/z={z_range}/p={p}/hol_split_{split_pixel}", "real", "img")
# imag_dir = os.path.join(path, f"dataset/frft/random_phase/z={z_range}/p={p}/hol_split_{split_pixel}", "imag", "img")

# real_out_base = os.path.join(path, f"dataset/frft/z={z_range}/p={p}", "npy/real")
# imag_out_base = os.path.join(path, f"dataset/frft/z={z_range}/p={p}", "npy/imag")


real_out_base = os.path.join(path, f"dataset/re_im/z={z_range}/hol_split_{split_pixel}", "real")
imag_out_base = os.path.join(path, f"dataset/re_im/z={z_range}/hol_split_{split_pixel}", "imag")
# real_out_base = os.path.join(path, f"dataset/re_im/random_phase/z={z_range}/hol_split_{split_pixel}", "real")
# imag_out_base = os.path.join(path, f"dataset/re_im/random_phase/z={z_range}/hol_split_{split_pixel}", "imag")
# real_out_base = os.path.join(path, f"dataset/frft/random_phase/z={z_range}/p={p}/hol_split_{split_pixel}", "real")
# imag_out_base = os.path.join(path, f"dataset/frft/random_phase/z={z_range}/p={p}/hol_split_{split_pixel}", "imag")

# 出力ディレクトリ作成
os.makedirs(os.path.join(real_out_base, "train"), exist_ok=True)
os.makedirs(os.path.join(real_out_base, "test"), exist_ok=True)
os.makedirs(os.path.join(imag_out_base, "train"), exist_ok=True)
os.makedirs(os.path.join(imag_out_base, "test"), exist_ok=True)

# real/imag 両方に存在するファイル名（basename）を取得
real_files = {os.path.basename(f): f for f in glob.glob(os.path.join(real_dir, "*.png"))}
imag_files = {os.path.basename(f): f for f in glob.glob(os.path.join(imag_dir, "*.png"))}
# real_files = {os.path.basename(f): f for f in glob.glob(os.path.join(real_dir, "*.npy"))}
# imag_files = {os.path.basename(f): f for f in glob.glob(os.path.join(imag_dir, "*.npy"))}
common_keys = sorted(list(set(real_files.keys()) & set(imag_files.keys())))
print(f"共通ペア数: {len(common_keys)}")

# ランダムにシャッフルして訓練／テストに分割
rng = np.random.RandomState(seed)
shuffled = common_keys.copy()
rng.shuffle(shuffled)
split_idx = int(len(shuffled) * train_ratio)
train_keys = shuffled[:split_idx]
test_keys = shuffled[split_idx:]

# # コピー関数
# def copy_pairs(keys, src_real, src_imag, dst_real_base, dst_imag_base, subset):
#     for key in keys:
#         shutil.copy2(src_real[key], os.path.join(dst_real_base, subset, key))
#         shutil.copy2(src_imag[key], os.path.join(dst_imag_base, subset, key))
#         # print(f"Copied {key} to {subset}")

# # コピー実行
# copy_pairs(train_keys, real_files, imag_files, real_out_base, imag_out_base, "train")
# copy_pairs(test_keys, real_files, imag_files, real_out_base, imag_out_base, "test")

# print("全ペアのコピー完了。")

# 移動用関数
def move_pairs(keys, src_real, src_imag, dst_real_base, dst_imag_base, subset):
    for key in keys:
        shutil.move(src_real[key], os.path.join(dst_real_base, subset, key))
        shutil.move(src_imag[key], os.path.join(dst_imag_base, subset, key))
        # print(f"Moved {key} to {subset}")

# ムーブ実行
move_pairs(train_keys, real_files, imag_files, real_out_base, imag_out_base, "train")
move_pairs(test_keys, real_files, imag_files, real_out_base, imag_out_base, "test")

print("全ペアの移動完了。")
