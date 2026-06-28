from PIL import Image, ImageOps
import os
import random

# =========================
# 設定
# =========================
input_dir = "data/input_image"
output_dir = "data/original"

pick_num = 300
min_short_side = 200
resize_size = 2048

random.seed(42)

extensions = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")

os.makedirs(output_dir, exist_ok=True)

# Pillowのリサイズ設定
try:
    resample_filter = Image.Resampling.LANCZOS
except AttributeError:
    resample_filter = Image.LANCZOS


# =========================
# 画像を集める
# =========================
image_paths = []

for root, dirs, files in os.walk(input_dir):
    for filename in files:
        if filename.lower().endswith(extensions):
            img_path = os.path.join(root, filename)
            image_paths.append(img_path)

print(f"見つかった画像数: {len(image_paths)}")


# =========================
# 短辺300px以上で足切り
# =========================
valid_paths = []

for img_path in image_paths:
    try:
        with Image.open(img_path) as img:
            img = ImageOps.exif_transpose(img)
            w, h = img.size
            short_side = min(w, h)

            if short_side >= min_short_side:
                valid_paths.append(img_path)

    except Exception as e:
        print(f"読み込みエラー: {img_path}")
        print(e)

print(f"短辺{min_short_side}px以上の画像数: {len(valid_paths)}")


# =========================
# ランダムに300枚選ぶ
# =========================
if len(valid_paths) < pick_num:
    print(f"注意: 条件を満たす画像が{pick_num}枚未満です。{len(valid_paths)}枚だけ処理します。")
    selected_paths = valid_paths
else:
    selected_paths = random.sample(valid_paths, pick_num)


# =========================
# 中央正方形crop → 2048×2048にリサイズ → 保存
# =========================
count = 0

for img_path in selected_paths:
    try:
        with Image.open(img_path) as img:
            img = ImageOps.exif_transpose(img)
            img = img.convert("RGB")

            w, h = img.size



            # 2048×2048にリサイズ
            resized = img.resize((resize_size, resize_size), resample_filter)

            count += 1
            output_filename = f"{count:04d}.png"
            output_path = os.path.join(output_dir, output_filename)

            resized.save(output_path)

            print(f"保存: {output_path}  元画像: {os.path.basename(img_path)}")

    except Exception as e:
        print(f"処理エラー: {img_path}")
        print(e)

print(f"完了: {count}枚保存しました")