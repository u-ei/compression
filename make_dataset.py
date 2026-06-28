import numpy as np
import cwo.diffract as diffract
import cwo.utils as cwo
import os


# params
class DiffractionParams:
    def __init__(self, px, py, wavelength):
        self.px = px
        self.py = py
        self.wavelength = wavelength

    def get_pitch(self):
        return self.px, self.py

    def get_wavelength(self):
        return self.wavelength


def create_dataset_re_im():
    # パラメータ設定
    wavelength = 520e-9
    px = 6.4e-6
    py = 6.4e-6
    z_list = [0.20, 0.40, 0.60, 0.80, 1.00]

    path = "/mnt/c/Users/ooish/compression/me"

    input_dir = os.path.join(path, "data/original")
    output_dir_real = os.path.join(path, "data/re_im/z=0.20-1.00/hol/real")
    output_dir_imag = os.path.join(path, "data/re_im/z=0.20-1.00/hol/imag")

    os.makedirs(output_dir_real, exist_ok=True)
    os.makedirs(output_dir_imag, exist_ok=True)
    os.makedirs(os.path.join(output_dir_real, "img"), exist_ok=True)
    os.makedirs(os.path.join(output_dir_real, "txt"), exist_ok=True)
    os.makedirs(os.path.join(output_dir_imag, "img"), exist_ok=True)
    os.makedirs(os.path.join(output_dir_imag, "txt"), exist_ok=True)

    prop = diffract.Diffract()
    params = DiffractionParams(px, py, wavelength)

    for idx in range(0, 301):
        for z in z_list:
            img_path = os.path.join(input_dir, f"{idx:04d}.png")

            if not os.path.exists(img_path):
                print(f"{img_path} が存在しません。スキップします。")
                continue

            # 画像読み込み
            a = cwo.load_img(img_path)

            # 必要なら float にする
            a = a.astype(np.float32)

            # もし入力画像を「強度画像」として扱うなら、振幅にするため sqrt
            # 不要ならこの行は消してOK
            # a = np.sqrt(a)

            # ゼロパディング
            a = cwo.pad(a)

            # 角スペクトル法
            a = prop.angular(a, z, params)

            # 中央切り出し
            a = cwo.extract(a)

            # 出力ファイル名
            suffix = f"z{z:.2f}_idx{idx:03d}"
            real_out_img = os.path.join(output_dir_real, f"img/{suffix}.png")
            imag_out_img = os.path.join(output_dir_imag, f"img/{suffix}.png")
            real_out_txt = os.path.join(output_dir_real, f"txt/{suffix}.txt")
            imag_out_txt = os.path.join(output_dir_imag, f"txt/{suffix}.txt")

            # 保存
            cwo.save_minmax_as_txt(real_out_txt, np.real(a))
            cwo.save_minmax_as_txt(imag_out_txt, np.imag(a))
            cwo.save_img(real_out_img, np.real(a))
            cwo.save_img(imag_out_img, np.imag(a))

            print(f"保存完了: {suffix}")


create_dataset_re_im()