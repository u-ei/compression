from pathlib import Path
import json
import h5py
import numpy as np
from PIL import Image


SOURCE_DIR = Path(r"C:\Users\ooish\compression\me\taiwa")
OUT_DIR = Path("wavefront_export")
OUT_DIR.mkdir(exist_ok=True)

FILES = {
    "infocus": SOURCE_DIR / "InfocusWavefront.mat",
    "defocus": SOURCE_DIR / "DefocusWavefront.mat",
}


def load_wavefront_from_mat(path):
    with h5py.File(path, "r") as f:
        raw = f["Wavefront"][()]

    # MATLAB 7.3では複素数が real / imag に分かれて保存されることがある
    if raw.dtype.fields and {"real", "imag"}.issubset(raw.dtype.fields):
        wavefront = raw["real"] + 1j * raw["imag"]
        wavefront = wavefront.T
    else:
        wavefront = np.asarray(raw)

    return wavefront


def normalize_to_uint8(values, lower_percentile=1, upper_percentile=99):
    finite = values[np.isfinite(values)]

    if finite.size == 0:
        return np.zeros(values.shape, dtype=np.uint8)

    vmin, vmax = np.percentile(finite, [lower_percentile, upper_percentile])

    if vmax <= vmin:
        vmin, vmax = finite.min(), finite.max()

    if vmax <= vmin:
        return np.zeros(values.shape, dtype=np.uint8)

    scaled = (values - vmin) / (vmax - vmin)
    return (np.clip(scaled, 0, 1) * 255).astype(np.uint8)


def save_png(path, values):
    image = normalize_to_uint8(values)
    Image.fromarray(image, mode="L").save(path)


def main():
    infocus = load_wavefront_from_mat(FILES["infocus"])
    defocus = load_wavefront_from_mat(FILES["defocus"])

    np.savez_compressed(
        OUT_DIR / "wavefronts_complex.npz",
        infocus=infocus,
        defocus=defocus,
    )

    for name, wavefront in {
        "infocus": infocus,
        "defocus": defocus,
    }.items():
        save_png(OUT_DIR / f"{name}_amplitude.png", np.abs(wavefront))
        save_png(OUT_DIR / f"{name}_phase.png", np.angle(wavefront))
        save_png(OUT_DIR / f"{name}_real.png", wavefront.real)
        save_png(OUT_DIR / f"{name}_imag.png", wavefront.imag)

    print("saved:", OUT_DIR.resolve())
    print("infocus:", infocus.shape, infocus.dtype)
    print("defocus:", defocus.shape, defocus.dtype)


if __name__ == "__main__":
    main()