import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops

def extract_features(rgb_image):
    """Fitur untuk analisis/visualisasi; bukan input model CNN."""
    arr = np.asarray(rgb_image, dtype=np.uint8)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
    edges = cv2.Canny(gray, 100, 200)

    # Kuantisasi 8-bit menjadi 32 level untuk GLCM.
    quantized = (gray // 8).astype(np.uint8)
    glcm = graycomatrix(
        quantized, distances=[1], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4],
        levels=32, symmetric=True, normed=True
    )

    features = {
        "intensity_mean": float(np.mean(gray)),
        "intensity_std": float(np.std(gray)),
        "intensity_min": int(np.min(gray)),
        "intensity_max": int(np.max(gray)),
        "hue_mean": float(np.mean(hsv[:, :, 0])),
        "saturation_mean": float(np.mean(hsv[:, :, 1])),
        "value_mean": float(np.mean(hsv[:, :, 2])),
        "edge_density": float(np.mean(edges > 0)),
        "edge_mean": float(np.mean(edges)),
    }
    for prop in ["contrast", "homogeneity", "energy", "correlation"]:
        vals = graycoprops(glcm, prop)
        features[f"glcm_{prop}_mean"] = float(np.mean(vals))
    return features

def make_feature_visuals(rgb_image, output_prefix):
    import matplotlib.pyplot as plt
    from pathlib import Path

    output_prefix = Path(output_prefix)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2HSV)
    edges = cv2.Canny(gray, 100, 200)

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes[0, 0].imshow(rgb_image); axes[0, 0].set_title("Citra RGB")
    axes[0, 1].hist(gray.ravel(), bins=32); axes[0, 1].set_title("Histogram Intensitas")
    axes[1, 0].imshow(hsv[:, :, 1], cmap="gray"); axes[1, 0].set_title("Kanal Saturation (HSV)")
    axes[1, 1].imshow(edges, cmap="gray"); axes[1, 1].set_title("Deteksi Tepi Canny")
    for ax in axes.ravel(): ax.axis("off") if ax.images else None
    fig.tight_layout()
    fig.savefig(output_prefix.with_suffix(".png"), dpi=150)
    plt.close(fig)
