import argparse
import json
import logging
import os
from dataclasses import dataclass, asdict
from typing import List, Optional, Tuple

import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

try:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
except ImportError:
    tk = None
    filedialog = None
    messagebox = None
    ttk = None


# Basic logging setup
logger = logging.getLogger("ecg_extractor")
logger.setLevel(logging.INFO)
handler = logging.StreamHandler()
formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
handler.setFormatter(formatter)
logger.addHandler(handler)


SUPPORTED_FORMATS = {".jpg", ".jpeg", ".png", ".pdf"}


@dataclass
class ECGFeatures:
    r_peaks: List[int]
    rr_intervals_ms: List[float]
    heart_rate_bpm: Optional[float]
    p_peaks: List[int]
    q_peaks: List[int]
    s_peaks: List[int]
    t_peaks: List[int]


def validate_image_path(path: str) -> bool:
    ext = os.path.splitext(path)[1].lower()
    if ext not in SUPPORTED_FORMATS:
        logger.error(f"Unsupported format: {ext}")
        return False
    if not os.path.exists(path):
        logger.error(f"File not found: {path}")
        return False
    return True


def read_image(path: str) -> Optional[np.ndarray]:
    if cv2 is None:
        logger.error("OpenCV (cv2) is required for image processing.")
        return None
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        logger.error("PDF input not yet supported in this minimal implementation.")
        return None
    img = cv2.imread(path)
    if img is None:
        logger.error("Failed to read image. It may be corrupted or unsupported.")
    return img


def enhance_image(img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    denoised = cv2.fastNlMeansDenoising(gray, h=10)
    # Contrast enhancement using CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)
    return enhanced


def detect_rotation_and_deskew(img: np.ndarray) -> np.ndarray:
    edges = cv2.Canny(img, 50, 150)
    lines = cv2.HoughLines(edges, 1, np.pi / 180, 200)
    angle = 0.0
    if lines is not None and len(lines) > 0:
        angles = []
        for rho_theta in lines[:50]:
            rho, theta = rho_theta[0]
            # Convert theta to degrees and normalize around 0 or 90
            deg = np.rad2deg(theta)
            deg = (deg + 90) % 180 - 90
            angles.append(deg)
        if angles:
            angle = float(np.median(angles))
            logger.info(f"Estimated rotation: {angle:.2f} degrees")
    if abs(angle) > 0.5:
        (h, w) = img.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        deskewed = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return deskewed
    return img


def detect_gridlines(img: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    # Simple gridline detection using morphological operations
    thresh = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 35, 10)
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 1))
    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 25))
    horizontal_lines = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, horizontal_kernel, iterations=1)
    vertical_lines = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, vertical_kernel, iterations=1)
    return horizontal_lines, vertical_lines


def calibrate_axes(horizontal_lines: np.ndarray, vertical_lines: np.ndarray) -> Tuple[float, float]:
    # Estimate grid spacing in pixels and assume standard ECG paper: 1 mm grid
    def spacing(mask: np.ndarray, axis: int) -> float:
        proj = mask.sum(axis=axis)
        positions = np.where(proj > proj.mean() * 1.5)[0]
        if len(positions) < 2:
            return 1.0
        diffs = np.diff(positions)
        diffs = diffs[diffs > 0]
        if len(diffs) == 0:
            return 1.0
        return float(np.median(diffs))

    vertical_spacing = spacing(vertical_lines, axis=0)
    horizontal_spacing = spacing(horizontal_lines, axis=1)

    # Assume 25 mm/s and 10 mm/mV standard; each small box 1 mm
    # pixels per small box = spacing
    time_scale_ms_per_pixel = (40.0 / 5.0) / vertical_spacing if vertical_spacing else 1.0  # 1 small box = 40 ms at 25 mm/s
    amplitude_scale_mv_per_pixel = (0.1 / horizontal_spacing) if horizontal_spacing else 1.0  # 1 small box = 0.1 mV
    return time_scale_ms_per_pixel, amplitude_scale_mv_per_pixel


def trace_waveform(img: np.ndarray) -> np.ndarray:
    # Extract the main waveform by finding the darkest pixel per column (rudimentary)
    inv = 255 - img
    column_max_indices = np.argmax(inv, axis=0)
    signal = img.shape[0] - column_max_indices  # invert vertical axis
    # Smooth signal
    signal = signal.astype(np.float32)
    window = 7
    kernel = np.ones(window) / window
    signal_smooth = np.convolve(signal, kernel, mode="same")
    return signal_smooth


def detect_peaks(signal: np.ndarray, distance: int = 50, prominence: float = 1.0) -> List[int]:
    # Simple peak detection using local maxima
    peaks = []
    last_peak = -distance
    for i in range(1, len(signal) - 1):
        if signal[i] > signal[i - 1] and signal[i] > signal[i + 1]:
            if i - last_peak >= distance:
                peaks.append(i)
                last_peak = i
    return peaks


def extract_features(signal: np.ndarray, time_scale_ms_per_pixel: float) -> ECGFeatures:
    r_peaks = detect_peaks(signal, distance=max(20, int(200 / time_scale_ms_per_pixel)), prominence=1.0)
    rr_intervals_ms = []
    for i in range(1, len(r_peaks)):
        rr_intervals_ms.append((r_peaks[i] - r_peaks[i - 1]) * time_scale_ms_per_pixel)
    heart_rate_bpm = None
    if rr_intervals_ms:
        mean_rr_ms = float(np.mean(rr_intervals_ms))
        heart_rate_bpm = 60000.0 / mean_rr_ms if mean_rr_ms > 0 else None
    # Placeholder detections for P, Q, S, T
    p_peaks, q_peaks, s_peaks, t_peaks = [], [], [], []
    # Basic heuristic near R peaks for Q and S (looking for local minima around R)
    for r in r_peaks:
        left = max(0, r - int(40 / time_scale_ms_per_pixel))
        right = min(len(signal) - 1, r + int(60 / time_scale_ms_per_pixel))
        segment = signal[left:right]
        if len(segment) > 0:
            q_rel = int(np.argmin(segment[: max(1, len(segment) // 2)]))
            s_rel = int(np.argmin(segment[max(1, len(segment) // 2):])) + max(1, len(segment) // 2)
            q_peaks.append(left + q_rel)
            s_peaks.append(left + s_rel)
    return ECGFeatures(
        r_peaks=r_peaks,
        rr_intervals_ms=rr_intervals_ms,
        heart_rate_bpm=heart_rate_bpm,
        p_peaks=p_peaks,
        q_peaks=q_peaks,
        s_peaks=s_peaks,
        t_peaks=t_peaks,
    )


def export_results(features: ECGFeatures, output_path: str) -> None:
    ext = os.path.splitext(output_path)[1].lower()
    if ext == ".json":
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(asdict(features), f, indent=2)
        logger.info(f"Saved JSON: {output_path}")
    elif ext == ".csv":
        import csv

        with open(output_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["metric", "value"])
            writer.writerow(["heart_rate_bpm", features.heart_rate_bpm if features.heart_rate_bpm is not None else ""])
            writer.writerow(["r_peaks", ";".join(map(str, features.r_peaks))])
            writer.writerow(["rr_intervals_ms", ";".join(map(lambda x: f"{x:.2f}", features.rr_intervals_ms))])
            writer.writerow(["p_peaks", ";".join(map(str, features.p_peaks))])
            writer.writerow(["q_peaks", ";".join(map(str, features.q_peaks))])
            writer.writerow(["s_peaks", ";".join(map(str, features.s_peaks))])
            writer.writerow(["t_peaks", ";".join(map(str, features.t_peaks))])
        logger.info(f"Saved CSV: {output_path}")
    else:
        logger.error("Unsupported export format. Use .json or .csv")


def visualize(img_color: np.ndarray, enhanced: np.ndarray, signal: np.ndarray, features: ECGFeatures, show_overlays: bool = True) -> None:
    if plt is None:
        logger.error("matplotlib is required for plotting.")
        return
    fig, axs = plt.subplots(2, 1, figsize=(12, 8))
    axs[0].imshow(cv2.cvtColor(img_color, cv2.COLOR_BGR2RGB))
    axs[0].set_title("Original ECG Image")
    axs[0].axis("off")

    axs[1].plot(signal, color="blue", label="Digitized waveform")
    if show_overlays:
        axs[1].scatter(features.r_peaks, signal[features.r_peaks], color="red", label="R")
        if features.q_peaks:
            axs[1].scatter(features.q_peaks, signal[features.q_peaks], color="green", label="Q")
        if features.s_peaks:
            axs[1].scatter(features.s_peaks, signal[features.s_peaks], color="orange", label="S")
    axs[1].set_title("Digitized waveform and detected features")
    axs[1].legend()
    axs[1].grid(True)

    plt.tight_layout()
    plt.show()


def process_file(path: str, output: Optional[str], show_plot: bool, save_log: Optional[str]) -> Optional[ECGFeatures]:
    if not validate_image_path(path):
        return None
    if save_log:
        fh = logging.FileHandler(save_log)
        fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(fh)

    img_color = read_image(path)
    if img_color is None:
        return None
    enhanced = enhance_image(img_color)
    deskewed = detect_rotation_and_deskew(enhanced)
    horiz, vert = detect_gridlines(deskewed)
    time_scale_ms_per_pixel, amplitude_scale_mv_per_pixel = calibrate_axes(horiz, vert)
    signal = trace_waveform(deskewed)
    features = extract_features(signal, time_scale_ms_per_pixel)

    logger.info(f"Heart rate (bpm): {features.heart_rate_bpm}")
    if output:
        export_results(features, output)

    if show_plot:
        visualize(img_color, deskewed, signal, features, show_overlays=True)

    return features


def parse_args():
    parser = argparse.ArgumentParser(description="ECG extractor CLI/GUI")
    parser.add_argument("--input", nargs="+", help="Input ECG image(s) (PNG/JPEG)")
    parser.add_argument("--output", help="Output results file (.csv or .json). If multiple inputs, suffix index is added.")
    parser.add_argument("--show-plot", action="store_true", help="Show digitized waveform plot")
    parser.add_argument("--log", help="Path to save session log file")
    parser.add_argument("--gui", action="store_true", help="Launch GUI")
    return parser.parse_args()


class ECGGUI:
    def __init__(self):
        if tk is None:
            raise RuntimeError("Tkinter not available. Install tkinter to use GUI.")
        self.root = tk.Tk()
        self.root.title("ECG Extractor")
        self.root.geometry("800x600")

        self.selected_files: List[str] = []
        self.features: Optional[ECGFeatures] = None
        self.signal: Optional[np.ndarray] = None
        self.img_color: Optional[np.ndarray] = None

        self._build_ui()

    def _build_ui(self):
        # Top frame for actions
        top = ttk.Frame(self.root)
        top.pack(fill=tk.X, padx=10, pady=10)

        ttk.Button(top, text="Upload Images", command=self.select_files).pack(side=tk.LEFT)
        ttk.Button(top, text="Process", command=self.process).pack(side=tk.LEFT, padx=5)
        ttk.Button(top, text="Export Results", command=self.export).pack(side=tk.LEFT, padx=5)
        ttk.Button(top, text="Help", command=self.show_help).pack(side=tk.LEFT, padx=5)

        # Status bar
        self.status = tk.StringVar(value="Ready")
        ttk.Label(self.root, textvariable=self.status).pack(fill=tk.X, padx=10)

        # Tree for results
        self.tree = ttk.Treeview(self.root, columns=("metric", "value"), show="headings")
        self.tree.heading("metric", text="Metric")
        self.tree.heading("value", text="Value")
        self.tree.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

    def select_files(self):
        files = filedialog.askopenfilenames(title="Select ECG images", filetypes=[("Images", "*.png;*.jpg;*.jpeg"), ("All", "*.*")])
        if files:
            self.selected_files = list(files)
            self.status.set(f"Selected {len(self.selected_files)} file(s)")

    def process(self):
        if not self.selected_files:
            messagebox.showwarning("No files", "Please select image files first.")
            return
        # Process first file for visualization; batch could be added
        path = self.selected_files[0]
        if not validate_image_path(path):
            messagebox.showerror("Unsupported", "Unsupported file format or file missing.")
            return
        self.img_color = read_image(path)
        if self.img_color is None:
            messagebox.showerror("Read error", "Failed to read image.")
            return
        enhanced = enhance_image(self.img_color)
        deskewed = detect_rotation_and_deskew(enhanced)
        horiz, vert = detect_gridlines(deskewed)
        time_scale_ms_per_pixel, _ = calibrate_axes(horiz, vert)
        self.signal = trace_waveform(deskewed)
        self.features = extract_features(self.signal, time_scale_ms_per_pixel)
        self.populate_results()
        self.status.set("Processing complete")

    def populate_results(self):
        for i in self.tree.get_children():
            self.tree.delete(i)
        if not self.features:
            return
        self.tree.insert("", tk.END, values=("heart_rate_bpm", f"{self.features.heart_rate_bpm:.2f}" if self.features.heart_rate_bpm else ""))
        self.tree.insert("", tk.END, values=("r_peaks", ";".join(map(str, self.features.r_peaks))))
        self.tree.insert("", tk.END, values=("rr_intervals_ms", ";".join(map(lambda x: f"{x:.2f}", self.features.rr_intervals_ms))))
        self.tree.insert("", tk.END, values=("q_peaks", ";".join(map(str, self.features.q_peaks))))
        self.tree.insert("", tk.END, values=("s_peaks", ";".join(map(str, self.features.s_peaks))))

    def export(self):
        if not self.features:
            messagebox.showwarning("No results", "No features to export. Process an image first.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("JSON", "*.json"), ("CSV", "*.csv")])
        if not path:
            return
        export_results(self.features, path)
        messagebox.showinfo("Export", f"Saved to {path}")

    def show_help(self):
        messagebox.showinfo("Help", "Upload ECG images (PNG/JPEG). Click Process to analyze. Export results to CSV/JSON.")

    def run(self):
        self.root.mainloop()


def main():
    args = parse_args()
    if args.gui:
        gui = ECGGUI()
        gui.run()
        return

    if not args.input:
        print("Use --gui for the graphical interface or provide --input for CLI.")
        return

    inputs: List[str] = args.input
    output = args.output
    show_plot = args.show_plot
    save_log = args.log

    if len(inputs) > 1 and output:
        base, ext = os.path.splitext(output)
        for idx, inp in enumerate(inputs):
            out_path = f"{base}_{idx}{ext}"
            process_file(inp, out_path, show_plot, save_log)
    else:
        process_file(inputs[0], output, show_plot, save_log)


if __name__ == "__main__":
    main()
