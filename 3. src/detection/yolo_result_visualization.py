import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

project_path = Path(__file__).resolve().parent.parent.parent
plot_path = project_path / "5. results" / "plots"

plot_path.mkdir(parents=True, exist_ok=True)

metrics = ["Precision", "Recall", "mAP@50", "mAP@50-95"]
scores = [97.4, 97.9, 98.8, 76.8]

plt.figure(figsize=(9, 6))

bars = plt.bar(metrics, scores)

plt.title("YOLOv8n - Object Detection Performance")
plt.xlabel("Metrics")
plt.ylabel("Score (%)")
plt.ylim(0, 110)
plt.yticks(np.arange(0, 101, 20))

plt.bar_label(bars, fmt="%.1f%%", padding=3)

plt.grid(axis="y", linestyle="--", alpha=0.5)
plt.gca().set_axisbelow(True)

plt.tight_layout()

plt.savefig(
    plot_path / "yolo_performance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Performance graph saved:", plot_path / "yolo_performance.png")