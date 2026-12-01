import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

project_path = Path(__file__).resolve().parent.parent
plot_path = project_path / "5. results" / "plots"
plot_path.mkdir(parents=True, exist_ok=True)

metrics = ["Accuracy", "Precision", "Recall", "F1-score"]

cnn_scores = [89.30, 89.05, 89.43, 89.19]
mobilenet_scores = [76.74, 76.37, 76.37, 76.37]

x = np.arange(len(metrics))
width = 0.32

plt.figure(figsize=(10, 8))

bar1 = plt.bar(x - width/2, cnn_scores, width, label="Custom CNN")
bar2 = plt.bar(x + width/2, mobilenet_scores, width, label="MobileNetV2")

plt.title("Custom CNN vs MobileNetV2")
plt.xlabel("Metrics")
plt.ylabel("Score (%)")
plt.xticks(x, metrics)
plt.ylim(0, 110)
plt.yticks(np.arange(0, 101, 20))

plt.bar_label(bar1, fmt="%.2f%%", padding=3)
plt.bar_label(bar2, fmt="%.2f%%", padding=3)

plt.legend(loc="upper left")
plt.grid(axis="y", linestyle="--", alpha=0.5)
plt.gca().set_axisbelow(True)

plt.tight_layout()

plt.savefig(
    plot_path / "model_comparison.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()