"""Draw the fraud rate per segment as a bar chart."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def draw(table, average, path="segments.png"):
    data = table.sort_values("fraud_rate")
    colors = ["#C8102E" if r > 2 * average else "#8A9BB0" for r in data["fraud_rate"]]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    bars = ax.barh(data["segment"], 100 * data["fraud_rate"], color=colors, height=0.65)
    ax.axvline(100 * average, color="#1F3A5F", linestyle="--", linewidth=1.2, zorder=0)
    ax.bar_label(bars, labels=[f"{100 * r:.1f}%" for r in data["fraud_rate"]], padding=4, fontsize=10,
                 bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
    ax.text(100 * average + 0.08, -0.95, f"Average {100 * average:.2f}%", color="#1F3A5F", fontsize=9, va="center")
    ax.set_ylim(-1.3, len(data) - 0.4)
    ax.set_xlim(0, 100 * data["fraud_rate"].max() * 1.12)
    ax.set_title("Fraud rate by transaction segment", loc="left", fontsize=13, fontweight="bold")
    ax.xaxis.set_visible(False)
    ax.spines[["top", "right", "bottom", "left"]].set_visible(False)
    ax.tick_params(left=False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
