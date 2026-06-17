import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ========== 配置区域（请在此处修改） ==========
# 1. 权重文件路径（必填）
WEIGHTS_FILE_PATH = r"D:\Pycharm\test\results\Caltech-6V_insTrue_cluTrue_ddcTrue_2026-04-09_20-08-43_seed2025_run1_weights_history.npz"

# 2. 保存路径（可选，默认在当前目录）
SAVE_DIR = os.path.dirname(os.path.abspath(__file__))

# 3. 图表风格配置
FIG_SIZE = (16, 7)  # 图表尺寸（宽，高），越大越清晰
DPI = 300  # 分辨率，300为论文标准
LINE_WIDTH = 3  # 线条粗细
FONT_SIZE_LABEL = 14  # 坐标轴标签字体
FONT_SIZE_TITLE = 16  # 标题字体
FONT_SIZE_LEGEND = 12  # 图例字体

# ========== 加载数据 ==========
print(f"[INFO] Loading weight data from:\n{WEIGHTS_FILE_PATH}")
if not os.path.exists(WEIGHTS_FILE_PATH):
    raise FileNotFoundError(f"找不到权重文件！请检查路径：{WEIGHTS_FILE_PATH}")

data = np.load(WEIGHTS_FILE_PATH, allow_pickle=True)
fea_weights = data["fea_weights"]  # [epochs, M, M]
clu_weights = data["clu_weights"]  # [epochs, M, M]
metrics = data["metrics"]  # [epochs, 2]
epochs = data["epochs"].item()
n_views = data["n_views"].item()
data_name = data["data_name"].item()

print(f"[INFO] Data loaded successfully!")
print(f"  Dataset: {data_name}")
print(f"  Epochs: {epochs}")
print(f"  Number of views: {n_views}")

# ========== 生成模态对列表 ==========
modal_pairs = []
pair_names = []
for u in range(n_views):
    for v in range(u + 1, n_views):
        modal_pairs.append((u, v))
        pair_names.append(f"$w^{{{u + 1}{v + 1}}}$")  # 论文LaTeX格式

# ========== 绘图全局设置 ==========
sns.set_style("whitegrid")
plt.rcParams.update({
    "font.sans-serif": ["DejaVu Sans"],
    "axes.unicode_minus": False,
    "axes.labelsize": FONT_SIZE_LABEL,
    "axes.titlesize": FONT_SIZE_TITLE,
    "axes.titleweight": "bold",
    "legend.fontsize": FONT_SIZE_LEGEND,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "grid.alpha": 0.3,
    "grid.linestyle": "--"
})
epoch_axis = np.arange(epochs)
palette = sns.color_palette("tab10", len(modal_pairs))  # 使用经典配色


# ========== 绘图函数：通用模板 ==========
def plot_single_weight_type(weights_data, title_suffix, save_suffix, y_label):
    """
    绘制单种类型的权重图
    """
    fig, ax = plt.subplots(figsize=FIG_SIZE)

    # 绘制所有权重曲线
    for idx, (u, v) in enumerate(modal_pairs):
        weight_series = weights_data[:, u, v]
        ax.plot(epoch_axis, weight_series,
                label=pair_names[idx],
                color=palette[idx],
                linewidth=LINE_WIDTH,
                alpha=0.9)

    # 叠加性能曲线（双Y轴）
    ax2 = ax.twinx()
    line_acc, = ax2.plot(epoch_axis, metrics[:, 0], color='crimson', linestyle=':',
                         linewidth=2.5, label='ACC', alpha=0.8)
    line_nmi, = ax2.plot(epoch_axis, metrics[:, 1], color='darkorange', linestyle=':',
                         linewidth=2.5, label='NMI', alpha=0.8)
    ax2.set_ylabel("Clustering Performance (ACC / NMI)", fontsize=FONT_SIZE_LABEL, color='crimson')
    ax2.tick_params(axis='y', labelcolor='crimson')

    # 图表配置
    ax.set_xlabel("Training Epoch", fontsize=FONT_SIZE_LABEL, fontweight='bold')
    ax.set_ylabel(y_label, fontsize=FONT_SIZE_LABEL, fontweight='bold')
    ax.set_title(f"{data_name} {title_suffix}", fontsize=FONT_SIZE_TITLE, fontweight='bold', pad=20)

    # 合并图例
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2,
              loc='upper center', bbox_to_anchor=(0.5, -0.12),  # 图例放在底部
              ncol=len(modal_pairs) + 2, fancybox=True, shadow=True)

    # 设置Y轴范围（从0开始）
    ax.set_ylim(bottom=0)
    ax.grid(True)

    # 调整布局，防止图例被截断
    plt.tight_layout()

    # 保存图片
    save_path = os.path.join(SAVE_DIR, f"{data_name}_Fig4_{save_suffix}.png")
    plt.savefig(save_path, dpi=DPI, bbox_inches='tight')
    print(f"[SUCCESS] 图表已保存至:\n{save_path}")

    # 显示图片
    plt.show()
    plt.close(fig)


# ========== 主程序：分别绘制两个图 ==========
if __name__ == '__main__':
    print("\n[STEP 1] 正在绘制【特征级权重图】...")
    plot_single_weight_type(
        weights_data=fea_weights,
        title_suffix="Feature-Level Reliable Contrastive Weights (FRCL)",
        save_suffix="Feature_Level",
        y_label="Feature-Level Weight Value"
    )

    print("\n[STEP 2] 正在绘制【簇级权重图】...")
    plot_single_weight_type(
        weights_data=clu_weights,
        title_suffix="Cluster-Level Reliable Contrastive Weights (CRCL)",
        save_suffix="Cluster_Level",
        y_label="Cluster-Level Weight Value"
    )

    print("\n[DONE] 所有图表绘制完成！")