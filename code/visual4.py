import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ========== 配置区域（请在此处修改） ==========
# 1. 权重文件路径（必填）
WEIGHTS_FILE_PATH = r"D:\Pycharm\Refine_PDMC-RCL-main2\results\Caltech-6V_insTrue_cluTrue_ddcTrue_intraTrue_2026-04-10_15-16-22_seed2025_item0.1_ctem1.0_li0.1_qb1.5_qe0.9_run7_exp23_data.npz"

# 2. 保存路径（可选，默认在当前目录）
SAVE_DIR = os.path.dirname(os.path.abspath(__file__))

# 3. 图表基础风格配置
FIG_SIZE = (16, 14)  # 稍微增加高度，确保图例空间
DPI = 300
LINE_WIDTH = 3
FONT_SIZE_LABEL = 14
FONT_SIZE_TITLE = 16
BASE_FONT_SIZE_LEGEND = 13

# ========== 加载数据 ==========
print(f"[INFO] Loading weight data from:\n{WEIGHTS_FILE_PATH}")
if not os.path.exists(WEIGHTS_FILE_PATH):
    raise FileNotFoundError(f"找不到权重文件！请检查路径：{WEIGHTS_FILE_PATH}")

data = np.load(WEIGHTS_FILE_PATH, allow_pickle=True)
fea_weights = data["fea_weights"]
clu_weights = data["clu_weights"]
metrics = data["metrics"]
epochs = data["epochs"].item()
n_views = data["n_views"].item()
data_name = data["data_name"].item()

print(f"[INFO] Data loaded successfully! (Views: {n_views})")

# ========== 生成模态对列表 ==========
modal_pairs = []
pair_names = []
for u in range(n_views):
    for v in range(u + 1, n_views):
        modal_pairs.append((u, v))
        pair_names.append(f"$w^{{{u + 1}{v + 1}}}$")

# ========== 【修复】安全的动态图例参数（确保不被挤出） ==========
n_modal_pairs = len(modal_pairs)
# 只动态调整列数，位置和留白固定为安全值
if n_modal_pairs <= 3:
    legend_ncol = n_modal_pairs + 2
else:
    legend_ncol = 6  # 超过3对一律6列，最稳妥

# 【关键修复】强制预留足够的底部空间
SAFE_BOTTOM_PADDING = 0.18
SAFE_LEGEND_Y = 0.06  # 正数表示从底部往上，绝对安全

# ========== 绘图全局设置 ==========
sns.set_style("whitegrid")
plt.rcParams.update({
    "font.sans-serif": ["DejaVu Sans"],
    "axes.unicode_minus": False,
    "axes.labelsize": FONT_SIZE_LABEL,
    "axes.titlesize": FONT_SIZE_TITLE,
    "axes.titleweight": "bold",
    "legend.fontsize": BASE_FONT_SIZE_LEGEND,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "grid.alpha": 0.3,
    "grid.linestyle": "--"
})
epoch_axis = np.arange(epochs)
palette = sns.color_palette("tab10", n_modal_pairs)

# ========== 绘制合并图 ==========
print("\n[STEP] 正在绘制合并图...")
fig, (ax_fea, ax_clu) = plt.subplots(2, 1, figsize=FIG_SIZE, sharex=True)

# 【修复】强制使用安全布局
plt.subplots_adjust(hspace=0.32, bottom=SAFE_BOTTOM_PADDING)

# --- 上子图：特征级 ---
for idx, (u, v) in enumerate(modal_pairs):
    ax_fea.plot(epoch_axis, fea_weights[:, u, v],
                label=pair_names[idx], color=palette[idx],
                linewidth=LINE_WIDTH, alpha=0.9)

ax_fea_twin = ax_fea.twinx()
line_acc, = ax_fea_twin.plot(epoch_axis, metrics[:, 0], color='crimson', linestyle=':', linewidth=2.5, label='ACC', alpha=0.8)
line_nmi, = ax_fea_twin.plot(epoch_axis, metrics[:, 1], color='darkorange', linestyle=':', linewidth=2.5, label='NMI', alpha=0.8)
ax_fea_twin.set_ylabel("Clustering Performance", fontsize=FONT_SIZE_LABEL, color='crimson', fontweight='bold')
ax_fea_twin.tick_params(axis='y', labelcolor='crimson')

ax_fea.set_ylabel("Feature-Level Weight", fontsize=FONT_SIZE_LABEL, fontweight='bold')
ax_fea.set_title(f"{data_name} Feature-Level Weights (FRCL)", fontsize=FONT_SIZE_TITLE, fontweight='bold', pad=20)
ax_fea.set_ylim(bottom=0)
ax_fea.grid(True)

# --- 下子图：簇级 ---
for idx, (u, v) in enumerate(modal_pairs):
    ax_clu.plot(epoch_axis, clu_weights[:, u, v],
                label=pair_names[idx], color=palette[idx],
                linewidth=LINE_WIDTH, linestyle='--', alpha=0.9)

ax_clu_twin = ax_clu.twinx()
ax_clu_twin.plot(epoch_axis, metrics[:, 0], color='crimson', linestyle=':', linewidth=2.5, alpha=0.8)
ax_clu_twin.plot(epoch_axis, metrics[:, 1], color='darkorange', linestyle=':', linewidth=2.5, alpha=0.8)
ax_clu_twin.set_ylabel("Clustering Performance", fontsize=FONT_SIZE_LABEL, color='crimson', fontweight='bold')
ax_clu_twin.tick_params(axis='y', labelcolor='crimson')

ax_clu.set_xlabel("Training Epoch", fontsize=FONT_SIZE_LABEL, fontweight='bold')
ax_clu.set_ylabel("Cluster-Level Weight", fontsize=FONT_SIZE_LABEL, fontweight='bold')
ax_clu.set_title(f"{data_name} Cluster-Level Weights (CRCL)", fontsize=FONT_SIZE_TITLE, fontweight='bold', pad=20)
ax_clu.set_ylim(bottom=0)
ax_clu.grid(True)

# --- 【修复】强制显示图例（使用 Figure 图例，位置绝对安全） ---
lines_1, labels_1 = ax_fea.get_legend_handles_labels()
lines_2, labels_2 = ax_fea_twin.get_legend_handles_labels()

# 【关键】使用 fig.legend，loc='lower center' 配合 bbox_to_anchor=(0.5, y)
# y 设为 0.03 (正数)，表示在画布底部往上 3% 的位置，绝对不会丢
fig.legend(lines_1 + lines_2, labels_1 + labels_2,
           loc='lower center',
           bbox_to_anchor=(0.5, SAFE_LEGEND_Y),
           ncol=legend_ncol,
           fancybox=True,
           shadow=True,
           borderaxespad=0,
           frameon=True)

# --- 保存 ---
save_path = os.path.join(SAVE_DIR, f"{data_name}_Fig4_Combined.png")
plt.savefig(save_path, dpi=DPI, bbox_inches='tight', pad_inches=0.3)
print(f"[SUCCESS] 图片已保存至:\n{save_path}")

plt.show()
plt.close(fig)
print("\n[DONE] 完成！")