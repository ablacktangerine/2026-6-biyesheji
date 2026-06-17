import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ========== 配置区域：填入你的两个数据文件路径 ==========
# 实验组 A：纯 PDMC-RCL (intraFalse)
PATH_BASE = r"D:\Pycharm\Refine_PDMC-RCL-main2\results\Caltech-5V_insTrue_cluTrue_ddcTrue_intraFalse_2026-04-10_12-14-09_seed2025_item0.1_ctem1.0_li0.1_qb1.5_qe0.9_run6_exp23_data.npz"

# 实验组 B：改进版 (intraTrue)
PATH_INTRA = r"D:\Pycharm\Refine_PDMC-RCL-main2\results\Caltech-5V_insTrue_cluTrue_ddcTrue_intraTrue_2026-04-10_12-17-37_seed2025_item0.1_ctem1.0_li0.1_qb1.5_qe0.9_run10_exp23_data.npz"

SAVE_DIR = os.path.dirname(os.path.abspath(__file__))
DPI = 300

# ========== 绘图全局设置 ==========
sns.set_style("whitegrid")
plt.rcParams.update({
    "font.sans-serif": ["DejaVu Sans", "SimHei"],
    "axes.unicode_minus": False,
    "axes.labelsize": 14,
    "axes.titlesize": 16,
    "axes.titleweight": "bold",
    "legend.fontsize": 11,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "grid.alpha": 0.3,
    "figure.dpi": DPI
})


# ========== 核心绘图函数 ==========
def plot_single_dataset(npz_path, suffix):
    # 加载数据
    data = np.load(npz_path, allow_pickle=True)

    # 提取核心数据
    fea_weights = data["fea_weights"]
    clu_weights = data["clu_weights"]
    metrics = data["metrics"]
    loss_history = data["loss"]
    epochs = data["epochs"].item()
    n_views = data["n_views"].item()
    data_name = data["data_name"].item()

    # 标题标签适配
    try:
        use_intra = data["use_intra_loss"].item()
        title_tag = " (With Intra-Loss)" if use_intra else " (Baseline, w/o Intra)"
    except:
        title_tag = ""

    epoch_axis = np.arange(epochs)

    # 生成模态对与标签
    modal_pairs = []
    pair_names = []
    for u in range(n_views):
        for v in range(u + 1, n_views):
            modal_pairs.append((u, v))
            pair_names.append(f"$w^{{{u + 1}{v + 1}}}$")
    palette = sns.color_palette("tab10", len(modal_pairs))

    # ========== Fig.4 权重动态图（保持不变） ==========
    print(f"\n正在绘制 {suffix} 的 Fig.4...")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(18, 14), sharex=True)

    plt.subplots_adjust(hspace=0.45, bottom=0.25)

    max_legend_col = 6
    ncol_leg = min(max_legend_col, len(modal_pairs) + 2)

    # --- 子图1：特征级权重 ---
    for idx, (u, v) in enumerate(modal_pairs):
        ax1.plot(epoch_axis, fea_weights[:, u, v], label=pair_names[idx],
                 color=palette[idx], linewidth=2.5, alpha=0.9)
    ax1_twin = ax1.twinx()
    line_acc1, = ax1_twin.plot(epoch_axis, metrics[:, 0], color='crimson', linestyle=':', linewidth=2, label='ACC',
                               alpha=0.7)
    line_nmi1, = ax1_twin.plot(epoch_axis, metrics[:, 1], color='darkorange', linestyle=':', linewidth=2, label='NMI',
                               alpha=0.7)

    ax1.set_ylabel("Feature-Level Weight (NMI-based)", fontweight='bold')
    ax1.set_title(f"{data_name} Feature-Level Weights {title_tag}", fontweight='bold', pad=15)
    ax1.grid(True)

    # --- 子图2：簇级权重 ---
    for idx, (u, v) in enumerate(modal_pairs):
        ax2.plot(epoch_axis, clu_weights[:, u, v], label=pair_names[idx],
                 color=palette[idx], linewidth=2.5, linestyle='--', alpha=0.9)
    ax2_twin = ax2.twinx()
    line_acc2, = ax2_twin.plot(epoch_axis, metrics[:, 0], color='crimson', linestyle=':', linewidth=2, label='ACC',
                               alpha=0.7)
    line_nmi2, = ax2_twin.plot(epoch_axis, metrics[:, 1], color='darkorange', linestyle=':', linewidth=2, label='NMI',
                               alpha=0.7)

    ax2.set_xlabel("Training Epoch", fontweight='bold')
    ax2.set_ylabel("Cluster-Level Weight (MMD-based)", fontweight='bold')
    ax2.set_title(f"{data_name} Cluster-Level Weights {title_tag}", fontweight='bold', pad=15)
    ax2.grid(True)

    # 合并图例
    lines_fea, labels_fea = ax1.get_legend_handles_labels()
    lines_metric, labels_metric = ax1_twin.get_legend_handles_labels()
    fig.legend(lines_fea + lines_metric, labels_fea + labels_metric,
               loc='lower center',
               bbox_to_anchor=(0.5, 0.02),
               ncol=ncol_leg,
               frameon=True,
               fancybox=True,
               shadow=True,
               fontsize=10,
               borderaxespad=0)

    # 保存图片
    save_path = os.path.join(SAVE_DIR, f"{data_name}_Fig4_{suffix}.png")
    plt.savefig(save_path, dpi=DPI, bbox_inches='tight', pad_inches=0.2)
    print(f"[OK] Fig.4 已保存至: {save_path}")
    plt.show()
    plt.close(fig)

    # ========== Fig.5 收敛性图（图例移至右下角） ==========
    print(f"\n正在绘制 {suffix} 的 Fig.5...")
    fig, ax_acc = plt.subplots(figsize=(14, 8))

    # 保留右侧预留空间
    plt.subplots_adjust(right=0.8)

    # 左侧 Y 轴：ACC / NMI 聚类指标
    color_acc = '#1f77b4'
    color_nmi = '#2ca02c'
    ax_acc.set_xlabel('Training Epoch', fontweight='bold')
    ax_acc.set_ylabel('Clustering Performance (ACC / NMI)', fontweight='bold', color='#333333')
    line_acc, = ax_acc.plot(epoch_axis, metrics[:, 0], color=color_acc, linewidth=2.5, label='ACC')
    line_nmi, = ax_acc.plot(epoch_axis, metrics[:, 1], color=color_nmi, linewidth=2.5, label='NMI', linestyle='--')
    ax_acc.tick_params(axis='y', labelcolor='#333333')
    ax_acc.set_ylim([0, 1.0])
    ax_acc.grid(True, axis='y')

    # 右侧 Y 轴：Loss 损失值
    ax_loss = ax_acc.twinx()
    color_loss = '#d62728'
    ax_loss.set_ylabel('Total Loss Value', fontweight='bold', color=color_loss)
    line_loss, = ax_loss.plot(epoch_axis, loss_history, color=color_loss, linewidth=2.5, label='Total Loss', alpha=0.8)
    ax_loss.tick_params(axis='y', labelcolor=color_loss)

    # 【修改】图例放置在右下角空白处
    lines = [line_acc, line_nmi, line_loss]
    labels = [l.get_label() for l in lines]
    ax_acc.legend(lines, labels,
                  loc='lower left',  # 图例自身的左下角为锚点
                  bbox_to_anchor=(1.03, 0.15),  # 锚点放在图外右下角
                  ncol=1,
                  fancybox=True,
                  shadow=True,
                  borderaxespad=0)

    ax_acc.set_title(f'{data_name} Convergence Analysis {title_tag}', fontweight='bold', pad=20)

    # 保存图片
    save_path = os.path.join(SAVE_DIR, f"{data_name}_Fig5_{suffix}.png")
    plt.savefig(save_path, dpi=DPI, bbox_inches='tight', pad_inches=0.2)
    print(f"[OK] Fig.5 已保存至: {save_path}")
    plt.show()
    plt.close(fig)


# ========== 主程序入口 ==========
if __name__ == '__main__':
    os.makedirs(SAVE_DIR, exist_ok=True)

    if os.path.exists(PATH_BASE):
        plot_single_dataset(PATH_BASE, "Baseline")
    else:
        print(f"[WARN] 未找到 Baseline 数据文件：{PATH_BASE}，跳过...")

    if os.path.exists(PATH_INTRA):
        plot_single_dataset(PATH_INTRA, "With_Intra")
    else:
        print(f"[WARN] 未找到 Intra 数据文件：{PATH_INTRA}，跳过...")

    print("\n[DONE] 所有图表生成完毕！")