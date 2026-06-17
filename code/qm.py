import numpy as np
import matplotlib.pyplot as plt

def smooth(data, window=10):
    """移动平均平滑"""
    out = np.zeros_like(data)
    for i in range(data.shape[1]):
        for j in range(data.shape[0]):
            start = max(0, j - window // 2)
            end = min(data.shape[0], j + window // 2 + 1)
            out[j, i] = np.mean(data[start:end, i])
    return out

def plot_intra_loss_and_quality(npz_path, save_path=None):
    data = np.load(npz_path)
    intra_loss = data['intra_loss']   # [epochs, n_views]
    quality = data['quality']         # [epochs, n_views]
    n_views = data['n_views']
    epochs = np.arange(1, intra_loss.shape[0] + 1)

    # 平滑处理
    intra_loss_smoothed = smooth(intra_loss, window=10)

    fig, ax1 = plt.subplots(figsize=(10, 6))

    colors_loss = ['red', 'blue', 'green', 'orange', 'purple', 'brown']
    colors_q = ['lightcoral', 'lightskyblue', 'lightgreen', 'moccasin', 'plum', 'tan']

    # 绘制模态内损失（左 y 轴，对数坐标）
    for v in range(n_views):
        ax1.semilogy(epochs, intra_loss_smoothed[:, v],
                     color=colors_loss[v % len(colors_loss)],
                     linestyle='-', linewidth=1.5,
                     label=f'Modality {v+1} Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Intra-modal Loss (log scale)')
    ax1.tick_params(axis='y')
    ax1.grid(True, alpha=0.3, linestyle='--')

    # 绘制质量分数（右 y 轴）
    ax2 = ax1.twinx()
    for v in range(n_views):
        ax2.plot(epochs, quality[:, v],
                 color=colors_q[v % len(colors_q)],
                 linestyle='--', linewidth=1.5,
                 label=f'Modality {v+1} q')
    ax2.set_ylabel('Quality Score $q_m$')
    ax2.tick_params(axis='y')
    ax2.set_ylim(0.4, 0.9)  # 固定质量分数范围，使细节更清晰

    # 合并图例
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2,
               loc='upper right', ncol=2, fontsize=8)

    plt.title('Intra-modal Loss and Quality Score over Training (Caltech-5V)')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

plot_intra_loss_and_quality(
        r'D:\Pycharm\Refine_PDMC-RCL-main2\results\Caltech-5V_insTrue_cluTrue_ddcTrue_intraTrue_2026-05-11_19-45-28_seed0_item0.1_ctem1.0_li0.1_qb1.5_qe0.9_run5_intra_q_history.npz',
        'quality_curve.png'
)