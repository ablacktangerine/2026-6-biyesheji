import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score, confusion_matrix
from scipy.optimize import linear_sum_assignment

# ========== 路径配置 ==========
def get_project_root():
    current_file = os.path.abspath(__file__)
    current_dir = os.path.dirname(current_file)
    return current_dir

PROJECT_ROOT = get_project_root()
sys.path.insert(0, PROJECT_ROOT)
print(f"[INFO] Project Root: {PROJECT_ROOT}")

# ========== 加载数据 ==========
try:
    from src.data.dataloader import load_data
except:
    sys.path.append(os.path.join(PROJECT_ROOT, "src"))
    sys.path.append(os.path.join(PROJECT_ROOT, "src", "data"))
    from dataloader import load_data

# ========== 标签对齐 ==========
def best_map(label, pred, n_clusters):
    cmat = confusion_matrix(label, pred)
    ri, ci = linear_sum_assignment(-cmat)
    new_pred = np.zeros(pred.shape, dtype=np.int64)
    for i, j in zip(ri, ci):
        new_pred[pred == j] = i
    return new_pred

# ========== 主实验 ==========
def run_single_modal_experiment(data_name="Caltech-6V"):
    print(f"\n========== Experiment 1: {data_name} Single Modality Quality ==========")

    # 加载数据
    print(f"[Step 1] Loading dataset: {data_name}")
    dataset, view_dims, n_views, n_clusters, data_size = load_data(data_name)
    labels = np.squeeze(dataset.labels)
    views = dataset.data_views

    print(f"  Samples: {data_size}, Views: {n_views}, Clusters: {n_clusters}")
    print(f"  View dims: {view_dims}")

    # K-Means 聚类
    print(f"\n[Step 2] Running K-Means on each modality...")
    results = {"modality": [], "ACC": [], "NMI": []}

    for m in range(n_views):
        print(f"  Processing Modality {m+1}/{n_views}...")
        kmeans = KMeans(n_clusters=n_clusters, n_init=100, random_state=100)
        y_pred = kmeans.fit_predict(views[m])
        y_pred_aligned = best_map(labels, y_pred, n_clusters)

        acc = np.sum(y_pred_aligned == labels) / len(labels)
        nmi = normalized_mutual_info_score(labels, y_pred_aligned)

        results["modality"].append(f"View {m+1}")
        results["ACC"].append(acc)
        results["NMI"].append(nmi)
        print(f"    Done! ACC = {acc:.4f}, NMI = {nmi:.4f}")

    # ========== 绘图（论文风格，无中文） ==========
    print(f"\n[Step 3] Generating plot...")
    sns.set_style("whitegrid")
    plt.rcParams["axes.unicode_minus"] = False

    x = np.arange(n_views)
    width = 0.35
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.bar(x - width/2, results["ACC"], width, label='ACC', color='#1f77b4', alpha=0.8)
    ax.bar(x + width/2, results["NMI"], width, label='NMI', color='#2ca02c', alpha=0.8)

    ax.set_xlabel('Modality', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title(f'{data_name} Single-Modality K-Means Performance', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(results["modality"], fontsize=11)
    ax.legend(fontsize=11)
    ax.set_ylim(0, 1.0)
    ax.grid(axis='y', alpha=0.3)

    def autolabel(rects):
        for rect in rects:
            h = rect.get_height()
            ax.text(rect.get_x()+rect.get_width()/2., h+0.01, f'{h:.3f}', ha='center', va='bottom', fontsize=10)

    autolabel(ax.containers[0])
    autolabel(ax.containers[1])

    plt.tight_layout()
    save_img = os.path.join(PROJECT_ROOT, f"{data_name}_Fig3_SingleModal.png")
    plt.savefig(save_img, dpi=300, bbox_inches='tight')
    print(f"  Figure saved to: {save_img}")

    # 保存数值结果
    save_txt = os.path.join(PROJECT_ROOT, f"{data_name}_Fig3_Results.txt")
    with open(save_txt, 'w') as f:
        f.write(f"========== {data_name} Single Modality Results ==========\n")
        f.write(f"Modality\tACC\tNMI\n")
        for i in range(n_views):
            f.write(f"{results['modality'][i]}\t{results['ACC'][i]:.4f}\t{results['NMI'][i]:.4f}\n")
    print(f"  Results saved to: {save_txt}")

    print("\n========== Experiment 1 Finished! ==========")
    return results

# ========== 运行 ==========
if __name__ == '__main__':
    # 可修改：Caltech-3V / Caltech-4V / Caltech-5V / BDGP / NUS10
    run_single_modal_experiment("Caltech-6V")