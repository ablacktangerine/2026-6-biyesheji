import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import seaborn as sns
import sys

# ========== 【必须填写】配置区域 ==========
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
DATA_NAME = "Caltech-5V"  # 论文用的是 Caltech-5V

# 填入你刚生成的4个模型路径
PATH_EPOCH_0 = r"D:\Pycharm\Refine_PDMC-RCL-main2\models\Caltech-5V_insTrue_cluTrue_ddcTrue_intraTrue_2026-04-10_19-37-33_seed2025_item0.1_ctem1.0_li0.1_qb1.5_qe0.9_run1_epoch0.pth"
PATH_EPOCH_50 = r"D:\Pycharm\Refine_PDMC-RCL-main2\models\Caltech-5V_insTrue_cluTrue_ddcTrue_intraTrue_2026-04-10_19-37-33_seed2025_item0.1_ctem1.0_li0.1_qb1.5_qe0.9_run1_epoch50.pth"
PATH_EPOCH_100 = r"D:\Pycharm\Refine_PDMC-RCL-main2\models\Caltech-5V_insTrue_cluTrue_ddcTrue_intraTrue_2026-04-10_19-37-33_seed2025_item0.1_ctem1.0_li0.1_qb1.5_qe0.9_run1_epoch100.pth"
PATH_EPOCH_199 = r"D:\Pycharm\Refine_PDMC-RCL-main2\models\Caltech-5V_insTrue_cluTrue_ddcTrue_intraTrue_2026-04-10_19-37-33_seed2025_item0.1_ctem1.0_li0.1_qb1.5_qe0.9_run1_epoch199.pth"

SAVE_FIG = "tsne_training_dynamics.png"
DPI = 300

# ========== 加载项目模块 ==========
sys.path.insert(0, r"D:\Pycharm\Refine_PDMC-RCL-main2")
from src.data.dataloader import load_data
from src.models.network import Network

# ========== 加载数据集 ==========
dataset, view_dims, n_views, n_clusters, data_size = load_data(DATA_NAME)
print(f"[INFO] 数据集：{DATA_NAME}")


# ========== 工具函数：提取特征 ==========
def extract_features(model_path):
    print(f"[INFO] 加载: {os.path.basename(model_path)}")
    checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)

    model = Network(
        checkpoint["n_views"],
        checkpoint["n_clusters"],
        checkpoint["view_dims"],
        256
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    features = []
    labels = []
    with torch.no_grad():
        for idx in range(len(dataset)):
            data, y, _ = dataset[idx]
            for v in range(n_views):
                data[v] = data[v].unsqueeze(0).to(DEVICE)
            ins_feats, _, _, _ = model(data)
            fused = torch.mean(torch.stack(ins_feats), dim=0)
            features.append(fused.cpu().numpy())
            labels.append(y.numpy() if isinstance(y, torch.Tensor) else y)

    return np.array(features).squeeze(1), np.array(labels).squeeze()


# ========== 1. 提取所有轮次的特征 ==========
print("\n[1/3] 提取特征...")
X0, Y = extract_features(PATH_EPOCH_0)
X50, _ = extract_features(PATH_EPOCH_50)
X100, _ = extract_features(PATH_EPOCH_100)
X199, _ = extract_features(PATH_EPOCH_199)

# ========== 2. 联合 t-SNE 降维 (关键！保证坐标一致) ==========
print("\n[2/3] 运行联合 t-SNE (为了坐标统一)...")
# 把所有轮次的特征拼在一起做一次 t-SNE，保证它们在同一个坐标系下
X_all = np.vstack([X0, X50, X100, X199])

tsne = TSNE(n_components=2, perplexity=30, random_state=2025, max_iter=1000, verbose=1)
X_all_tsne = tsne.fit_transform(X_all)

# 切分回各个轮次
n_samples = len(dataset)
X0_tsne = X_all_tsne[0: n_samples]
X50_tsne = X_all_tsne[n_samples: 2 * n_samples]
X100_tsne = X_all_tsne[2 * n_samples: 3 * n_samples]
X199_tsne = X_all_tsne[3 * n_samples: 4 * n_samples]

# ========== 3. 绘制 2x2 子图 ==========
print("\n[3/3] 绘制图表...")
plt.figure(figsize=(14, 12))
palette = sns.color_palette("tab10", n_clusters)

# 子图 1: Epoch 0
plt.subplot(2, 2, 1)
sns.scatterplot(x=X0_tsne[:, 0], y=X0_tsne[:, 1], hue=Y, palette=palette, s=40, alpha=0.8, legend=False)
plt.title("(a) Initial State (Epoch 0)", fontsize=14, fontweight="bold")
plt.xticks([])
plt.yticks([])
plt.xlabel("")
plt.ylabel("")

# 子图 2: Epoch 50
plt.subplot(2, 2, 2)
sns.scatterplot(x=X50_tsne[:, 0], y=X50_tsne[:, 1], hue=Y, palette=palette, s=40, alpha=0.8, legend=False)
plt.title("(b) Middle State (Epoch 50)", fontsize=14, fontweight="bold")
plt.xticks([])
plt.yticks([])
plt.xlabel("")
plt.ylabel("")

# 子图 3: Epoch 100
plt.subplot(2, 2, 3)
sns.scatterplot(x=X100_tsne[:, 0], y=X100_tsne[:, 1], hue=Y, palette=palette, s=40, alpha=0.8, legend=False)
plt.title("(c) Middle State (Epoch 100)", fontsize=14, fontweight="bold")
plt.xticks([])
plt.yticks([])
plt.xlabel("")
plt.ylabel("")

# 子图 4: Epoch 199 (Final)
plt.subplot(2, 2, 4)
sns.scatterplot(x=X199_tsne[:, 0], y=X199_tsne[:, 1], hue=Y, palette=palette, s=40, alpha=0.8)
plt.title("(d) Final State (Epoch 199)", fontsize=14, fontweight="bold")
plt.xticks([])
plt.yticks([])
plt.xlabel("")
plt.ylabel("")
plt.legend(loc="upper right", title="Class", bbox_to_anchor=(1.02, 1))

# 总标题
plt.suptitle(f"t-SNE Visualization of Training Dynamics\n{DATA_NAME}", fontsize=18, fontweight="bold", y=0.98)

plt.tight_layout()
plt.savefig(SAVE_FIG, dpi=DPI, bbox_inches="tight")
plt.show()
print(f"\n[OK] 动态 t-SNE 图已保存: {SAVE_FIG}")