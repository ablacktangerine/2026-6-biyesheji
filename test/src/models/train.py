import argparse
import json
import os
import random
import sys
from datetime import datetime
from typing import List, Tuple, Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
from matplotlib import pyplot as plt
import seaborn as sns
from sklearn.metrics import normalized_mutual_info_score
import torchvision


# ========== 路径配置 ==========
def get_project_root() -> str:
    if "PROJECT_ROOT" in os.environ:
        return os.environ["PROJECT_ROOT"]
    current_file = os.path.abspath(__file__)
    current_dir = os.path.dirname(current_file)
    project_root = os.path.abspath(os.path.join(current_dir, "../../"))
    return project_root


PROJECT_ROOT = get_project_root()
sys.path.insert(0, PROJECT_ROOT)
print(f"[INFO] Project Root: {PROJECT_ROOT}")

# ========== 导入自定义模块 ==========
from loss import InstanceLoss, ClusterLoss, DDCLoss
from metric import valid
from network import Network
from src.data.dataloader import load_data

# ========== 全局配置 ==========
plt.switch_backend('Agg')
plt.ioff()
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"[INFO] Using Device: {DEVICE}")

DATASET_DEFAULT_CONFIGS = {
    "Caltech-5V": {"instance_hyper_parameters": 1.0, "cluster_hyper_parameters": 1.0},
    "NUSWIDE-OBJECT": {"instance_hyper_parameters": 1.0, "cluster_hyper_parameters": 1.0},
    "BDGP": {"instance_hyper_parameters": 1.0, "cluster_hyper_parameters": 1.0},
    "Caltech-3V": {"instance_hyper_parameters": 1.0, "cluster_hyper_parameters": 1.0},
    "Caltech-4V": {"instance_hyper_parameters": 1.0, "cluster_hyper_parameters": 1.0},
    "Caltech-6V": {"instance_hyper_parameters": 1.0, "cluster_hyper_parameters": 1.0},
}


# ========== 参数解析器 ==========
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='PDMC-RCL Training')
    base_group = parser.add_argument_group('Base Config')
    base_group.add_argument('--data_name', default="Caltech-3V", help="Dataset name")
    base_group.add_argument('--seed', default=2025, type=int, help="Random seed")
    base_group.add_argument("--runs", default=1, type=int, help="Number of runs (Test with 1 first)")
    base_group.add_argument("--epochs", default=200, type=int, help="Training epochs")
    base_group.add_argument('--batch_size', default=128, type=int, help="Batch size")
    base_group.add_argument('--feature_dim', default=256, type=int, help="Feature dimension")

    optim_group = parser.add_argument_group('Optimizer Config')
    optim_group.add_argument("--learning_rate", default=0.0003, type=float, help="Learning rate")
    optim_group.add_argument("--weight_decay", default=0., type=float, help="Weight decay")

    loss_base_group = parser.add_argument_group('Loss Config')
    loss_base_group.add_argument('--instance_elin', action='store_true', default=True, help="Use ELIN")
    loss_base_group.add_argument('--no_instance_elin', action='store_false', dest='instance_elin', help="Disable ELIN")
    loss_base_group.add_argument("--weighting_method", default="MMD", type=str, choices=["MMD", "JSD"],
                                 help="Weighting method")
    loss_base_group.add_argument('--ddc_sigma', default=0.15, type=float, help="DDC sigma")
    loss_base_group.add_argument("--instance_temperature", default=0.5, type=float, help="Instance temp (tau1=0.5)")
    loss_base_group.add_argument("--cluster_temperature", default=1.0, type=float, help="Cluster temp (tau2=1.0)")
    loss_base_group.add_argument("--instance_hyper_parameters", default=1.0, type=float, help="Instance weight")
    loss_base_group.add_argument("--cluster_hyper_parameters", default=1.0, type=float, help="Cluster weight")

    path_group = parser.add_argument_group('Path Config')
    path_group.add_argument("--log_dir", default=os.path.join(PROJECT_ROOT, "results"), type=str, help="Log dir")
    path_group.add_argument("--model_dir", default=os.path.join(PROJECT_ROOT, "models"), type=str, help="Model dir")
    path_group.add_argument("--plot_dir", default=os.path.join(PROJECT_ROOT, "plots"), type=str, help="Plot dir")

    ablation_group = parser.add_argument_group('Ablation Config')
    ablation_group.add_argument('--use_instance_loss', action='store_true', default=True, help="Use instance loss")
    ablation_group.add_argument('--no_instance_loss', action='store_false', dest='use_instance_loss',
                                help="Disable instance loss")
    ablation_group.add_argument('--use_cluster_loss', action='store_true', default=True, help="Use cluster loss")
    ablation_group.add_argument('--no_cluster_loss', action='store_false', dest='use_cluster_loss',
                                help="Disable cluster loss")
    ablation_group.add_argument('--use_ddc_loss', action='store_true', default=True, help="Use DDC loss")
    ablation_group.add_argument('--no_ddc_loss', action='store_false', dest='use_ddc_loss', help="Disable DDC loss")
    ablation_group.add_argument('--use_intra_loss', action='store_true', default=True,
                                help="Use intra loss (Disable for pure paper)")
    ablation_group.add_argument('--no_intra_loss', action='store_false', dest='use_intra_loss',
                                help="Disable intra loss")

    return parser


# ========== 工具函数 ==========
def set_seed(seed: int) -> None:
    print(f"[INFO] Setting seed: {seed}")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cudnn.enabled = True
    cudnn.deterministic = True
    cudnn.benchmark = False


def make_run_tag(args) -> str:
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    ablation_tag = f"ins{args.use_instance_loss}_clu{args.use_cluster_loss}_ddc{args.use_ddc_loss}"
    tag = f"{args.data_name}_{ablation_tag}_{ts}_seed{args.seed}"
    return tag


def update_dataset_defaults(args) -> None:
    if args.data_name in DATASET_DEFAULT_CONFIGS:
        for key, value in DATASET_DEFAULT_CONFIGS[args.data_name].items():
            if key in ["epochs", "instance_hyper_parameters", "cluster_hyper_parameters"]:
                setattr(args, key, value)
                print(f"[INFO] Auto config for {args.data_name}: {key} = {value}")


# ========== 核心新增：全量权重计算函数（对齐论文） ==========
def compute_full_weights(model, dataset, n_views, n_clusters, device):
    """
    基于全量数据集计算特征级权重(w_fea)和簇级权重(w_clu)
    完全对齐论文公式(7)(13)
    """
    from torch.utils.data import DataLoader

    # 全量加载数据
    full_loader = DataLoader(dataset, batch_size=len(dataset), shuffle=False, num_workers=0)
    model.eval()

    instance_feats = []
    local_preds = []

    with torch.no_grad():
        for batch, (x, y, _) in enumerate(full_loader):
            for v in range(n_views):
                x[v] = x[v].to(device)
            # 前向传播
            instance, local_pred, _, _ = model(x)
            instance_feats = instance
            local_preds = local_pred

    # 1. 计算特征级权重矩阵 w_fea (基于NMI)
    fea_weight_mat = np.zeros((n_views, n_views))
    for u in range(n_views):
        for v in range(u + 1, n_views):
            y_u = local_preds[u].argmax(dim=1).cpu().numpy()
            y_v = local_preds[v].argmax(dim=1).cpu().numpy()
            nmi_uv = normalized_mutual_info_score(y_u, y_v)
            fea_weight_mat[u, v] = np.exp(nmi_uv)
    # Softmax归一化
    fea_weight_mat = fea_weight_mat / (np.sum(fea_weight_mat) + 1e-12)

    # 2. 计算簇级权重矩阵 w_clu (基于MMD)
    clu_weight_mat = np.zeros((n_views, n_views))
    for u in range(n_views):
        for v in range(u + 1, n_views):
            h_u = instance_feats[u]
            h_v = instance_feats[v]
            # 直接调用本文件下方定义的 MMD 函数
            mmd_uv = MMD(h_u, h_v, get_norm=True)
            clu_weight_mat[u, v] = np.exp(-mmd_uv.item())
    # Softmax归一化
    clu_weight_mat = clu_weight_mat / (np.sum(clu_weight_mat) + 1e-12)

    model.train()
    return fea_weight_mat, clu_weight_mat


# ========== 原权重计算函数（保留，用于训练） ==========
def MMD(distribution_p: torch.Tensor, distribution_q: torch.Tensor, get_norm: bool = True) -> torch.Tensor:
    if get_norm:
        p = nn.functional.normalize(distribution_p, dim=1)
        q = nn.functional.normalize(distribution_q, dim=1)
    else:
        p, q = distribution_p, distribution_q
    n = p.size(0)
    p_sim = torch.matmul(p, p.t())
    q_sim = torch.matmul(q, q.t())
    pq_sim = torch.matmul(p, q.t())
    mmd = (torch.sum(p_sim) + torch.sum(q_sim) - 2 * torch.sum(pq_sim)) / (n * n)
    return mmd


def JSD(distribution_p: torch.Tensor, distribution_q: torch.Tensor, get_softmax: bool = True) -> torch.Tensor:
    kl_loss = nn.KLDivLoss(reduction="batchmean")
    if get_softmax:
        p = nn.functional.softmax(distribution_p, dim=1)
        q = nn.functional.softmax(distribution_q, dim=1)
    else:
        p, q = distribution_p, distribution_q
    log_m = torch.log((p + q) / 2 + 1e-12)
    jsd = (kl_loss(log_m, p) + kl_loss(log_m, q)) / 2
    return jsd


def compute_instance_relation(instance: List[torch.Tensor], n_views: int,
                              weighting_method: str = "MMD") -> torch.Tensor:
    w = torch.zeros((n_views, n_views), device=DEVICE)
    for i in range(n_views):
        for j in range(i + 1, n_views):
            if weighting_method == "MMD":
                w_ij = MMD(instance[i], instance[j])
            elif weighting_method == "JSD":
                w_ij = JSD(instance[i], instance[j])
            else:
                raise ValueError(f"Unsupported method: {weighting_method}")
            w[i][j] = torch.exp(-w_ij)
    total = torch.sum(w)
    if total > 0:
        w = w / total
    return w


def compute_cluster_relation(local: List[torch.Tensor], n_views: int) -> torch.Tensor:
    w = torch.zeros((n_views, n_views), device=DEVICE)
    for i in range(n_views):
        for j in range(i + 1, n_views):
            i_pred = local[i].detach().argmax(dim=1).cpu().numpy()
            j_pred = local[j].detach().argmax(dim=1).cpu().numpy()
            nmi_score = normalized_mutual_info_score(i_pred, j_pred)
            w[i][j] = torch.exp(torch.tensor(nmi_score, device=DEVICE))
    total = torch.sum(w)
    if total > 0:
        w = w / total
    return w


# ========== 可视化函数（保留） ==========
def plot_metrics(loss: List[float], acc: List[float], nmi: List[float], best_acc: float, best_nmi: float, run_tag: str,
                 run_idx: int, plot_dir: str) -> str:
    fig, ax_acc = plt.subplots(figsize=(12, 8))
    ax_loss = ax_acc.twinx()
    acc_line, = ax_acc.plot(range(len(loss)), acc, 'b-', linewidth=2, label='ACC')
    nmi_line, = ax_acc.plot(range(len(loss)), nmi, 'g--', linewidth=2, label='NMI')
    loss_line, = ax_loss.plot(range(len(loss)), loss, 'r-', linewidth=2, label='Loss')
    ax_acc.set_xlabel('Epochs', fontsize=12)
    ax_acc.set_ylabel('ACC / NMI', fontsize=12)
    ax_loss.set_ylabel('Loss', fontsize=12)
    ax_acc.set_title(f'Run {run_idx} - Best ACC: {best_acc:.4f}, Best NMI: {best_nmi:.4f}', fontsize=14)
    lines = [acc_line, nmi_line, loss_line]
    ax_loss.legend(lines, [l.get_label() for l in lines], loc='center right', fontsize=10)
    ax_acc.grid(True, alpha=0.3)
    os.makedirs(plot_dir, exist_ok=True)
    plot_filename = f"{run_tag}_run{run_idx}_metrics.png"
    plot_path = os.path.join(plot_dir, plot_filename)
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"[INFO] Metrics plot saved to: {plot_path}")
    return plot_path


# ========== 主训练函数 ==========
def main():
    parser = build_parser()
    global args
    args = parser.parse_args()

    print("\n=== Ablation Parameters ===")
    print(f"use_instance_loss: {args.use_instance_loss}")
    print(f"use_cluster_loss: {args.use_cluster_loss}")
    print(f"use_ddc_loss: {args.use_ddc_loss}")
    print("============================\n")

    update_dataset_defaults(args)

    for dir_path in [args.log_dir, args.model_dir, args.plot_dir]:
        os.makedirs(dir_path, exist_ok=True)
    print(f"[INFO] Model dir: {args.model_dir}")
    print(f"[INFO] Log dir: {args.log_dir}")

    dataset, view_dims, n_views, n_clusters, data_size = load_data(args.data_name)
    print(f"[INFO] Dataset {args.data_name} loaded: n_views={n_views}, n_clusters={n_clusters}, data_size={data_size}")

    train_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        pin_memory=True if torch.cuda.is_available() else False,
        num_workers=0
    )

    set_seed(args.seed)
    run_tag = make_run_tag(args)
    print(f"[INFO] Run tag: {run_tag}")

    base_log = os.path.join(args.log_dir, run_tag)
    log_path = f"{base_log}.log"
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("# Training Log\n")
        f.write(json.dumps(vars(args), indent=2, ensure_ascii=False))

    accs = []
    nmis = []
    all_runs_plot_data = []

    print('\n========  PDMC-RCL Training  ========')

    for run in range(args.runs):
        print(f"\n[INFO] Starting Run {run + 1}/{args.runs}")

        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"\n\nROUND:{run + 1}")

        base_run = os.path.join(args.model_dir, f"{run_tag}_run{run + 1}")
        best_path = f"{base_run}_best.pth"
        best_acc = best_nmi = best_pur = 0.0

        model = Network(n_views, n_clusters, view_dims, args.feature_dim)
        model.to(DEVICE)

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=args.learning_rate,
            weight_decay=args.weight_decay
        )

        instance_loss = InstanceLoss(args.batch_size, n_clusters, args.instance_temperature,
                                     DEVICE) if args.use_instance_loss else None
        cluster_loss = ClusterLoss(n_clusters, args.cluster_temperature, DEVICE) if args.use_cluster_loss else None
        ddc_loss = DDCLoss(n_clusters, args.ddc_sigma, DEVICE) if args.use_ddc_loss else None

        plot_loss = []
        plot_acc = []
        plot_nmi = []

        # ========== 新增：初始化权重记录容器 ==========
        fea_weights_history = np.zeros((args.epochs, n_views, n_views))
        clu_weights_history = np.zeros((args.epochs, n_views, n_views))
        metrics_history = np.zeros((args.epochs, 2))

        for epoch in range(args.epochs):
            model.train()
            epoch_loss = 0.0
            epoch_loss_ins = 0.0
            epoch_loss_clu = 0.0
            epoch_loss_ddc = 0.0

            for batch, (data, _, _) in enumerate(train_loader):
                for v in range(n_views):
                    data[v] = data[v].to(DEVICE)

                instance, local_pred, ddc_out, ddc_hidden = model(data)

                ins_weight = clu_weight = torch.tensor(0.0, device=DEVICE)
                if args.use_instance_loss or args.use_cluster_loss:
                    with torch.no_grad():
                        if args.use_instance_loss:
                            ins_weight = compute_cluster_relation(local_pred, n_views)
                        if args.use_cluster_loss:
                            clu_weight = compute_instance_relation(instance, n_views, args.weighting_method)

                w_sub_clu = w_sub_ins = sub_ddc = torch.tensor(0.0, device=DEVICE)

                if args.use_instance_loss and instance_loss is not None:
                    for i in range(n_views):
                        for j in range(i + 1, n_views):
                            if args.instance_elin:
                                w_sub_ins += ins_weight[i][j] * instance_loss(instance[i], instance[j], ddc_out)
                            else:
                                w_sub_ins += ins_weight[i][j] * instance_loss(instance[i], instance[j])
                    epoch_loss_ins += w_sub_ins.item()

                if args.use_cluster_loss and cluster_loss is not None:
                    for i in range(n_views):
                        for j in range(i + 1, n_views):
                            w_sub_clu += clu_weight[i][j] * cluster_loss(local_pred[i], local_pred[j])
                    epoch_loss_clu += w_sub_clu.item()

                if args.use_ddc_loss and ddc_loss is not None:
                    sub_ddc = ddc_loss(ddc_hidden, ddc_out)
                    epoch_loss_ddc += sub_ddc.item()

                loss = (
                        args.instance_hyper_parameters * w_sub_ins +
                        args.cluster_hyper_parameters * w_sub_clu +
                        sub_ddc
                )

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()

            avg_loss = epoch_loss / len(train_loader)
            avg_ins_loss = epoch_loss_ins / len(train_loader) if args.use_instance_loss else 0.0
            avg_clu_loss = epoch_loss_clu / len(train_loader) if args.use_cluster_loss else 0.0
            avg_ddc_loss = epoch_loss_ddc / len(train_loader) if args.use_ddc_loss else 0.0

            print(f'Epoch {epoch:3d}: Total Loss = {avg_loss:.6f}, Ins Loss = {avg_ins_loss:.6f}, '
                  f'Clu Loss = {avg_clu_loss:.6f}, DDC Loss = {avg_ddc_loss:.6f}')

            acc, nmi_score, pur = valid(run, model, DEVICE, dataset, n_views, data_size, epoch)

            if acc > best_acc:
                best_acc, best_nmi, best_pur = acc, nmi_score, pur
                best_state = {
                    "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                    "args": vars(args),
                    "n_views": n_views,
                    "n_clusters": n_clusters,
                    "view_dims": view_dims,
                    "data_size": data_size,
                    "epoch": epoch,
                    "metrics": {"acc": best_acc, "nmi": best_nmi, "pur": best_pur}
                }
                torch.save(best_state, best_path)

            with open(log_path, "a", encoding="utf-8") as f:
                f.write(
                    f"\nepoch {epoch:3d}  total_loss {avg_loss:12.5f}  "
                    f"ACC {acc:.4f}  NMI {nmi_score:.4f}  PUR {pur:.4f}"
                )

            plot_loss.append(avg_loss)
            plot_acc.append(acc)
            plot_nmi.append(nmi_score)

            # ========== 新增：记录全量权重与指标 ==========
            fea_weight_mat, clu_weight_mat = compute_full_weights(model, dataset, n_views, n_clusters, DEVICE)
            fea_weights_history[epoch] = fea_weight_mat
            clu_weights_history[epoch] = clu_weight_mat
            metrics_history[epoch] = [acc, nmi_score]

        # ========== 新增：保存权重历史数据 ==========
        weights_save_path = os.path.join(args.log_dir, f"{run_tag}_run{run + 1}_weights_history.npz")
        np.savez(weights_save_path,
                 fea_weights=fea_weights_history,
                 clu_weights=clu_weights_history,
                 metrics=metrics_history,
                 loss=plot_loss,  # <--- 新增：保存损失历史
                 epochs=args.epochs,
                 n_views=n_views,
                 data_name=args.data_name)
        print(f"[INFO] Weight history saved to: {weights_save_path}")

        plot_path = plot_metrics(plot_loss, plot_acc, plot_nmi, best_acc, best_nmi, run_tag, run + 1, args.plot_dir)

        all_runs_plot_data.append({
            'run': run + 1,
            'loss': plot_loss,
            'acc': plot_acc,
            'nmi': plot_nmi,
            'best_acc': best_acc,
            'best_nmi': best_nmi,
            'plot_path': plot_path
        })

        print(f"Run {run + 1} Best: ACC = {best_acc:.4f} NMI = {best_nmi:.4f} PUR = {best_pur:.4f}")
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"\nBest: ACC = {best_acc:.4f} NMI = {best_nmi:.4f} PUR = {best_pur:.4f}")

        accs.append(best_acc)
        nmis.append(best_nmi)

    print(f"\nAll ACCs: {[f'{a:.4f}' for a in accs]}")
    print(f"All NMIs: {[f'{n:.4f}' for n in nmis]}")


if __name__ == '__main__':
    main()