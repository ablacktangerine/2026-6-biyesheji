import argparse  # 命令行参数解析：管理论文实验的超参数配置
import json  # JSON读写：保存参数配置到日志，方便实验追溯
import os  # 操作系统接口：处理路径、环境变量
import random  # 随机数生成：设置Python随机种子
import sys  # Python系统接口：修改Python路径，确保自定义模块可导入
from datetime import datetime  # 日期时间：生成时间戳，区分不同实验
from typing import List, Tuple, Dict, Optional  # 类型提示：提升代码可读性与可维护性

import numpy as np  # 数值计算：数组操作、指标统计（均值、标准差）
import torch  # PyTorch核心：深度学习框架，模型定义与训练
import torch.nn as nn  # PyTorch神经网络模块：损失函数、网络层
import torch.backends.cudnn as cudnn  # PyTorch CuDNN后端：GPU加速与可复现性控制
from matplotlib import pyplot as plt  # Matplotlib绘图：绘制收敛曲线（对应Fig.5）
import seaborn as sns  # Seaborn高级绘图：美化图表
from sklearn.metrics import normalized_mutual_info_score, silhouette_score  # Scikit-learn指标：NMI（论文核心评估指标）、轮廓系数
from sklearn.manifold import TSNE  # Scikit-learn降维：t-SNE可视化（预留）
import torchvision  # PyTorch计算机视觉库


# ========== 路径与环境配置 ==========
# 动态获取项目根目录
def get_project_root() -> str:
    """
    动态计算项目根目录
    优先从环境变量读取，否则从当前文件向上查找两级目录
    解决论文原始代码硬编码路径的跨平台兼容问题
    """
    # 检查是否设置了PROJECT_ROOT环境变量（灵活适配不同环境）
    if "PROJECT_ROOT" in os.environ:
        return os.environ["PROJECT_ROOT"]

    # 获取当前脚本（train.py）的绝对路径
    current_file = os.path.abspath(__file__)

    # 获取当前文件所在的目录（例如：src/）
    current_dir = os.path.dirname(current_file)

    # 从当前目录向上回退两级，得到项目根目录
    # 例如：src/ -> ../ -> 项目根目录
    project_root = os.path.abspath(os.path.join(current_dir, "../../"))

    return project_root


# 添加项目根目录到Python路径，确保自定义模块（loss.py、metric.py等）可被导入
PROJECT_ROOT = get_project_root()
sys.path.insert(0, PROJECT_ROOT)  # 将项目根目录插入Python路径的最前面，优先查找

# 打印项目根目录，方便验证路径是否正确
print(f"[INFO] 项目根目录: {PROJECT_ROOT}")

# ========== 导入自定义模块 ==========
from loss import InstanceLoss, ClusterLoss, DDCLoss  # 导入三大损失函数：对应论文的L_FRCL、L_CRCL、L_DDC
from metric import valid  # 导入验证函数：计算ACC/NMI/PUR（对应Table III的评估指标）
from network import Network  # 导入主网络架构：对应论文的多视图编码、特征融合、DDC模块
from src.data.dataloader import load_data  # 导入数据加载函数：加载论文中的多视图数据集（Caltech、NUSWIDE等）

# ========== 全局配置 ==========
# 设置matplotlib非交互式后端（Agg）：支持无GUI的服务器环境绘图
plt.switch_backend('Agg')
plt.ioff()  # 关闭matplotlib的交互模式

# 设置matplotlib字体：避免中文乱码（使用DejaVu Sans，无中文需求时通用）
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示为方块的问题

# 设备配置：优先使用GPU（cuda:0），否则使用CPU（对应论文的高效训练设置）
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"[INFO] 使用设备: {DEVICE}")

# 数据集默认参数配置（集中管理，避免硬编码）
# 所有数据集的损失权重均为1.0，完全符合无参数的核心设计——无需额外超参数调优
DATASET_DEFAULT_CONFIGS = {
    "Caltech-5V": {
        "instance_hyper_parameters": 1.0,  # 实例损失权重λ
        "cluster_hyper_parameters": 1.0  # 簇损失权重γ
    },
    "NUSWIDE-OBJECT": {
        "instance_hyper_parameters": 1.0,
        "cluster_hyper_parameters": 1.0
    },
    "BDGP": {
        "instance_hyper_parameters": 1.0,
        "cluster_hyper_parameters": 1.0
    },
    "Caltech-3V": {
        "instance_hyper_parameters": 1.0,
        "cluster_hyper_parameters": 1.0
    }
}


# ========== 参数解析器构建 ==========
def build_parser() -> argparse.ArgumentParser:
    """
    构建命令行参数解析器
    采用分组管理，模块化组织不同类型的参数
    """
    # 创建解析器对象，设置描述信息
    parser = argparse.ArgumentParser(description='Trustworthy Contrastive Learning for Clustering')

    # 基础配置
    base_group = parser.add_argument_group('基础配置')
    base_group.add_argument('--data_name', default="Caltech-6V", help="数据集名称")
    base_group.add_argument('--seed', default=2025, type=int, help="随机种子")  # 确保可复现
    base_group.add_argument("--runs", default=10, type=int, help="重复运行次数")  # 文中实验重复10次取最优，对应Table III的"±"标准差
    base_group.add_argument("--epochs", default=200, type=int, help="训练轮数")  # 文中设为200
    base_group.add_argument('--batch_size', default=128, type=int, help="批次大小")  # 文中设为128
    base_group.add_argument('--feature_dim', default=256, type=int, help="特征维度")  # 文中隐空间维度256

    # 优化器配置
    optim_group = parser.add_argument_group('优化器配置')
    optim_group.add_argument("--learning_rate", default=0.0003, type=float, help="学习率")  # 论文中用Adam优化器，lr=3e-4
    optim_group.add_argument("--weight_decay", default=0., type=float, help="权重衰减")  # L2正则化系数，论文中设为0

    # ---------- 损失函数基础配置参数组 ----------
    loss_base_group = parser.add_argument_group('损失函数基础配置')
    # 实例损失是否使用ELIN（难负样本采样）：代码改进点
    loss_base_group.add_argument('--instance_elin', action='store_true', default=True,
                                 help="实例损失是否使用ELIN")  # 不加该参数则为False
    loss_base_group.add_argument('--no_instance_elin', action='store_false', dest='instance_elin',
                                 help="禁用实例损失的ELIN")
    # 权重计算方法：可选MMD或JSD（论文中用MMD/NMI的交叉加权）
    loss_base_group.add_argument("--weighting_method", default="MMD", type=str, choices=["MMD", "JSD"],
                                 help="权重计算方法")
    loss_base_group.add_argument('--ddc_sigma', default=0.15, type=float, help="DDC损失sigma参数")
    # 核函数σ=0.15
    loss_base_group.add_argument("--instance_temperature", default=0.1, type=float,
                                 help="实例损失温度系数τ1")  # τ1=0.1
    loss_base_group.add_argument("--cluster_temperature", default=1.0, type=float, help="簇损失温度系数τ2")  # τ2=1.0
    loss_base_group.add_argument("--instance_hyper_parameters", default=1.0, type=float,
                                 help="实例损失权重λ")  # λ=1.0
    loss_base_group.add_argument("--cluster_hyper_parameters", default=1.0, type=float,
                                 help="簇损失权重γ")  # γ=1.0
    """
    instance_temperature对应论文的τ1，cluster_temperature对应τ2；
    instance_elin是代码改进点：难负样本采样（ELIN），提升对比学习效率。
    """

    # 路径配置（强制指向项目根目录）
    path_group = parser.add_argument_group('路径配置')
    path_group.add_argument("--log_dir", default=os.path.join(PROJECT_ROOT, "results"), type=str, help="日志保存目录")
    path_group.add_argument("--model_dir", default=os.path.join(PROJECT_ROOT, "models"), type=str, help="模型保存目录")
    path_group.add_argument("--plot_dir", default=os.path.join(PROJECT_ROOT, "plots"), type=str,
                            help="训练图表保存目录")

    # 质量感知与特征视图配置
    """
    改进！！
    通过模态内对比学习评估模态质量，动态调整对比权重，进一步强化 “可靠对比学习”。
    """
    quality_group = parser.add_argument_group('质量感知与特征视图配置')
    quality_group.add_argument('--lambda_intra', default=0.1, type=float, help="模态内对比损失系数")
    quality_group.add_argument('--quality_beta', default=1.5, type=float, help="质量门控幂次 (q_i*q_j)^beta")
    quality_group.add_argument('--quality_ema', default=0.9, type=float, help="q 的 EMA 系数（指数移动平均）")
    quality_group.add_argument('--feat_noise_std', default=0.05, type=float, help="feat_view 高斯噪声强度")
    quality_group.add_argument('--feat_drop_prob', default=0.10, type=float, help="feat_view 随机丢弃概率")
    quality_group.add_argument('--feat_mix_prob', default=0.20, type=float, help="feat_view 轻量混合概率")

    # 损失组件消融配置
    """
    消融实验，可灵活控制L_FRCL/L_CRCL/L_DDC的启用 / 禁用。
    """
    # ----------损失组件消融配置参数组----------
    ablation_group = parser.add_argument_group('损失组件消融配置')
    # 是否使用实例对比损失（FRCL）：默认启用
    ablation_group.add_argument('--use_instance_loss', action='store_true', default=True,
                                help="是否使用实例对比损失（默认启用，加--no_instance_loss则禁用）")
    ablation_group.add_argument('--no_instance_loss', action='store_false', dest='use_instance_loss',
                                help="禁用实例对比损失")
    # 是否使用簇对比损失（CRCL）：默认启用
    ablation_group.add_argument('--use_cluster_loss', action='store_true', default=True,
                                help="是否使用簇对比损失（默认启用，加--no_cluster_loss则禁用）")
    ablation_group.add_argument('--no_cluster_loss', action='store_false', dest='use_cluster_loss',
                                help="禁用簇对比损失")
    # 是否使用DDC损失：默认启用
    ablation_group.add_argument('--use_ddc_loss', action='store_true', default=True,
                                help="是否使用DDC损失（默认启用，加--no_ddc_loss则禁用）")
    ablation_group.add_argument('--no_ddc_loss', action='store_false', dest='use_ddc_loss',
                                help="禁用DDC损失")
    # 是否使用模态内对比损失：默认启用
    ablation_group.add_argument('--use_intra_loss', action='store_true', default=True,
                                help="是否使用模态内对比损失（默认启用，加--no_intra_loss则禁用）")
    ablation_group.add_argument('--no_intra_loss', action='store_false', dest='use_intra_loss',
                                help="禁用模态内对比损失")

    return parser


# ========== 工具函数 ==========
def set_seed(seed: int) -> None:
    """
    设置所有随机源的种子，保证实验完全可复现
    包括Python随机、Numpy随机、PyTorch CPU/GPU随机
    """
    print(f"[INFO] 设置随机种子: {seed}")
    random.seed(seed)  # 设置Python内置随机数种子
    np.random.seed(seed)  # 设置Numpy随机数种子
    torch.manual_seed(seed)  # 设置PyTorch CPU随机数种子
    torch.cuda.manual_seed(seed)  # 设置PyTorch当前GPU随机数种子
    torch.cuda.manual_seed_all(seed)  # 设置PyTorch所有GPU随机数种子

    # CuDNN配置：保证GPU计算的可复现性
    cudnn.enabled = True  # 启用CuDNN加速
    cudnn.deterministic = True  # 强制CuDNN使用确定性算法（牺牲速度换可复现）
    cudnn.benchmark = False  # 禁用CuDNN自动调优（自动调优会引入随机性）


def make_run_tag(args) -> str:
    """
    生成唯一的运行标识（Tag）
    包含关键参数、消融配置和时间戳，方便实验管理与结果追溯
    """
    # 获取当前时间戳，格式：年-月-日_时-分-秒
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    # 生成消融参数标签，方便区分不同实验
    ablation_tag = f"ins{args.use_instance_loss}_clu{args.use_cluster_loss}_ddc{args.use_ddc_loss}_intra{args.use_intra_loss}"

    # 拼接完整的运行标识
    tag = (
        f"{args.data_name}_{ablation_tag}_{ts}_seed{args.seed}_item{args.instance_temperature}_ctem{args.cluster_temperature}"
        f"_li{args.lambda_intra}_qb{args.quality_beta}_qe{args.quality_ema}"
    )
    return tag


def update_dataset_defaults(args) -> None:
    """
    根据数据集名称自动更新默认参数
    集中管理数据集特定配置，避免手动修改
    只更新指定参数，避免覆盖消融实验参数
    """
    # 检查当前数据集是否在默认配置字典中
    if args.data_name in DATASET_DEFAULT_CONFIGS:
        # 遍历该数据集的所有默认配置
        for key, value in DATASET_DEFAULT_CONFIGS[args.data_name].items():
            # 只更新指定的参数（避免覆盖消融参数）
            if key in ["epochs", "instance_hyper_parameters", "cluster_hyper_parameters"]:
                setattr(args, key, value)  # 动态设置args的属性
                print(f"[INFO] 数据集 {args.data_name} 自动配置: {key} = {value}")


# ========== 特征视图与损失计算函数 ==========
def feat_view(
        x: torch.Tensor,
        noise_std: float = 0.05,
        drop_prob: float = 0.1,
        mix_prob: float = 0.2,
        x_pool: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """
    在特征空间构造视图（数据增强）
    支持高斯噪声、随机丢弃、轻量MixUp操作
    改进！！：解决多模态数据无法直接在原始空间做增强的问题
    """
    # 1. 生成高斯噪声：形状与x一致，均值0，标准差noise_std
    noise = torch.randn_like(x) * noise_std

    # 2. 生成随机丢弃掩码：随机生成0-1均匀分布，小于drop_prob的位置为True（丢弃），转为float
    mask = (torch.rand_like(x) < drop_prob).float()

    # 3. 加入噪声：丢弃位置（mask=1）不加噪声，非丢弃位置加噪声
    out = x + noise * (1.0 - mask)

    # 4. 轻量MixUp（仅在提供x_pool且随机概率满足时执行）
    if x_pool is not None and torch.rand(()) < mix_prob:
        # 从x_pool中随机采样索引，数量与x的样本数一致
        idx = torch.randint(0, x_pool.size(0), (x.size(0),), device=x.device)
        # 生成混合系数λ：[0, 0.2]之间的随机数（轻量混合，避免改变原始特征太多）
        lam = torch.rand(x.size(0), 1, device=x.device) * 0.2
        # 执行MixUp：out = (1-λ)*out + λ*x_pool[idx]
        out = (1 - lam) * out + lam * x_pool[idx]

    return out


def simclr_intra_loss(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.2) -> torch.Tensor:
    """
    模态内SimCLR损失（InfoNCE损失）
    用于强化单模态表征学习——————>改进！！！
    """
    B = z1.size(0)  # 获取批次大小B

    # 1. 计算相似度矩阵：z1和z2的点积，除以温度系数
    logits_12 = torch.matmul(z1, z2.t()) / temperature  # 形状：(B, B)
    logits_21 = logits_12.t()  # 转置，得到z2对z1的相似度

    # 2. 生成正样本标签：对角线位置为正样本，标签为0~B-1
    labels = torch.arange(B, device=z1.device)

    # 3. 计算双向交叉熵并平均
    loss_fn = nn.CrossEntropyLoss()  # 定义交叉熵损失函数
    # 0.5*(loss(z1→z2) + loss(z2→z1))，保证对称性
    return 0.5 * (loss_fn(logits_12, labels) + loss_fn(logits_21, labels))


def _silhouette_safe(x: torch.Tensor, y: torch.Tensor) -> float:
    """
    安全计算轮廓系数（预留函数）
    处理异常情况（如簇数<2、样本数太少），避免报错
    """
    # 将Tensor转为Numpy数组，并移到CPU
    x_np = x.detach().cpu().numpy()
    y_np = y.detach().cpu().numpy()

    # 检查数据有效性：簇数<2或样本数<10时，返回默认值0.5
    if len(np.unique(y_np)) < 2 or x_np.shape[0] < 10:
        return 0.5

    try:
        # 计算余弦距离的轮廓系数
        s = silhouette_score(x_np, y_np, metric='cosine')
        # 将轮廓系数从[-1, 1]映射到[0, 1]
        return float((s + 1.0) / 2.0)
    except Exception:
        # 发生任何异常时，返回默认值0.5
        return 0.5


def update_quality_from_intra(
        loss_intra_vec: List[torch.Tensor],
        prev_q: Optional[torch.Tensor] = None,
        ema: float = 0.9
) -> torch.Tensor:
    """
    从模态内损失更新模态质量分数q————————>改进！！！
    模态内损失越小，说明该模态表征质量越高，q越大
    """
    # 将模态内损失列表堆叠为Tensor，并切断梯度
    L = torch.stack(loss_intra_vec).detach()

    # 1. Min-Max归一化：将损失映射到[0, 1]
    # 加1e-8避免分母为0
    Ln = (L - L.min()) / (L.max() - L.min() + 1e-8)

    # 2. 转换为质量分数：损失越小，分数越高
    score = 1.0 - Ln

    # 3. Sigmoid激活：将分数映射到(0, 1)，保证非负且有界
    q_hat = torch.sigmoid(score)

    # 4. EMA（指数移动平均）平滑更新
    if prev_q is None:
        return q_hat  # 第一次更新，直接返回当前值
    # EMA公式：q = ema*prev_q + (1-ema)*q_hat
    return ema * prev_q + (1 - ema) * q_hat


def apply_quality_gate(
        w_pair: torch.Tensor,
        q: torch.Tensor,
        beta: float = 1.5
) -> torch.Tensor:
    """
    应用质量门控到权重矩阵——————————>改进！！！
    高-高质量模态对权重被放大，低质量模态对被抑制
    """
    M = w_pair.size(0)  # 获取视图数M

    # 1. 构造质量门控矩阵：(q_i * q_j)^beta
    # q.unsqueeze(1)：(M,) -> (M, 1)
    # q.unsqueeze(0)：(M,) -> (1, M)
    # 相乘后得到(M, M)的矩阵，每个元素是q_i*q_j
    # pow(beta)：取beta次幂，放大高质量对的优势
    q_gate = (q.unsqueeze(1) * q.unsqueeze(0)).pow(beta)

    # 2. 应用门控：原权重乘以质量门控
    w_new = w_pair * q_gate

    # 3. 归一化（仅对非对角元素进行，避免自身对的影响）
    # 生成掩码：非对角元素为True
    mask = ~torch.eye(M, dtype=torch.bool, device=w_pair.device)
    # 计算非对角元素的总和
    total = w_new[mask].sum()

    # 总和大于0时才归一化，避免除零
    if total.item() > 0:
        w_new = w_new / total

    return w_new


# ========== 权重计算函数 核心：交叉加权机制==========
def MMD(distribution_p: torch.Tensor, distribution_q: torch.Tensor, get_norm: bool = True) -> torch.Tensor:
    """
    计算最大均值差异（MMD）
    用于衡量两个特征分布的差异，对应簇级权重的计算
    """
    # 1. 可选：对特征进行L2归一化
    if get_norm:
        p = nn.functional.normalize(distribution_p, dim=1)  # 沿特征维度归一化
        q = nn.functional.normalize(distribution_q, dim=1)
    else:
        p, q = distribution_p, distribution_q

    n = p.size(0)  # 获取样本数n

    # 2. 计算相似度矩阵
    p_sim = torch.matmul(p, p.t())  # p内部的相似度：(n, n)
    q_sim = torch.matmul(q, q.t())  # q内部的相似度：(n, n)
    pq_sim = torch.matmul(p, q.t())  # p和q之间的相似度：(n, n)

    # 3. 计算MMD（线性核版本）
    # MMD^2 = (1/n²) * (sum(p_sim) + sum(q_sim) - 2*sum(pq_sim))
    mmd = (torch.sum(p_sim) + torch.sum(q_sim) - 2 * torch.sum(pq_sim)) / (n * n)
    return mmd


def JSD(distribution_p: torch.Tensor, distribution_q: torch.Tensor, get_softmax: bool = True) -> torch.Tensor:
    """
    计算Jensen-Shannon散度（JSD）
    用于衡量两个分布的差异，是MMD的可选替代方法
    """
    # 定义KL散度损失函数，reduction='batchmean'表示按批次平均
    kl_loss = nn.KLDivLoss(reduction="batchmean")

    # 1. 可选：对特征进行Softmax归一化（转为概率分布）
    if get_softmax:
        p = nn.functional.softmax(distribution_p, dim=1)
        q = nn.functional.softmax(distribution_q, dim=1)
    else:
        p, q = distribution_p, distribution_q

    # 2. 计算平均分布M = (p + q) / 2
    # 加1e-12避免log(0)
    log_m = torch.log((p + q) / 2 + 1e-12)

    # 3. 计算JSD：0.5*(KL(p||M) + KL(q||M))
    jsd = (kl_loss(log_m, p) + kl_loss(log_m, q)) / 2
    return jsd


def compute_instance_relation(
        instance: List[torch.Tensor],
        n_views: int,
        weighting_method: str = "MMD"
) -> torch.Tensor:
    """
    计算实例级关系权重矩阵（对应特征级权重w_fea^uv）
    注意：代码中此处用MMD/JSD，论文中特征级权重实际用NMI，属于实现细节差异
    """
    # 初始化权重矩阵为全0，形状：(n_views, n_views)
    w = torch.zeros((n_views, n_views), device=DEVICE)

    # 遍历所有视图对（i < j，避免重复计算）
    for i in range(n_views):
        for j in range(i + 1, n_views):
            # 根据选择的方法计算视图i和j的差异
            if weighting_method == "MMD":
                w_ij = MMD(instance[i], instance[j])
            elif weighting_method == "JSD":
                w_ij = JSD(instance[i], instance[j])
            else:
                raise ValueError(f"不支持的权重方法: {weighting_method}")

            # 差异越小，权重越大：w_ij = exp(-差异)
            w[i][j] = torch.exp(-w_ij)

    # 归一化权重矩阵
    total = torch.sum(w)
    if total > 0:
        w = w / total

    return w


def compute_cluster_relation(local: List[torch.Tensor], n_views: int) -> torch.Tensor:
    """
    计算簇级关系权重矩阵（对应簇级权重w_clu^uv）
    基于NMI（归一化互信息）衡量两个视图簇结构的相似度
    完全复现论文的交叉加权机制：特征级权重用簇结构相似度（NMI）
    """
    # 初始化权重矩阵为全0，形状：(n_views, n_views)
    w = torch.zeros((n_views, n_views), device=DEVICE)

    # 遍历所有视图对（i < j，避免重复计算）
    for i in range(n_views):
        for j in range(i + 1, n_views):
            # 1. 获取预测标签：从软分配argmax得到硬簇ID，并移到CPU转Numpy
            i_pred = local[i].detach().argmax(dim=1).cpu().numpy()
            j_pred = local[j].detach().argmax(dim=1).cpu().numpy()

            # 2. 计算NMI：衡量两个视图簇结构的相似度
            nmi_score = normalized_mutual_info_score(i_pred, j_pred)

            # 3. NMI越大，权重越大：w_ij = exp(NMI)
            w[i][j] = torch.exp(torch.tensor(nmi_score, device=DEVICE))

    # 归一化权重矩阵
    total = torch.sum(w)
    if total > 0:
        w = w / total

    return w


# ========== 可视化函数 ==========
def plot_metrics(
        loss: List[float],
        acc: List[float],
        nmi: List[float],
        best_acc: float,
        best_nmi: float,
        run_tag: str,
        run_idx: int,
        plot_dir: str
) -> str:
    """
    绘制并保存单轮运行的指标曲线
    包含Loss、ACC、NMI三条曲线，对应Fig.5的收敛分析
    """
    # 创建画布和坐标轴：ax_acc用于ACC/NMI，ax_loss用于Loss（双Y轴）
    fig, ax_acc = plt.subplots(figsize=(12, 8))
    ax_loss = ax_acc.twinx()  # 创建共享X轴的第二个Y轴

    # 1. 绘制曲线
    acc_line, = ax_acc.plot(range(len(loss)), acc, 'b-', linewidth=2, label='ACC')  # 蓝色实线
    nmi_line, = ax_acc.plot(range(len(loss)), nmi, 'g--', linewidth=2, label='NMI')  # 绿色虚线
    loss_line, = ax_loss.plot(range(len(loss)), loss, 'r-', linewidth=2, label='Loss')  # 红色实线

    # 2. 设置标签和标题
    ax_acc.set_xlabel('Epochs', fontsize=12)
    ax_acc.set_ylabel('ACC / NMI', fontsize=12)
    ax_loss.set_ylabel('Loss', fontsize=12)
    ax_acc.set_title(
        f'Run {run_idx} - Seed:{args.seed}, Best ACC: {best_acc:.4f}, Best NMI: {best_nmi:.4f}',
        fontsize=14
    )

    # 3. 设置图例和网格
    lines = [acc_line, nmi_line, loss_line]  # 收集所有曲线对象
    # 合并图例，显示在右侧中间
    ax_loss.legend(lines, [l.get_label() for l in lines], loc='center right', fontsize=10)
    ax_acc.grid(True, alpha=0.3)  # 显示网格，透明度0.3

    # 4. 保存图片
    os.makedirs(plot_dir, exist_ok=True)  # 创建目录（如果不存在）
    plot_filename = f"{run_tag}_run{run_idx}_metrics.png"  # 生成文件名
    plot_path = os.path.join(plot_dir, plot_filename)  # 拼接完整路径
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')  # 保存，dpi=300高清，bbox_inches='tight'避免裁剪
    plt.close(fig)  # 关闭画布，释放内存

    print(f"[INFO] Run {run_idx} 图表已保存至: {plot_path}")
    return plot_path


def generate_summary_plot(
        all_runs_data: List[Dict],
        run_tag: str,
        plot_dir: str,
        log_path: str
) -> None:
    """
    生成所有运行的汇总图表
    包含两个子图：1. 各Run最佳指标柱状图；2. 所有Run的平均收敛曲线
    """
    # 1. 提取数据
    runs = [d['run'] for d in all_runs_data]  # 提取Run索引
    best_accs = [d['best_acc'] for d in all_runs_data]  # 提取所有Run的最佳ACC
    best_nmis = [d['best_nmi'] for d in all_runs_data]  # 提取所有Run的最佳NMI

    # 2. 计算统计信息：均值±标准差（对应论文Table III的"±"）
    acc_mean = np.mean(best_accs)
    acc_std = np.std(best_accs)
    nmi_mean = np.mean(best_nmis)
    nmi_std = np.std(best_nmis)

    # 3. 创建图表：1行2列
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

    # ---------- 子图1：各Run最佳指标柱状图 ----------
    x_pos = np.arange(len(runs))  # X轴位置
    width = 0.35  # 柱子宽度
    # 绘制ACC柱子：左移width/2
    ax1.bar(x_pos - width / 2, best_accs, width, label='Best ACC', color='skyblue', alpha=0.8)
    # 绘制NMI柱子：右移width/2
    ax1.bar(x_pos + width / 2, best_nmis, width, label='Best NMI', color='lightgreen', alpha=0.8)
    # 设置标签和标题
    ax1.set_xlabel('Run Index', fontsize=12)
    ax1.set_ylabel('Score', fontsize=12)
    ax1.set_title(
        f'All Runs Best Metrics (ACC: {acc_mean:.4f}±{acc_std:.4f}, NMI: {nmi_mean:.4f}±{nmi_std:.4f})',
        fontsize=12
    )
    ax1.set_xticks(x_pos)  # 设置X轴刻度
    ax1.set_xticklabels([f'Run {r}' for r in runs])  # 设置X轴刻度标签
    ax1.legend(fontsize=10)  # 显示图例
    ax1.grid(True, alpha=0.3)  # 显示网格

    # ---------- 子图2：所有Run的平均收敛曲线 ----------
    # 找到最长的epoch数
    max_epochs = max(len(d['loss']) for d in all_runs_data)
    epochs = range(max_epochs)

    # 对齐数据长度：短的用最后一个值填充（pad）
    all_loss = []
    all_acc = []
    all_nmi = []
    for d in all_runs_data:
        # 填充Loss：后面补max_epochs - len个最后一个值
        loss_padded = np.pad(d['loss'], (0, max_epochs - len(d['loss'])), mode='edge')
        acc_padded = np.pad(d['acc'], (0, max_epochs - len(d['acc'])), mode='edge')
        nmi_padded = np.pad(d['nmi'], (0, max_epochs - len(d['nmi'])), mode='edge')

        all_loss.append(loss_padded)
        all_acc.append(acc_padded)
        all_nmi.append(nmi_padded)

    # 计算均值：沿Run维度（axis=0）平均
    loss_mean = np.mean(all_loss, axis=0)
    acc_mean_curve = np.mean(all_acc, axis=0)
    nmi_mean_curve = np.mean(all_nmi, axis=0)

    # 绘制均值曲线：双Y轴
    ax2_twin = ax2.twinx()
    ax2.plot(epochs, acc_mean_curve, 'b-', linewidth=2, label='Mean ACC')
    ax2.plot(epochs, nmi_mean_curve, 'g--', linewidth=2, label='Mean NMI')
    ax2_twin.plot(epochs, loss_mean, 'r-', linewidth=2, label='Mean Loss')

    # 设置标签和标题
    ax2.set_xlabel('Epochs', fontsize=12)
    ax2.set_ylabel('Mean ACC/NMI', fontsize=12)
    ax2_twin.set_ylabel('Mean Loss', fontsize=12)
    ax2.set_title('Mean Metrics Across All Runs', fontsize=12)

    # 合并图例
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_twin.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc='center right', fontsize=10)
    ax2.grid(True, alpha=0.3)

    # 4. 保存询问：交互式询问用户是否保存
    save_summary = input("\n所有训练完成！是否保存汇总图表？(y/n): ").strip().lower()
    if save_summary == 'y':
        os.makedirs(plot_dir, exist_ok=True)
        summary_filename = f"{run_tag}_summary.png"
        summary_path = os.path.join(plot_dir, summary_filename)
        plt.savefig(summary_path, dpi=300, bbox_inches='tight')
        print(f"[INFO] 汇总图表已保存至: {summary_path}")

        # 记录到日志
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"\n\n=== 所有Run汇总 ===")
            f.write(f"\nMean ACC: {acc_mean:.4f} ± {acc_std:.4f}")
            f.write(f"\nMean NMI: {nmi_mean:.4f} ± {nmi_std:.4f}")
            f.write(f"\n汇总图表路径: {summary_path}")
    else:
        print("[INFO] 用户选择不保存汇总图表")

    plt.close(fig)  # 关闭画布，释放内存


# ========== 结果保存函数 ==========
def save_result(acc: List[float], nmi: List[float], args) -> None:
    """
    保存最终结果到文件
    强制保存到项目根目录的results文件夹，文件名包含消融参数
    """
    save_dir = os.path.join(PROJECT_ROOT, "results")
    os.makedirs(save_dir, exist_ok=True)  # 创建目录（如果不存在）

    # 生成文件名后缀：包含消融参数，方便区分不同实验
    ablation_suffix = f"_ins{args.use_instance_loss}_clu{args.use_cluster_loss}_ddc{args.use_ddc_loss}_intra{args.use_intra_loss}"
    txt_path = os.path.join(save_dir, f"{args.data_name}{ablation_suffix}.txt")

    # 写入文件
    with open(txt_path, 'w+', encoding='utf-8') as f:
        f.write(f'runs = {len(acc)}\n')  # 写入重复运行次数
        f.write(f'lambda = {args.instance_hyper_parameters}\n')  # 写入实例损失权重
        f.write(f'gama = {args.cluster_hyper_parameters}\n')  # 写入簇损失权重

        # 写入消融实验参数
        f.write(f'\n消融实验参数:\n')
        f.write(f'use_instance_loss: {args.use_instance_loss}\n')
        f.write(f'use_cluster_loss: {args.use_cluster_loss}\n')
        f.write(f'use_ddc_loss: {args.use_ddc_loss}\n')
        f.write(f'use_intra_loss: {args.use_intra_loss}\n')

        # 写入所有Run的ACC
        f.write('\nAll of the ACC: ')
        for a in acc:
            f.write(f'{a:.4f}  ')

        # 写入所有Run的NMI
        f.write('\nAll of the NMI: ')
        for n in nmi:
            f.write(f'{n:.4f}  ')

    print(f"[INFO] 结果已保存至: {txt_path}")


# ========== 主训练函数 ==========
def main():
    # ---------- 1. 解析参数 ----------
    parser = build_parser()  # 构建参数解析器
    global args  # 声明args为全局变量，方便其他函数（如plot_metrics）访问
    args = parser.parse_args()  # 解析命令行参数

    # 关键：打印消融参数，验证是否生效
    print("\n=== 消融实验参数验证 ===")
    print(f"use_instance_loss: {args.use_instance_loss}")
    print(f"use_cluster_loss: {args.use_cluster_loss}")
    print(f"use_ddc_loss: {args.use_ddc_loss}")
    print(f"use_intra_loss: {args.use_intra_loss}")
    print("========================\n")

    # ---------- 2. 更新数据集默认参数 ----------
    update_dataset_defaults(args)

    # ---------- 3. 创建目录 ----------
    for dir_path in [args.log_dir, args.model_dir, args.plot_dir]:
        os.makedirs(dir_path, exist_ok=True)  # exist_ok=True：目录已存在时不报错

    # 打印路径信息，验证是否正确指向项目根目录
    print(f"[INFO] 模型保存目录: {args.model_dir}")
    print(f"[INFO] 日志保存目录: {args.log_dir}")
    print(f"[INFO] 图表保存目录: {args.plot_dir}")

    # ---------- 4. 加载数据集 ----------
    dataset, view_dims, n_views, n_clusters, data_size = load_data(args.data_name)
    print(f"[INFO] 数据集 {args.data_name} 加载完成: n_views={n_views}, n_clusters={n_clusters}, data_size={data_size}")

    # ---------- 5. 构建数据加载器 ----------
    train_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,  # 批次大小
        shuffle=True,  # 打乱顺序
        drop_last=True,  # 丢弃最后一个不完整的batch（避免对比学习时batch_size不一致）
        pin_memory=True if torch.cuda.is_available() else False,  # 锁页内存，加速GPU数据传输
        num_workers=0  # 数据加载线程数，Windows下建议设为0避免多进程错误
    )

    # ---------- 6. 设置随机种子 ----------
    set_seed(args.seed)

    # ---------- 7. 生成运行标识 ----------
    run_tag = make_run_tag(args)
    print(f"[INFO] 运行标识: {run_tag}")

    # ---------- 8. 初始化日志 ----------
    base_log = os.path.join(args.log_dir, run_tag)
    log_path = f"{base_log}.log"
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("# Training Log\n")
        # 写入所有参数配置，JSON格式，indent=2缩进
        f.write(json.dumps(vars(args), indent=2, ensure_ascii=False))
        # 记录消融参数到日志
        f.write("\n\n=== 消融实验参数 ===\n")
        f.write(f"use_instance_loss: {args.use_instance_loss}\n")
        f.write(f"use_cluster_loss: {args.use_cluster_loss}\n")
        f.write(f"use_ddc_loss: {args.use_ddc_loss}\n")
        f.write(f"use_intra_loss: {args.use_intra_loss}\n")

    # ---------- 9. 初始化训练记录 ----------
    accs = []  # 记录所有Run的最佳ACC
    nmis = []  # 记录所有Run的最佳NMI
    purs = []  # 记录所有Run的最佳PUR
    all_runs_plot_data = []  # 记录所有Run的绘图数据

    print('\n========  Trustworthy Contrastive Learning  ========')

    # ---------- 10. 多轮运行循环（对应论文10次取最优） ----------
    for run in range(args.runs):
        print(f"\n[INFO] 开始第 {run + 1}/{args.runs} 轮训练")

        # 记录本轮日志
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"\n\nROUND:{run + 1}")

        # 模型保存路径
        base_run = os.path.join(args.model_dir, f"{run_tag}_run{run + 1}")
        best_path = f"{base_run}_best.pth"

        # 初始化最佳指标
        best_acc = best_nmi = best_pur = 0.0

        # ---------- 11. 初始化模型和优化器 ----------
        model = Network(n_views, n_clusters, view_dims, args.feature_dim)
        model.to(DEVICE)  # 将模型移到指定设备（CPU/GPU）

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=args.learning_rate,
            weight_decay=args.weight_decay
        )

        # ---------- 12. 损失函数懒加载（仅在启用时初始化，节省资源） ----------
        instance_loss = InstanceLoss(args.batch_size, n_clusters, args.instance_temperature,
                                     DEVICE) if args.use_instance_loss else None
        cluster_loss = ClusterLoss(n_clusters, args.cluster_temperature, DEVICE) if args.use_cluster_loss else None
        ddc_loss = DDCLoss(n_clusters, args.ddc_sigma, DEVICE) if args.use_ddc_loss else None

        # 初始化本轮训练指标记录
        plot_loss = []  # 记录每个epoch的平均Loss
        plot_acc = []  # 记录每个epoch的ACC
        plot_nmi = []  # 记录每个epoch的NMI

        # 初始化模态质量q：初始为0.5（中性）
        q_prev = torch.full((n_views,), 0.5, device=DEVICE)

        # ---------- 【数据记录初始化】 ----------
        # 初始化权重历史记录：[epochs, n_views, n_views]
        fea_weights_history = np.zeros((args.epochs, n_views, n_views))
        clu_weights_history = np.zeros((args.epochs, n_views, n_views))
        # 初始化指标历史记录：[epochs, 2]，列分别为ACC、NMI
        metrics_history = np.zeros((args.epochs, 2))
        # ----------------------------------------------------
        intra_loss_history = []  # 每个 epoch 各模态的模态内损失列表 [epoch, n_views]
        quality_history = []  # 每个 epoch 各模态的质量分数 [epoch, n_views]
        # ---------- 13. 训练epoch循环 ----------
        for epoch in range(args.epochs):
            model.train()  # 模型切到训练模式：启用Dropout、BatchNorm的训练行为
            epoch_loss = 0.0  # 初始化本轮总Loss
            epoch_loss_ins = 0.0  # 初始化本轮实例Loss
            epoch_loss_clu = 0.0  # 初始化本轮簇Loss
            epoch_loss_ddc = 0.0  # 初始化本轮DDC Loss
            epoch_loss_intra = 0.0  # 初始化本轮模态内Loss

            # 初始化模态内损失记录：每个视图一个Tensor
            intra_losses_this_epoch = [torch.tensor(0.0, device=DEVICE) for _ in range(n_views)]

            # ---------- 14. 批次循环 ----------
            for batch, (data, _, _) in enumerate(train_loader):
                # 数据移到设备
                for v in range(n_views):
                    data[v] = data[v].to(DEVICE)

                # 前向传播
                instance, local_pred, ddc_out, ddc_hidden = model(data)

                # ---------- 14.1 计算模态内对比损失 ----------
                L_intra_total = torch.tensor(0.0, device=DEVICE)
                loss_intra_list = [torch.tensor(0.0, device=DEVICE) for _ in range(n_views)]

                if args.use_intra_loss:
                    for i in range(n_views):
                        # 构造特征视图1
                        z_view1 = feat_view(
                            instance[i],
                            noise_std=args.feat_noise_std,
                            drop_prob=args.feat_drop_prob,
                            mix_prob=args.feat_mix_prob,
                            x_pool=instance[i].detach()
                        )
                        # 构造特征视图2
                        z_view2 = feat_view(
                            instance[i],
                            noise_std=args.feat_noise_std,
                            drop_prob=args.feat_drop_prob,
                            mix_prob=args.feat_mix_prob,
                            x_pool=instance[i].detach()
                        )
                        # 计算模态内损失
                        li = simclr_intra_loss(z_view1, z_view2, temperature=args.instance_temperature)
                        loss_intra_list[i] = li

                    # 累加所有视图的模态内损失
                    L_intra_total = torch.stack(loss_intra_list).sum()
                    epoch_loss_intra += L_intra_total.item()

                # ---------- 14.2 计算关系权重（交叉加权） ----------
                ins_weight = clu_weight = torch.tensor(0.0, device=DEVICE)
                if args.use_instance_loss or args.use_cluster_loss:
                    with torch.no_grad():  # 权重计算不需要梯度，节省显存
                        if args.use_instance_loss:
                            # 计算实例级权重（注意：代码中用compute_cluster_relation，实际是NMI，对应论文特征级权重w_fea^uv）
                            ins_weight = compute_cluster_relation(local_pred, n_views)
                        if args.use_cluster_loss:
                            # 计算簇级权重（用compute_instance_relation，实际是MMD，对应论文簇级权重w_clu^uv）
                            clu_weight = compute_instance_relation(instance, n_views, args.weighting_method)

                # ---------- 14.3 应用质量门控----------
                ins_weight_q = clu_weight_q = torch.tensor(0.0, device=DEVICE)
                if args.use_intra_loss and (args.use_instance_loss or args.use_cluster_loss):
                    if args.use_instance_loss:
                        ins_weight_q = apply_quality_gate(ins_weight, q_prev, args.quality_beta)
                    if args.use_cluster_loss:
                        clu_weight_q = apply_quality_gate(clu_weight, q_prev, args.quality_beta)
                else:
                    ins_weight_q = ins_weight
                    clu_weight_q = clu_weight

                # ---------- 14.4 计算主体损失 ----------
                w_sub_clu = w_sub_ins = sub_ddc = torch.tensor(0.0, device=DEVICE)

                # 实例损失（FRCL）：仅启用时计算
                if args.use_instance_loss and instance_loss is not None:
                    for i in range(n_views):
                        for j in range(i + 1, n_views):
                            if args.instance_elin:
                                # 使用ELIN（难负样本采样）：传入ddc_out作为伪标签
                                w_sub_ins += ins_weight_q[i][j] * instance_loss(instance[i], instance[j], ddc_out)
                            else:
                                # 不使用ELIN
                                w_sub_ins += ins_weight_q[i][j] * instance_loss(instance[i], instance[j])
                    epoch_loss_ins += w_sub_ins.item()

                # 簇损失（CRCL）：仅启用时计算
                if args.use_cluster_loss and cluster_loss is not None:
                    for i in range(n_views):
                        for j in range(i + 1, n_views):
                            w_sub_clu += clu_weight_q[i][j] * cluster_loss(local_pred[i], local_pred[j])
                    epoch_loss_clu += w_sub_clu.item()

                # DDC损失：仅启用时计算
                if args.use_ddc_loss and ddc_loss is not None:
                    sub_ddc = ddc_loss(ddc_hidden, ddc_out)
                    epoch_loss_ddc += sub_ddc.item()

                # 总损失（对应论文公式：L = L_FRCL + L_CRCL + L_DDC + L_intra）
                loss = (
                        args.instance_hyper_parameters * w_sub_ins +
                        args.cluster_hyper_parameters * w_sub_clu +
                        sub_ddc +
                        args.lambda_intra * L_intra_total
                )

                # ---------- 14.5 反向传播 ----------
                optimizer.zero_grad()  # 清空梯度
                loss.backward()  # 反向传播，计算梯度
                optimizer.step()  # 更新参数

                # 累计总Loss
                epoch_loss += loss.item()

                # 累计模态内损失
                if args.use_intra_loss:
                    for i in range(n_views):
                        intra_losses_this_epoch[i] += loss_intra_list[i].detach()

            # ---------- 15. 更新模态质量（仅启用时更新） ----------
            if args.use_intra_loss:
                # 计算模态内损失的epoch平均（intra_losses_this_epoch 在批次循环中已累加）
                loss_intra_epoch_avg = [li.item() / len(train_loader) for li in intra_losses_this_epoch]
                # 更新质量分数 q_prev
                q_prev = update_quality_from_intra(
                    [torch.tensor(li, device=q_prev.device) for li in loss_intra_epoch_avg],
                    q_prev,
                    args.quality_ema
                )
                # ========== 新增：记录本epoch的模态内损失和质量分数 ==========
                intra_loss_history.append(loss_intra_epoch_avg)  # 长度为 n_views 的列表
                quality_history.append(q_prev.detach().cpu().numpy().copy())  # [n_views] 的numpy数组

            # ---------- 16. 打印本轮epoch信息 ----------
            avg_loss = epoch_loss / len(train_loader)
            avg_ins_loss = epoch_loss_ins / len(train_loader) if args.use_instance_loss else 0.0
            avg_clu_loss = epoch_loss_clu / len(train_loader) if args.use_cluster_loss else 0.0
            avg_ddc_loss = epoch_loss_ddc / len(train_loader) if args.use_ddc_loss else 0.0
            avg_intra_loss = epoch_loss_intra / len(train_loader) if args.use_intra_loss else 0.0

            print(f'Epoch {epoch:3d}: Total Loss = {avg_loss:.6f}, Instance Loss = {avg_ins_loss:.6f}, '
                  f'Cluster Loss = {avg_clu_loss:.6f}, DDC Loss = {avg_ddc_loss:.6f}, Intra Loss = {avg_intra_loss:.6f}')

            # ---------- 17. 验证 ----------
            acc, nmi_score, pur = valid(run, model, DEVICE, dataset, n_views, data_size, epoch)

            # ---------- 18. 更新最佳模型 ----------
            if acc > best_acc:
                best_acc, best_nmi, best_pur = acc, nmi_score, pur
                # 构建最佳模型状态字典
                best_state = {
                    "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                    "args": vars(args),
                    "n_views": n_views,
                    "n_clusters": n_clusters,
                    "view_dims": view_dims,
                    "data_size": data_size,
                    "epoch": epoch,
                    "metrics": {"acc": best_acc, "nmi": best_nmi, "pur": best_pur},
                    "ablation_params": {
                        "use_instance_loss": args.use_instance_loss,
                        "use_cluster_loss": args.use_cluster_loss,
                        "use_ddc_loss": args.use_ddc_loss,
                        "use_intra_loss": args.use_intra_loss
                    }
                }
                torch.save(best_state, best_path)

            # ---------- 保存指定 Epoch 的快照----------
            target_epochs = [0, 50, 100, 199]
            if epoch in target_epochs:
                os.makedirs(args.model_dir, exist_ok=True)
                snapshot_filename = f"{run_tag}_run{run + 1}_epoch{epoch}.pth"
                snapshot_path = os.path.join(args.model_dir, snapshot_filename)
                snapshot_state = {
                    "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                    "args": vars(args),
                    "n_views": n_views,
                    "n_clusters": n_clusters,
                    "view_dims": view_dims,
                    "epoch": epoch,
                }
                torch.save(snapshot_state, snapshot_path)
                # 强制打印，确保看到
                print(f"\n{'=' * 60}")
                print(f"[SNAPSHOT] SUCCESS: Epoch {epoch}")
                print(f"Path: {snapshot_path}")
                print(f"{'=' * 60}\n")
            # ------------------------------------------------------------------
            # ---------- 19. 记录日志 ----------
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(
                    f"\nepoch {epoch:3d}  total_loss {epoch_loss / args.batch_size:12.5f}  "
                    f"loss_instance {epoch_loss_ins / args.batch_size:12.5f}  "
                    f"loss_cluster {epoch_loss_clu / args.batch_size:12.5f}  "
                    f"loss_ddc {epoch_loss_ddc / args.batch_size:12.5f}  "
                    f"loss_intra {epoch_loss_intra / args.batch_size:12.5f}  "
                    f"ACC {acc:.4f}  NMI {nmi_score:.4f}  PUR {pur:.4f}"
                )

            # ---------- 20. 记录绘图数据 ----------
            plot_loss.append(avg_loss)
            plot_acc.append(acc)
            plot_nmi.append(nmi_score)

            # ---------- 【记录当前 Epoch 的全量权重】 ----------
            # 注意：复用代码中已有的 compute_*_relation 函数
            with torch.no_grad():
                # 轻量级方案：直接保存当前计算出的权重矩阵
                # ins_weight 是 compute_cluster_relation 的结果 (NMI) -> 特征级
                # clu_weight 是 compute_instance_relation 的结果 (MMD) -> 簇级
                if 'ins_weight' in locals() and isinstance(ins_weight, torch.Tensor):
                    fea_weights_history[epoch] = ins_weight.detach().cpu().numpy()
                if 'clu_weight' in locals() and isinstance(clu_weight, torch.Tensor):
                    clu_weights_history[epoch] = clu_weight.detach().cpu().numpy()

                # 保存指标
                metrics_history[epoch] = [acc, nmi_score]
            # ------------------------------------------------------------------

        # ---------- 【保存权重历史数据】 ----------
        weights_save_path = os.path.join(args.log_dir, f"{run_tag}_run{run + 1}_exp23_data.npz")
        np.savez(weights_save_path,
                 fea_weights=fea_weights_history,  # 特征级权重历史
                 clu_weights=clu_weights_history,  # 簇级权重历史
                 metrics=metrics_history,  # ACC/NMI 历史
                 loss=plot_loss,  # Loss 历史
                 epochs=args.epochs,
                 n_views=n_views,
                 data_name=args.data_name,
                 use_intra_loss=args.use_intra_loss)  # 标记是否开启了模态内损失
        print(f"[INFO] 实验2/3 数据已保存至: {weights_save_path}")
        # ------------------------------------------------------------

        # ---------- 21. 绘制本轮指标曲线 ----------
        plot_path = plot_metrics(
            loss=plot_loss,
            acc=plot_acc,
            nmi=plot_nmi,
            best_acc=best_acc,
            best_nmi=best_nmi,
            run_tag=run_tag,
            run_idx=run + 1,
            plot_dir=args.plot_dir
        )

        # ---------- 22. 记录本轮数据 ----------
        all_runs_plot_data.append({
            'run': run + 1,
            'loss': plot_loss,
            'acc': plot_acc,
            'nmi': plot_nmi,
            'best_acc': best_acc,
            'best_nmi': best_nmi,
            'plot_path': plot_path
        })

        # ---------- 23. 打印本轮最佳结果 ----------
        print(f"第 {run + 1} 轮最佳性能: ACC = {best_acc:.4f} NMI = {best_nmi:.4f} PUR = {best_pur:.4f}")
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(
                f"\nThe best clustering performance: ACC = {best_acc:.4f} NMI = {best_nmi:.4f} PUR = {best_pur:.4f}"
            )
        # 保存本轮训练过程的模态内损失和质量分数历史
        history_path = os.path.join(args.log_dir, f"{run_tag}_run{run + 1}_intra_q_history.npz")
        np.savez(history_path,
                 intra_loss=np.array(intra_loss_history),  # [epochs, n_views]
                 quality=np.array(quality_history),  # [epochs, n_views]
                 data_name=args.data_name,
                 n_views=n_views)
        print(f"[INFO] 模态内损失与质量分数历史已保存至: {history_path}")
        # ---------- 24. 累计结果 ----------
        accs.append(best_acc)
        nmis.append(best_nmi)
        purs.append(best_pur)

    # ---------- 25. 生成汇总图表 ----------
    generate_summary_plot(all_runs_plot_data, run_tag, args.plot_dir, log_path)

    # ---------- 26. 打印所有结果 ----------
    print(f"\n所有轮次ACC: {[f'{a:.4f}' for a in accs]}")
    print(f"所有轮次NMI: {[f'{n:.4f}' for n in nmis]}")

    # ---------- 27. 保存最终结果 ----------
    save_result(accs, nmis, args)

    # ---------- 28. 记录到日志 ----------
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"\n\nAll of the ACC: {accs}")
        f.write(f"\nAll of the NMI: {nmis}")


# ========== 脚本入口 ==========
if __name__ == '__main__':
    main()