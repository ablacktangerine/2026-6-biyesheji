import torch
import torch.nn as nn
import torch.nn.functional as F
# PyTorch 核心库，nn用于构建网络层，F提供激活函数等功能接口，支撑整个网络的定义与前向传播。

def he_init_weights(module):    # 实现何凯明初始化（Kaiming Normal Initialization），专门针对 ReLU 激活函数设计。
    # 训练稳定的关键保障，避免梯度消失 / 爆炸。
    if isinstance(module, (nn.Conv2d, nn.Linear)):  # 仅对卷积层和全连接层的权重初始化；
        nn.init.kaiming_normal_(module.weight)  # 使用正态分布初始化权重，方差为\sqrt{2/\text{fan_in}}，保证 ReLU 激活后梯度仍能有效传播。


class Encoder(nn.Module):   # 单视图特征编码器
    """
    该类实现论文中的模态特定编码器（Modality-specific Encoder）
    将不同维度的异构多视图特征映射到统一的低维隐空间
    对应论文中 “Raw Feature Encoders → High Feature” 的流程。
    """

    def __init__(self, dim_in, dim_out):
        super(Encoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(dim_in, 512),  # 第一层：输入维度→512
            nn.ReLU(),  # ReLU激活
            nn.Linear(512, 512),  # 第二层：512→512
            nn.ReLU(),  # ReLU激活
            nn.Linear(512, dim_out),  # 第三层：512→输出维度（fea_dim）
            nn.ReLU(),  # 最后一层ReLU激活
        )
        """
        采用3 层全连接 MLP结构，维度变化为：dim in → 512 → 512 → dim out
        所有隐藏层后接 ReLU 激活，保证非线性表达能力；
        dim_in是单视图的原始特征维度（不同视图可能不同），dim_out是统一的隐空间维度（论文中设为 256）。
        完全匹配论文中 “模态特定编码器” 的设计：每个视图有独立的编码器，处理异构输入；
        维度设置与论文一致：隐藏层 512 维，输出层 256 维（fea_dim=256）。
        """

    def forward(self, x):
        return self.encoder(x)
        # 输入原始特征x，通过nn.Sequential依次经过 3 层 MLP+ReLU，输出编码后的高维特征Hm。
        # 对应论文中的 “High Feature Hm”，是后续特征融合、对比学习的基础。

class DDC(nn.Module):
    """
    深度散度聚类（Deep Divergence-based Clustering）模块
    同时输出簇分配概率和隐藏层特征，支撑LDDC损失的计算，对应论文中 “Data Clustering Module” 的设计。
    """

    def __init__(self, input_dim, hidden_dim, n_clusters):
        super().__init__()

        self.hidden = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),  # 隐藏层：输入维度→hidden_dim
            nn.BatchNorm1d(hidden_dim),  # BatchNorm1d：加速训练、稳定分布
            nn.ReLU(),  # ReLU激活
        )
        # 隐藏层维度hidden_dim固定为 100（代码注释明确 “CoMVC 中的 hidden 的 dim_out 为 100”）；
        # nn.BatchNorm1d(hidden_dim)：对隐藏层特征做批归一化，加速训练收敛，避免内部协变量偏移；
        # input_dim是编码后的特征维度（fea_dim=256）。

        self.output = nn.Sequential(
            nn.Linear(hidden_dim, n_clusters),  # 输出层：hidden_dim→聚类数K
            nn.Softmax(dim=1)  # Softmax：输出簇分配概率（和为1）
        )
        # 输出层维度为聚类数n_clusters（对应论文中的K）；
        # nn.Softmax(dim=1)：沿样本维度（dim=1）做 Softmax，输出每个样本属于K个簇的概率Ym（或C）。
        # 完全复现论文中 DDC 模块的结构：隐藏层 + 批归一化 + 输出层 Softmax；
        # 隐藏层特征用于计算LDDC的核矩阵，输出层用于簇分配和对比学习。

    def forward(self, x):       # 前向传播
        hidden = self.hidden(x)  # 计算隐藏层特征（用于DDC损失的核矩阵）
        output = self.output(hidden)  # 计算簇分配概率
        return output, hidden
        # 输入x（编码后的特征或融合特征），先经过隐藏层得到hidden；
        # 再经过输出层得到output（簇分配概率）；
        # 同时返回output和hidden，output用于对比学习和最终聚类，hidden用于计算LDDC
        # output对应论文中的Ym（单视图簇分配）或C（融合特征簇分配）；
        # hidden对应论文中用于计算核矩阵的特征，支撑LDDC的D1和D3项。

class Network(nn.Module):
    # 该类是论文核心架构的端到端实现，整合多视图编码器、可学习特征融合、对比学习投影头与共享 DDC 模块，对应论文的整体框架图。

    def __init__(self, n_views, n_clusters, dims_in, fea_dim, use_pro=False):
        super(Network, self).__init__()
        self.n_views = n_views  # 视图数M（论文中的M）
        self.n_clusters = n_clusters  # 聚类数K（论文中的K）
        # 保存视图数和聚类数，供后续模块使用。

        self.encoders = [Encoder(dim_in, fea_dim) for dim_in in dims_in]
        self.encoders = nn.ModuleList(self.encoders)
        # 列表推导式：为每个视图创建独立的Encoder，输入维度为dims_in（各视图原始维度的列表），输出维度统一为fea_dim；
        # nn.ModuleList(self.encoders)：将编码器列表封装为ModuleList，确保所有编码器参数被正确注册到主网络，支持 GPU 加速和优化器更新。
        # 对应论文中的 “Modality-specific Encoders”，每个视图有独立的编码器，处理异构输入。

        # 特征融合权重
        self.fusion_weights = nn.Parameter(torch.full((n_views,), 1 / n_views), requires_grad=True)
        # nn.Parameter(...)：将融合权重定义为可学习参数，随网络一起训练；
        # torch.full((n_views,), 1 / n_views)：初始化为均匀分布，每个视图的初始权重为1/M；
        # requires_grad=True：允许梯度回传，自动优化融合权重。
        # 对应论文中的 “Feature Fusion” 模块，融合权重w fus m为可学习参数；
        # 初始化均匀分布，保证训练初期各视图贡献均衡，后续通过训练自动调整。


        # 固定，CoMVC中的hidden的dim_out为100
        self.ddc = DDC(input_dim=fea_dim, hidden_dim=100, n_clusters=n_clusters)
        # 创建共享的 DDC 模块，所有视图和融合特征共用同一个 DDC；
        # input_dim=fea_dim：输入为编码后的特征维度（256）；
        # hidden_dim=100：固定为 100，与论文 / CoMVC 的设置一致。
        # 共享 DDC 模块保证所有视图的簇分配在同一空间，促进模态间对齐。

        if use_pro:
            self.instance_projector = nn.Sequential(
                nn.Linear(fea_dim, fea_dim),  # 第一层：fea_dim→fea_dim
                nn.ReLU(),  # ReLU激活
                nn.Linear(fea_dim, 128),  # 第二层：fea_dim→128（对比学习常用维度）
            )
        else:
            self.instance_projector = nn.Identity()  # 不使用投影头，直接返回原特征
            # 何的初始化方式
            self.apply(he_init_weights)  # 对整个网络应用何凯明初始化
        # use_pro：布尔参数，控制是否使用对比学习投影头；
        # 投影头结构：2 层 MLP，将fea_dim映射到 128 维（对比学习常用的低维空间）；
        # nn.Identity()：恒等映射，不做任何变换；
        # self.apply(he_init_weights)：递归遍历网络所有模块，对卷积层 / 全连接层应用何初始化。
        # 投影头是对比学习的常见组件；

    def _weighted_fused_feature(self, high_feature, norm_weights=True):     # 可学习加权特征融合
        # if norm_weights:
        #     weights = nn.functional.softmax(self.fusion_weights, dim=0)
        # fused_feature = torch.sum(weights[None, None, :] * torch.stack(high_feature, dim=-1), dim=-1)
        weights = nn.functional.softmax(self.fusion_weights, dim=0) if norm_weights else self.fusion_weights
        # norm_weights=True：对融合权重做 Softmax 归一化，保证 ∑m=1 M w fus m=1；
        # nn.functional.softmax(self.fusion_weights, dim=0)：沿视图维度（dim=0）做 Softmax，得到归一化后的权重。

        fused_feature = torch.sum(weights[None, None, :] * torch.stack(high_feature, dim=-1), dim=-1)
        """
        torch.stack(high_feature, dim=-1)：将多视图特征列表沿最后一维堆叠，形状从[(N, fea_dim)]*M变为(N, fea_dim, M)；
        weights[None, None, :]：将权重从(M,)扩展为(1, 1, M)，利用广播机制与堆叠后的特征相乘；
        torch.sum(..., dim=-1)：沿视图维度（dim=-1）求和，得到融合特征(N, fea_dim)。
        """

        return fused_feature
        # 完全复现论文中的特征融合公式：F = ∑m=1 M w fus m Hm；
        # Softmax 归一化保证权重合法，可学习参数让模型自动为高质量视图分配更高权重。

    def forward(self, x):       # 主网络前向传播（核心流程）
        instance = []  # 存储用于对比学习的投影特征
        local_output = []  # 存储每个视图的簇分配
        high_feature = []  # 存储每个视图编码后的高维特征
        # 初始化三个列表，分别收集不同用途的输出。

        for i in range(self.n_views):
            z = self.encoders[i](x[i])  # 第i个视图的原始特征→编码后的高维特征
            high_feature.append(z)  # 加入high_feature列表
            instance.append(self.instance_projector(z))  # 投影后加入instance列表（用于对比学习）
            local_pred, _ = self.ddc(z)  # 第i个视图的簇分配（忽略hidden）
            local_output.append(local_pred)  # 加入local_output列表
        """
        循环遍历每个视图：
        z = self.encoders[i](x[i])：用第 i 个编码器编码第 i 个视图的原始特征，得到Hi；
        high_feature.append(z)：保存编码后的特征，用于后续融合；
        instance.append(self.instance_projector(z))：对编码特征做投影（或恒等），得到用于特征级对比学习（FRCL）的特征；
        local_pred, _ = self.ddc(z)：用共享 DDC 模块得到第 i 个视图的簇分配Yi，用于簇级对比学习（CRCL）。
        对应论文中 “Raw Feature Encoders → High Feature → Local Cluster Assignments” 的流程；
        instance用于 FRCL，local_output用于 CRCL，完全匹配双级对比学习的设计。
        """

        # 特征融合
        fused_feature = self._weighted_fused_feature(high_feature)
        # 调用_weighted_fused_feature，对high_feature做可学习加权融合，得到融合特征F。

        # 融合特征过ddc
        final_output, ddc_hidden = self.ddc(fused_feature)
        """
        融合特征输入共享 DDC 模块，得到最终簇分配C和隐藏层特征ddc_hidden；
        final_output用于最终聚类和LDDC的簇分配，ddc_hidden用于计算LDDC的核矩阵。
        对应论文中 “Fused Feature → Final Clustering” 的流程；
        final_output是论文的最终聚类结果，ddc_hidden支撑LDDC的计算。
        """
        return instance, local_output, final_output, ddc_hidden
        # 返回四个关键输出：
        # instance：用于特征级可靠对比损失（FRCL）；
        # local_output：用于簇级可靠对比损失（CRCL）；
        # final_output：用于最终聚类评估和LDDC；
        # ddc_hidden：用于计算LDDC的核矩阵。