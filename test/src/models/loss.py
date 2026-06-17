import torch
import torch.nn as nn
import math
from kernel import vector_kernel, cdist  # 从kernel.py导入核矩阵、距离计算函数
# vector_kernel和cdist是 DDC 损失、MMD 模态相似度计算的基础，完全匹配论文中对核方法的需求。


class InstanceLoss(nn.Module):  # 特征级可靠对比损失（FRCL）
    # 特征级可靠对比损失（FRCL），核心是 InfoNCE 损失，同时加入了假负样本移除和难负样本采样（ELIN），对应论文公式LFRCL
    # 其中 ℓ fea uv为模态对(u,v)的实例级 InfoNCE 损失。

    def __init__(self, batch_size, n_clusters, temperature, device):    # 初始化参数与掩码
        super(InstanceLoss, self).__init__()
        self.batch_size = batch_size  # 批次大小N
        self.n_clusters = n_clusters  # 聚类数K
        self.temperature = temperature  # 温度系数τ1（文中设为0.1）
        self.device = device  # 设备（CPU/GPU）

        self.mask = self.mask_correlated_samples(batch_size)  # 生成正/负样本掩码
        self.negative_samples_ratio = 0.5  # 难负样本采样比例（代码改进点）
        self.criterion = nn.CrossEntropyLoss(reduction="sum")  # 交叉熵损失，sum模式
    # temperature对应论文中的τ1，控制相似度的分布锐度；
    # mask_correlated_samples生成掩码，区分正样本（同一实例的不同视图）和负样本（其他实例）；
    # negative_samples_ratio是代码改进点，用于难负样本采样，提升对比学习效率。

    def _get_negative(self, final_pred):
        # 难负样本采样（ELIN）
        # 该方法是代码改进点，对应论文中 “假负样本移除” 的扩展，实现难负样本挖掘
        pos_idx = torch.arange(0, 2 * self.batch_size).long()  # 生成0~2N-1的索引（2N是拼接后的总样本数）

        pseudo_label = final_pred.detach().argmax(dim=1)  # 从最终预测中提取伪标签（argmax得到簇ID）
        pseudo_label = torch.cat(2 * [pseudo_label], dim=0)  # 拼接两次，对应z_i和z_j的拼接
        # final_pred.detach()：切断梯度，伪标签不参与训练；
        # argmax(dim=1)：将软分配转为硬簇 ID，作为伪标签；
        # torch.cat(2 * [pseudo_label], dim=0)：拼接后伪标签长度为 2N，与z = torch.cat((z_i, z_j), dim=0)对应。
        # 伪标签用于识别假负样本（同一簇的不同实例不应作为负样本），对应论文中 “通过最终聚类结果以自监督方式移除假负样本对” 的设计。

        eye = torch.eye(self.n_clusters, device=self.device)  # 生成K×K的单位矩阵
        weights = (1 - eye[pseudo_label])[:, pseudo_label[pos_idx]].T  # 构造权重矩阵：同一簇的样本权重为0（假负样本），不同簇为1
        # eye[pseudo_label]：将伪标签转为 one-hot 编码（2N×K）；
        # 1 - eye[pseudo_label]：one-hot 取反，同一簇的位置为 0，不同簇为 1；
        # [:, pseudo_label[pos_idx]].T：构造 2N×2N 的权重矩阵，weights[i,j]表示样本 i 和 j 是否为有效负样本（1 = 有效，0 = 假负样本）。

        n_negative = int(self.negative_samples_ratio * pseudo_label.size(0))  # 计算采样的负样本数量（0.5*2N=N）
        # 0.5的采样率基本最好了
        # n_negative = torch.sum(weights, dim=1).min().long()  # 取最小有效负样本数，避免采样不足
        neg_idx = torch.multinomial(weights, n_negative, replacement=True)  # 多项式采样：从有效负样本中采样n_negative个
        # torch.multinomial(weights, n_negative, replacement=True)：根据权重矩阵采样，权重高的（难负样本，即相似度高但不同簇的样本）被采样概率大；
        # replacement=True：允许重复采样，保证负样本数量足够。
        # 难负样本采样是代码改进点，让对比学习聚焦于 “难区分的样本对”，提升特征判别性，对应论文中 “可靠对比学习” 的核心思想。

        return pos_idx, neg_idx  # 返回正样本索引和采样的负样本索引

    def mask_correlated_samples(self, batch_size):      # 生成正 / 负样本掩码
        N = 2 * batch_size  # 拼接后的总样本数：z_i（N）+ z_j（N）= 2N
        mask = torch.ones((N, N))  # 初始化全1掩码
        mask = mask.fill_diagonal_(0)  # 对角线置0：样本自身不是负样本
        for i in range(batch_size):
            mask[i, batch_size + i] = 0  # z_i[i]和z_j[i]是正样本，不是负样本
            mask[batch_size + i, i] = 0  # 对称位置也置0
        mask = mask.bool()  # 转为布尔类型，方便索引
        return mask
        # 掩码形状为 2N×2N，mask[i,j]=False表示样本 i 和 j 是正样本或自身，不应作为负样本；
        # 正样本对为(i, batch_size+i)和(batch_size+i, i)，即同一实例的两个视图（z_i 和 z_j）。
        # 完全匹配论文中 “同一实例的不同模态作为正样本对，其余为负样本对” 的对比学习设计。

    def forward(self, z_i, z_j, final_pred=None):       # 计算特征级对比损失
        N = 2 * self.batch_size  # 拼接后的总样本数
        z = torch.cat((z_i, z_j), dim=0)  # 拼接z_i和z_j：(2N, D)，D为特征维度
        # z_i和z_j是两个视图的特征（或同一视图的两个增强视图），拼接后统一计算相似度。

        sim = torch.matmul(z, z.T) / self.temperature  # 计算余弦相似度矩阵（未归一化，实际是点积，因z通常已归一化）
        # torch.matmul(z, z.T)：计算点积矩阵，若 z 已通过 L2 归一化，则等价于余弦相似度；
        # / self.temperature：除以温度系数 τ1，控制相似度分布的锐度。
        # 对应论文中特征级对比损失的相似度计算

        sim_i_j = torch.diag(sim, self.batch_size)  # 提取z_i和z_j的正样本相似度：对角线偏移batch_size
        sim_j_i = torch.diag(sim, -self.batch_size)  # 对称位置的正样本相似度
        # torch.diag(sim, self.batch_size)：提取主对角线向上偏移batch_size的元素，即sim[i, batch_size+i]（z_i [i] 和 z_j [i] 的相似度）；
        # torch.diag(sim, -self.batch_size)：提取向下偏移的元素，即sim[batch_size+i, i]。

        positive_samples = torch.cat((sim_i_j, sim_j_i), dim=0).reshape(N, 1)  # 拼接正样本相似度：(2N, 1)
        # 将两部分正样本相似度拼接，形状为 2N×1，对应 2N 个样本的正样本相似度。

        if final_pred is None:
            negative_samples = sim[self.mask].reshape(N, -1)  # 无伪标签时：用掩码提取所有负样本
        else:
            pos_idx, neg_idx = self._get_negative(final_pred)  # 有伪标签时：调用难负样本采样
            negative_samples = sim[pos_idx.reshape(-1, 1), neg_idx].reshape(N, -1)  # 提取采样的负样本相似度
        # final_pred is None：不使用难负样本采样，直接用掩码提取所有有效负样本，形状为 2N×(2N-2)（每个样本有 2N-2 个负样本）；
        # else：使用难负样本采样，sim[pos_idx.reshape(-1, 1), neg_idx]提取采样的负样本相似度，形状为 2N×N。
        # final_pred is not None时对应论文中 “自监督移除假负样本”，代码进一步扩展为难负样本采样，是改进点。

        labels = torch.zeros(N).to(self.device).long()  # 标签全0：正样本在logits的第0列
        logits = torch.cat((positive_samples, negative_samples), dim=1)  # 拼接正/负样本相似度：(2N, 1+N_neg)
        loss = self.criterion(logits, labels)  # 计算交叉熵损失
        loss /= N  # 平均损失：除以2N
        # labels全 0：因为logits的第 0 列是正样本相似度，其余列是负样本，对应分类任务的 “第 0 类”；
        # self.criterion(logits, labels)：交叉熵损失，sum 模式；
        # loss /= N：平均到每个样本，等价于reduction="mean"。
        # 完全匹配 InfoNCE 损失的计算方式，对应论文中的ℓ fea uv。

        return loss


class ClusterLoss(nn.Module):       # 簇级可靠对比损失（CRCL），核心是簇级 InfoNCE 损失 + 熵约束
    # 论文公式：LCRCL
    # 其中ℓ clu uv为模态对(u,v)的簇级 InfoNCE 损失，H(Yu)为簇分配的熵损失。

    def __init__(self, class_num, temperature, device):     # 初始化参数与掩码
        super(ClusterLoss, self).__init__()
        self.class_num = class_num  # 聚类数K
        self.temperature = temperature  # 温度系数τ2（论文中设为1.0）
        self.device = device  # 设备

        self.mask = self.mask_correlated_clusters()  # 生成簇级正/负样本掩码
        self.criterion = nn.CrossEntropyLoss(reduction="sum")  # 交叉熵损失
        self.similarity_f = nn.CosineSimilarity(dim=2)  # 余弦相似度函数，用于簇分配向量
        # temperature对应论文中的τ2，控制簇级相似度的锐度；
        # similarity_f用于计算簇分配向量的余弦相似度，对应论文中簇级对比损失的相似度计算。

    def mask_correlated_clusters(self):
        N = 2 * self.class_num  # 拼接后的总簇数：c_i（K）+ c_j（K）= 2K
        mask = torch.ones((N, N))  # 初始化全1掩码
        mask = mask.fill_diagonal_(0)  # 对角线置0：簇自身不是负样本
        for i in range(self.class_num):
            mask[i, self.class_num + i] = 0  # c_i[i]和c_j[i]是正样本（同一簇的不同视图）
            mask[self.class_num + i, i] = 0  # 对称位置置0
        mask = mask.bool()  # 转为布尔类型
        return mask
        # 与InstanceLoss.mask_correlated_samples逻辑一致，但对象是簇（K 个）而非样本（N 个），正样本对为同一簇的不同视图分配。
        # 对应论文中 “簇级对比学习将同一簇的不同模态分配作为正样本对” 的设计。

    def forward(self, c_i, c_j):
        # 1. 计算熵损失ne_loss：防止簇分配塌缩
        p_i = c_i.sum(0).view(-1)  # 对c_i的样本维度求和，得到每个簇的总分配：(K,)
        p_i /= p_i.sum()  # 归一化，得到簇分配的概率分布
        ne_i = math.log(p_i.size(0)) + (p_i * torch.log(p_i)).sum()  # 计算c_i的熵损失：log(K) + sum(p*log(p))
        # p_i是簇分配的边缘分布，若所有样本均匀分配到 K 个簇，则p_i=[1/K, 1/K, ..., 1/K]；
        # math.log(p_i.size(0))即log(K)；
        # (p_i * torch.log(p_i)).sum()是分布的熵，均匀分布时熵最大为log(K)，此时ne_i=0；若所有样本塌缩到一个簇，p_i=[1, 0, ..., 0]，熵为 0，ne_i=log(K)（最大损失）。
        # 对应论文中的 −∑u=1 M H(Yu)，熵损失防止簇分配塌缩到单一簇，保证簇的多样性。

        p_j = c_j.sum(0).view(-1)  # 同理计算c_j的边缘分布
        p_j /= p_j.sum()
        ne_j = math.log(p_j.size(0)) + (p_j * torch.log(p_j)).sum()  # 计算c_j的熵损失
        ne_loss = ne_i + ne_j  # 总熵损失

        # 2. 计算簇级对比损失
        c_i = c_i.t()  # 转置c_i：(N, K) -> (K, N)，每行是一个簇的分配向量
        c_j = c_j.t()  # 转置c_j：(N, K) -> (K, N)
        N = 2 * self.class_num  # 拼接后的总簇数：2K
        c = torch.cat((c_i, c_j), dim=0)  # 拼接c_i和c_j：(2K, N)
        # 转置后每行代表一个簇的分配向量，方便计算簇间相似度。

        sim = self.similarity_f(c.unsqueeze(1), c.unsqueeze(0)) / self.temperature  # 计算簇间余弦相似度矩阵：(2K, 2K)
        # c.unsqueeze(1)：(2K, 1, N)；c.unsqueeze(0)：(1, 2K, N)；
        # self.similarity_f(..., ...)：计算最后一维（N 维）的余弦相似度，得到 (2K, 2K) 的相似度矩阵；
        # / self.temperature：除以温度系数 τ2。
        # 对应论文中簇级对比损失的相似度计算s(yiu,yjv)。

        sim_i_j = torch.diag(sim, self.class_num)  # 提取c_i和c_j的正样本相似度：对角线偏移class_num
        sim_j_i = torch.diag(sim, -self.class_num)  # 对称位置的正样本相似度
        # 与InstanceLoss类似，提取同一簇的不同视图分配的相似度。

        positive_clusters = torch.cat((sim_i_j, sim_j_i), dim=0).reshape(N, 1)  # 拼接正样本相似度：(2K, 1)
        negative_clusters = sim[self.mask].reshape(N, -1)  # 用掩码提取负样本相似度：(2K, 2K-2)

        labels = torch.zeros(N).to(positive_clusters.device).long()  # 标签全0
        logits = torch.cat((positive_clusters, negative_clusters), dim=1)  # 拼接正/负样本相似度
        loss = self.criterion(logits, labels)  # 计算交叉熵损失
        loss /= N  # 平均损失
        # 与InstanceLoss逻辑一致，对象是簇而非样本。

        return loss + ne_loss  # 总损失：簇级对比损失 + 熵损失
        # 完全匹配论文的LCRCL，对比损失对齐模态间簇分配，熵损失防止塌缩。

class DDCLoss(nn.Module):       # 深度散度聚类损失（LDDC）
    # D1：簇内压缩项，基于核方法让同一簇样本特征更紧凑；
    # D2：簇分配正交项，让不同簇的分配向量正交；
    # D3：单形角点逼近项，让簇分配向 one-hot 靠近.
    # 对应论文公式：LDDC=D1+D2+D3

    def __init__(self, n_clusters, sigma, device):
        super(DDCLoss, self).__init__()
        self.n_clusters = n_clusters  # 聚类数K
        self.eye = torch.eye(n_clusters, device=device)  # K×K单位矩阵，用于D3的单形角点
        self.sigma = sigma  # 核函数的σ参数（论文中设为0.15）
        self.eps = 1e-9  # 数值稳定性常量
        # self.eye对应论文中的单形角点eb（one-hot 向量）；
        # self.sigma对应论文中核函数的 σ 参数，由vector_kernel自适应计算。

    def _triu(self, x):     # 计算上三角元素和
        return torch.sum(torch.triu(x, diagonal=1))  # 提取x的上三角（对角线偏移1，排除对角线），求和
        # torch.triu(x, diagonal=1)返回上三角矩阵，对角线及以下为 0；求和得到所有i<j的元素和。
        # 用于计算D1和D3中的两两簇散度（仅计算i<j避免重复）。

    def _at_least_epsilon(self, x, eps=None):       # 数值稳定性保护
        if eps is None:
            eps = self.eps
        return torch.where(x < eps, x.new_tensor(eps), x)  # 若x<eps，替换为eps，否则保留x
        # 防止 x 过小导致除法 / 对数 / 平方根出现nan/inf，保证数值稳定性。

    def _d_cs(self, ddc_hidden, ddc_out):       # 计算基于核的簇散度（D1和D3的核心）
        k_mat = vector_kernel(ddc_hidden, self.sigma)  # 计算ddc_hidden的高斯核矩阵：(N, N)
        # dc_hidden是 DDC 模块的隐藏层特征（论文中用于计算核矩阵），vector_kernel生成高斯核矩阵K。
        # 对应论文中D1的核矩阵计算，基于 Cauchy-Schwartz 散度的多密度推广。

        nom = torch.t(ddc_out) @ k_mat @ ddc_out  # 计算分子：(K, N) @ (N, N) @ (N, K) = (K, K)
        # ddc_out是簇分配矩阵（N×K），每行是一个样本的软分配；
        # torch.t(ddc_out) @ k_mat @ ddc_out：计算簇间的核相似度矩阵，nom[i,j]表示簇 i 和簇 j 的核相似度。
        #对应论文中D1的分子δiT K δj（δi是簇 i 的分配向量）。

        dnom_squared = torch.unsqueeze(torch.diagonal(nom), -1) @ torch.unsqueeze(torch.diagonal(nom),
                                                                                  0)  # 计算分母的平方：(K, 1) @ (1, K) = (K, K)
        # torch.diagonal(nom)：提取 nom 的对角线元素，即nom[i,i]（簇 i 的自核相似度）；
        # torch.unsqueeze(..., -1)：(K,) -> (K, 1)；torch.unsqueeze(..., 0)：(K,) -> (1, K)；
        # 矩阵乘法得到dnom_squared[i,j] = nom[i,i] * nom[j,j]。
        # 对应论文中D1的分母根号下δiT K δi δjT K δj的平方。

        nom = self._at_least_epsilon(nom)  # 保护分子，避免过小
        dnom_squared = self._at_least_epsilon(dnom_squared, eps=self.eps ** 2)  # 保护分母平方，eps^2对应分母的eps

        d = 2 / (self.n_clusters * (self.n_clusters - 1)) * self._triu(
            nom / torch.sqrt(dnom_squared))  # 计算散度：归一化因子 * 上三角和
        # nom / torch.sqrt(dnom_squared)：计算 Cauchy-Schwartz 散度的核化版本；
        # self._triu(...)：求和所有i<j的散度；
        # 2 / (K*(K-1))：归一化因子，K 个簇有K∗(K−1)/2个两两组合，乘以 2 后平均。
        # 完全对应论文中的D1（当输入是ddc_hidden和ddc_out时）或D3（当输入是ddc_hidden和mat时）。
        return d

    def forward(self, ddc_hidden, ddc_out):
        batch_size = ddc_out.size(0)  # 批次大小N
        ddc_1 = self._d_cs(ddc_hidden, ddc_out)  # D1：簇内压缩项
        # D1让同一簇样本的特征在核空间更紧凑，不同簇更分离。

        ddc_2 = 2 / (batch_size * (batch_size - 1)) * self._triu(ddc_out @ torch.t(ddc_out))  # D2：簇分配正交项
        # ddc_out @ torch.t(ddc_out)：计算样本间的簇分配相似度矩阵（N×N），[i,j]表示样本 i 和 j 的分配向量点积；
        # self._triu(...)：求和所有i<j的点积；
        # 2 / (N*(N-1))：归一化因子。
        # 对应论文中的D2=triu(CT C)，让不同样本的簇分配向量正交，促进簇间分离。

        mat = torch.exp(-cdist(ddc_out, self.eye))  # 计算ddc_out与单形角点的核矩阵：(N, K)
        ddc_3 = self._d_cs(ddc_hidden, mat)  # D3：单形角点逼近项
        # cdist(ddc_out, self.eye)：计算 ddc_out（N×K）与单位矩阵（K×K，即单形角点eb）的成对平方距离；
        # torch.exp(-...)：计算核矩阵，等价于vector_kernel的简化版；
        # _d_cs(ddc_hidden, mat)：用mat替代ddc_out计算散度，让簇分配向单形角点（one-hot）靠近。
        # 对应论文中的D3，让簇分配更接近硬分配（one-hot），提升聚类置信度。

        ddc_loss = ddc_1 + ddc_2 + ddc_3  # 总DDC损失
        return ddc_loss
