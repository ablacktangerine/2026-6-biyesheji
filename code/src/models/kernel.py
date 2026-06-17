import torch as th  # 核心：所有计算基于PyTorch张量，支持GPU加速
from torch.nn.functional import relu  # 核心：用于修正距离矩阵的负数值（浮点误差导致）

EPSILON = 1E-9  # 核心：数值稳定性常量，避免除零/对数零/分母过小等问题
# 论文中所有涉及除法、指数、对数的计算都需要数值稳定性保护，EPSILON是深度学习中通用的极小值（10^-9），确保计算不出现nan/inf

def kernel_from_distance_matrix(dist, rel_sigma, min_sigma=EPSILON): # 从距离矩阵生成高斯核矩阵
    # 该函数是核心工具函数，对应文章中高斯径向基核（RBF）的实现
    # 其中σ由距离矩阵的中位数乘以rel_sigma得到（文章中采用的自适应核宽度策略）。
    """
    Compute a Gaussian kernel matrix from a distance matrix.
    :param dist: Distance matrix  # 成对距离矩阵（N×N）
    :type dist: th.Tensor
    :param rel_sigma: Multiplication factor for the sigma hyperparameter  # σ的缩放因子（论文中设为0.15）
    :type rel_sigma: float
    :param min_sigma: Minimum value for sigma. For numerical stability.  # σ的最小值，防止过小导致数值溢出
    :type min_sigma: float
    :return: Kernel matrix  # 高斯核矩阵（N×N）
    :rtype: th.Tensor
    """
    # 论文中 DDC 损失、MMD 模态相似度计算均使用 RBF 核，该函数是这些模块的底层实现。

    # `dist` can sometimes contain negative values due to floating point errors, so just set these to zero.
    dist = relu(dist)
    # 距离矩阵理论上所有元素≥0，但浮点运算误差（如1e-16 - 2e-16）可能导致极小负数；
    # relu(dist)等价于th.max(dist, 0)，将所有负数修正为 0，确保距离非负。

    sigma2 = rel_sigma * th.median(dist)
    # th.median(dist)：计算距离矩阵的中位数（论文中常用的自适应σ选择策略，避免受极端值影响）；
    # rel_sigma：缩放因子（论文中默认 0.15），控制核宽度；
    # sigma2：对应公式中的σ2(实际代码中是σ)
    # 后续公式中除以2σ2等价于除以2*(\text{rel_sigma}*\text{median})^2，此处代码简化为\sigma2 = \text{rel_sigma}*\text{median}，最终分母为2∗σ2）。
    # 自适应核宽度是论文中 “无参数” 设计的一部分，无需手动调参，符合 PDMC-RCL 的核心设计理念。

    # Disable gradient for sigma
    sigma2 = sigma2.detach()    # detach()切断 σ² 的梯度传播，确保 σ 仅由数据统计特性决定，不参与模型训练。
    # σ是核函数的超参数，而非模型可学习参数，符合 “参数无关” 的设计目标。

    sigma2 = th.where(sigma2 < min_sigma, sigma2.new_tensor(min_sigma), sigma2)
    # th.where(condition, x, y)：条件判断，若sigma2 < min_sigma，则替换为min_sigma，否则保留原值；
    # sigma2.new_tensor(min_sigma)：创建与sigma2同设备（CPU/GPU）、同类型的张量，避免设备不匹配错误。
    # 防止σ过小导致exp(−大数值)趋近于 0，引发数值下溢，保证核矩阵的数值稳定性。

    k = th.exp(- dist / (2 * sigma2))
    return k
    # 代入RBF核公式,注意：dist是平方距离矩阵，因此无需额外平方，直接代入即可。
    # 该核矩阵是 DDC 损失中 “簇内压缩项”“单形角点逼近项” 的核心计算组件，也是 MMD 模态相似度的基础。

def vector_kernel(x, rel_sigma=0.15):   # 从特征矩阵直接生成核矩阵
    # 该函数是kernel_from_distance_matrix的封装，简化 “特征矩阵→距离矩阵→核矩阵” 的流程，是论文中最常用的核矩阵生成接口。
    """
    Compute a kernel matrix from the rows of a matrix.

    :param x: Input matrix  # 特征矩阵（N×D），N为样本数，D为特征维度
    :type x: th.Tensor
    :param rel_sigma: Multiplication factor for the sigma hyperparameter  # σ缩放因子，默认0.15（论文取值）
    :type rel_sigma: float
    :return: Kernel matrix  # 高斯核矩阵（N×N）
    :rtype: th.Tensor
    """
    return kernel_from_distance_matrix(cdist(x, x), rel_sigma)
    # 先调用cdist(x, x)计算特征矩阵x的成对平方距离矩阵；再传入kernel_from_distance_matrix生成核矩阵。
    # 论文中对单模态特征计算核矩阵时，直接使用该函数，例如计算模态内特征的核矩阵用于 DDC 损失。

def cdist(X, Y):    # 计算成对平方距离矩阵
    # 实现高效的成对平方欧氏距离计算，避免了显式计算两两差值，大幅提升效率。
    """
    Pairwise distance between rows of X and rows of Y.

    :param X: First input matrix  # 特征矩阵1（N×D）
    :type X: th.Tensor
    :param Y: Second input matrix  # 特征矩阵2（M×D）
    :type Y: th.Tensor
    :return: Matrix containing pairwise distances between rows of X and rows of Y  # 平方距离矩阵（N×M）
    :rtype: th.Tensor
    """
    # 论文中所有成对距离计算（如特征间距离、簇中心间距离）均基于该高效实现，确保大规模数据集（如 NUSWIDE）的训练效率。

    # 分部计算平方距离
    xyT = X @ th.t(Y)
    # th.t(Y)：转置 Y（M×D→D×M）；
    # X @ th.t(Y)：矩阵乘法，得到XYT（N×M），对应公式中的xiTyj项。时间复杂度：O(NMD)，是距离计算的核心步骤。

    x2 = th.sum(X**2, dim=1, keepdim=True)
    # X**2：逐元素平方；
    # th.sum(..., dim=1, keepdim=True)：沿特征维度（dim=1）求和，得到每个样本的平方范数∥xi∥2；
    # keepdim=True：保持维度为（N×1），避免广播错误。

    y2 = th.sum(Y**2, dim=1, keepdim=True)
    # 同理，得到 Y 中每个样本的平方范数∥yj∥2，维度为（M×1）。

    d = x2 - 2 * xyT + th.t(y2)
    # th.t(y2)：将 y2 从（M×1）转置为（1×M）；
    # 代入平方距离公式
    # 利用 PyTorch 的广播机制，x2（N×1）与 th.t (y2)（1×M）自动扩展为（N×M），与 xyT（N×M）逐元素计算。
    # 该实现比th.cdist(X, Y, p=2)**2更高效（尤其是在 GPU 上），是论文代码优化的关键细节。

    return d
