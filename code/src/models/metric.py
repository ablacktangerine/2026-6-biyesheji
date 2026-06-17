"""
评估核心
负责实现聚类性能指标计算、标签对齐、全量验证等功能
完全复现论文中 ACC、NMI 等关键指标的计算逻辑
并补充了 ARI、PUR 等常用聚类评估指标。
"""
from sklearn.metrics import v_measure_score, adjusted_rand_score, accuracy_score, confusion_matrix
from scipy.optimize import linear_sum_assignment
from torch.utils.data import DataLoader
import numpy as np
import torch
from matplotlib import pyplot as plt
from sklearn.manifold import TSNE
"""
sklearn.metrics：提供聚类评估的基础指标，v_measure_score对应论文的NMI（归一化互信息），adjusted_rand_score对应ARI（调整兰德指数）；
scipy.optimize.linear_sum_assignment：匈牙利算法实现，用于解决聚类标签与真实标签的 “顺序不一致” 问题，是计算 ACC 的关键；
torch.utils.data.DataLoader：加载验证数据集；
matplotlib/TSNE：预留的可视化工具，对应论文中 t-SNE 特征可视化分析（Fig.6）。
论文明确使用ACC和NMI作为主要评估指标，上述库是实现这些指标的核心工具。
"""

def cluster_acc(y_true, y_pred):
    """
    计算聚类准确率（ACC）
    该函数实现论文中聚类准确率（ACC）的计算
    核心是用匈牙利算法对齐聚类标签与真实标签（因为聚类输出的簇 ID 顺序与真实标签顺序无关），对应论文中 ACC 的计算公式
    """
    y_true = y_true.astype(np.int64)  # 将真实标签转为int64，确保类型一致
    assert y_pred.size == y_true.size  # 断言：预测标签与真实标签数量必须一致
    # 类型转换避免后续计算出现类型错误；
    # 断言保证数据完整性，防止样本不匹配。

    D = max(y_pred.max(), y_true.max()) + 1  # 计算混淆矩阵的大小：最大标签ID+1（覆盖所有可能的簇/类别）
    w = np.zeros((D, D), dtype=np.int64)  # 初始化混淆矩阵w，w[i][j]表示“预测为簇i，真实为类别j”的样本数
    # D是混淆矩阵的维度，确保覆盖预测和真实标签的所有可能取值；
    # 混淆矩阵w是后续匈牙利算法的输入。

    for i in range(y_pred.size):
        w[y_pred[i], y_true[i]] += 1  # 遍历所有样本，填充混淆矩阵
    # 统计每个 “预测簇 - 真实类别” 对的样本数量，构建混淆矩阵。

    u = linear_sum_assignment(w.max() - w)  # 匈牙利算法：找最大权重匹配（因linear_sum_assignment求最小，故用w.max()-w转成最小问题）
    """
    linear_sum_assignment是最小权重二分图匹配算法，但我们需要找 “预测簇 - 真实类别” 的最大匹配（即最多样本对齐）；
    用w.max() - w将最大权重问题转换为最小权重问题，等价于求原矩阵的最大匹配；
    返回值u是一个元组(row_ind, col_ind)，其中row_ind是预测簇索引，col_ind是匹配的真实类别索引。
    这是计算 ACC 的核心步骤，解决了聚类标签无固定顺序的问题
    """
    ind = np.concatenate([u[0].reshape(u[0].shape[0], 1), u[1].reshape([u[0].shape[0], 1])],
                         axis=1)  # 将匹配的索引拼接为二维数组，每行是[预测簇, 真实类别]
    # 将匈牙利算法的返回值整理为方便遍历的格式。

    return sum([w[i, j] for i, j in ind]) * 1.0 / y_pred.size  # 计算准确率：匹配的样本数/总样本数
    ## sum([w[i, j] for i, j in ind])：统计所有匹配对的样本总数（即正确对齐的样本数）；
    # 乘以1.0转为浮点数，除以总样本数得到 ACC。


def purity(y_true, y_pred):
    """
     聚类纯度（Purity）的计算，常用的补充评估指标，衡量每个簇中占比最大的真实类别的样本比例。
    """
    y_voted_labels = np.zeros(y_true.shape)  # 初始化投票后的标签数组
    labels = np.unique(y_true)  # 获取真实标签的唯一值
    ordered_labels = np.arange(labels.shape[0])  # 生成有序标签（0,1,...,K-1），避免真实标签不连续
    # ordered_labels将真实标签重新映射为连续的 0~K-1，避免因标签不连续导致后续直方图计算错误。

    for k in range(labels.shape[0]):
        y_true[y_true == labels[k]] = ordered_labels[k]  # 将真实标签替换为有序标签
    # 遍历替换，完成真实标签的连续化映射。

    labels = np.unique(y_true)  # 重新获取连续化后的真实标签
    bins = np.concatenate((labels, [np.max(labels) + 1]), axis=0)  # 构建直方图的bins：[0,1,...,K, K+1]，覆盖所有标签
    # bins用于np.histogram，确保统计所有连续化后的真实标签。

    for cluster in np.unique(y_pred):
        hist, _ = np.histogram(y_true[y_pred == cluster], bins=bins)  # 统计该预测簇中，各真实类别的样本数
        winner = np.argmax(hist)  # 取样本数最多的真实类别作为该簇的“投票标签”
        y_voted_labels[y_pred == cluster] = winner  # 将该簇所有样本的投票标签设为winner
    """
    对每个预测簇，统计真实标签的分布；
    argmax(hist)找到占比最大的真实类别，作为该簇的代表标签；
    将该簇所有样本的 “投票标签” 设为该代表标签。
    """
    return accuracy_score(y_true, y_voted_labels)  # 计算投票标签与真实标签的准确率，即纯度
    # 用sklearn.metrics.accuracy_score计算纯度，本质是 “每个簇只看最多数的类别，计算整体准确率”。

def evaluate(label, pred):
    """
    综合计算所有聚类指标
    该函数是评估的统一接口，同时计算论文中使用的 ACC、NMI，以及补充的 ARI、PUR，对应论文实验结果的指标体系。
    """
    nmi = v_measure_score(label, pred)  # 计算NMI：v_measure_score在beta=1时等价于归一化互信息
    # v_measure_score是同质性（Homogeneity）和完整性（Completeness）的调和平均，当beta=1（默认）时，完全等价于论文中使用的归一化互信息（NMI）；
    # 这是论文的核心评估指标之一，用于衡量聚类结果与真实标签的互信息。

    ari = adjusted_rand_score(label, pred)  # 计算ARI：调整兰德指数，衡量聚类结果与真实标签的一致性
    acc = cluster_acc(label, pred)  # 计算ACC：调用自定义的cluster_acc函数
    pur = purity(label, pred)  # 计算PUR：调用自定义的purity函数
    return nmi, ari, acc, pur  # 返回四个指标


def valid(run, model, device, dataset, view, data_size, epoch=None):
    """
    全量验证流程
    该函数是验证的主流程，实现 “加载全量数据→模型前向传播→计算指标→打印结果” 的完整闭环，对应论文中每个 epoch 结束后的验证步骤。
    """
    eval_loader = DataLoader(
        dataset,
        batch_size=data_size,  # 批次大小设为总样本数，一次性加载所有数据
        shuffle=False,  # 不打乱顺序，保证样本索引一致
    )
    # batch_size=data_size：全量加载数据，避免分批处理导致的指标计算误差；
    # shuffle=False：验证时不打乱数据，保证样本顺序与原始一致。

    for batch, (x, y, _) in enumerate(eval_loader):
        for v in range(view):
            x[v] = x[v].to(device)  # 将每个视图的特征移到指定设备（CPU/GPU）
    # 遍历eval_loader（实际只有一个 batch）；
    # 将多视图特征列表中的每个视图移到device，适配模型的设备。

    labels = y.detach().data.numpy().squeeze()  # 提取真实标签：detach切断梯度→转numpy→squeeze去掉多余维度
    # detach()：避免标签参与梯度计算；
    # squeeze()：去掉形状为 1 的维度（如从(N,1)转为(N,)）。

    # get pred
    model.eval()  # 模型切到评估模式：关闭Dropout、BatchNorm的训练行为
    with torch.no_grad():  # 关闭梯度计算：节省显存，加速前向传播
        _, _, final_output, _ = model(x)  # 前向传播：只取final_output（最终簇分配）
    model.train()  # 模型切回训练模式：恢复Dropout、BatchNorm的训练行为
    """
    model.eval()：验证时必须切换到评估模式，否则 BatchNorm 会使用当前 batch 的统计量，导致结果不稳定；
    torch.no_grad()：验证时不需要反向传播，关闭梯度计算可大幅节省显存；
    前向传播时忽略instance、local_output、ddc_hidden，只取final_output（融合特征的簇分配，对应论文的最终聚类结果C）；
    验证结束后切回train()，保证后续训练正常进行。
    """

    # Clustering results
    pred = final_output.cpu().detach().numpy()  # final_output移到CPU→转numpy
    pred = np.argmax(pred, axis=1)  # argmax得到硬聚类标签：取概率最大的簇ID
    pred = pred.squeeze()  # 去掉多余维度
    nmi, ari, acc, pur = evaluate(labels, pred)  # 调用evaluate计算四个指标
    # argmax(axis=1)：将软分配（概率分布）转为硬聚类标签（簇 ID）；
    # 调用evaluate完成指标计算。

    # 混淆矩阵
    # cmat = confusion_matrix(labels, pred)
    # ri, ci = linear_sum_assignment(-cmat)
    # ordered = cmat[np.ix_(ri, ci)]
    # 预留的混淆矩阵计算代码，被注释掉，可用于分析聚类结果的详细分布。

    if epoch is not None:
        # print('Confusion Matrix:')
        # print(ordered)
        print('Epoch {}'.format(epoch),
              'The clustering performance: ACC = {:.4f} NMI = {:.4f} ARI = {:.4f} PUR={:.4f}'.format(acc, nmi, ari,
                                                                                                     pur))
    # 如果传入epoch（训练过程中验证），打印带 epoch 号的指标，方便观察训练过程中的性能变化。


        # if epoch in {0, 5,15,24}:
        #     tsne = TSNE(n_components=2, random_state=42)
        #     tsne_results = tsne.fit_transform(final_output.cpu().detach().numpy())
        #
        #     plt.figure(figsize=(8, 6))
        #     scatter = plt.scatter(tsne_results[:, 0], tsne_results[:, 1], c=labels, cmap='viridis', alpha=0.6)
        #     plt.colorbar(scatter, label='True Labels')
        #     plt.title(f't-SNE visualization at run {run}epoch {epoch}')
        #     plt.xlabel('t-SNE 1')
        #     plt.ylabel('t-SNE 2')
        #     plt.show()
        #预留的 t-SNE 可视化代码，被注释掉，对应论文中 Fig.6 的特征可视化分析，可用于观察不同 epoch 的特征分布变化。

    else:
        # print('Confusion Matrix:')
        # print(ordered)
        print(
            'The clustering performance: ACC = {:.4f} NMI = {:.4f} ARI = {:.4f} PUR={:.4f}'.format(acc, nmi, ari, pur))
    # 如果未传入epoch（单独验证），打印普通的指标结果。

    return acc, nmi, pur  # 返回ACC、NMI、PUR（用于保存最佳模型等后续操作）