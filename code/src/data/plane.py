import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from dataloader import load_data
from sklearn.cluster import KMeans
import numpy as np
from sklearn.metrics import confusion_matrix
from scipy.optimize import linear_sum_assignment
"""
os：设置环境变量，保证实验可复现性；
matplotlib/seaborn：绘制 t-SNE 可视化图，对应论文中 Fig.6 的特征分布分析；
TSNE：将高维多视图特征降到 2 维，直观展示数据分布；
load_data：从dataloader.py导入，加载论文中的多视图数据集（如 Caltech-3V）；
KMeans：对单视图做聚类，作为多视图聚类的基线；
confusion_matrix/linear_sum_assignment：实现标签对齐，解决聚类 ID 顺序不一致问题。
论文的核心动机是 “多视图质量不均”，该文件通过可视化和基线聚类，直接验证这一动机。
"""
os.environ["OMP_NUM_THREADS"] = '1'
"""
设置 OpenMP 线程数为 1，强制 KMeans 单线程运行。
KMeans 的多线程初始化会引入随机波动，单线程保证实验结果完全可复现，符合顶会论文的科研规范。
"""


def best_map(label, pred, n_clusters):
    """
    跨视图标签对齐
    该函数实现聚类标签的匈牙利算法对齐
    解决不同视图 KMeans 输出的簇 ID 顺序不一致问题（例如视图 0 的簇 0 可能对应视图 1 的簇 2）
    逻辑与metric.py中的cluster_acc一致，但更轻量，仅用于标签对齐而非计算 ACC。
    """
    cmat = confusion_matrix(label, pred)  # 计算混淆矩阵：cmat[i][j]表示“参考标签i，预测标签j”的样本数
    # label是参考标签（如视图 0 的 KMeans 结果），pred是待对齐标签（如视图 1 的 KMeans 结果），混淆矩阵是匈牙利算法的输入。

    ri, ci = linear_sum_assignment(-cmat)  # 匈牙利算法：找最大权重匹配（因linear_sum_assignment求最小，故用-cmat转成最小问题）
    """
    linear_sum_assignment是最小权重二分图匹配算法，我们需要找 “参考标签 - 预测标签” 的最大匹配（最多样本对齐）；
    用-cmat将最大权重问题转换为最小权重问题，等价于求原矩阵的最大匹配；
    返回值(ri, ci)：ri是参考标签索引，ci是匹配的预测标签索引。
    """
    ordered = cmat[np.ix_(ri, ci)]  # 提取对齐后的混淆矩阵（该代码中未实际使用，仅预留）

    # confusion[i, j] = np.sum(np.logical_and(idx2i, idx2j))

    new_pred = np.zeros(pred.shape)  # 初始化对齐后的预测标签数组
    for i in ri:
        new_pred[pred == ci[i]] = i  # 遍历匹配对：将pred中等于ci[i]的位置，赋值为对应的参考标签i
    # 根据匈牙利算法的匹配结果，将待对齐标签pred的 ID 替换为参考标签label的 ID，完成标签对齐。
    return new_pred  # 返回对齐后的预测标签



def run_k_means(fea, n_clusters, n_views=None):
    """
    单视图 K-Means 聚类基线
    该函数对每个视图单独做 K-Means 聚类，生成单视图聚类基线，对应论文中 “单模态聚类方法” 的对比实验（如论文 Table III 中的 KM、Ncuts）。
    """
    cluster_result = []  # 初始化聚类结果列表
    k_means = KMeans(n_clusters, n_init=100, random_state=100)  # 初始化KMeans：n_init=100（运行100次取最优），random_state=100（固定种子）
    # n_init=100：KMeans 对初始中心敏感，运行 100 次取 SSE 最小的结果，保证聚类质量；
    # random_state=100：固定随机种子，保证可复现性。
    # 论文需要与单视图基线比较，该函数生成的结果是多视图聚类的 “下限”。

    if n_views is not None:
        for v in range(n_views):
            y_pred = k_means.fit_predict(fea[v])  # 对第v个视图做KMeans，返回聚类标签
            cluster_result.append(y_pred)  # 加入结果列表
    # 遍历每个视图，单独聚类，fea[v]是第 v 个视图的原始特征。

    return cluster_result  # 返回所有视图的聚类结果


def t_sne(x, hue, ax, title=None, legend_title=None, cmap="tab10", legend_loc=1, **kwargs):
    """
    t-SNE 特征可视化
    该函数封装 t-SNE 降维和 seaborn 散点图绘制，用于直观展示多视图特征的分布，对应论文中 Fig.6 的聚类过程可视化分析。
    """
    x = TSNE(n_components=2).fit_transform(x)  # t-SNE降维：将高维特征x降到2维
    # TSNE(n_components=2)使用默认参数（perplexity=30 等），将高维特征映射到 2 维平面，保留局部结构。
    # t-SNE 是观察多视图特征分布的核心工具，可直观验证 “不同视图质量不均” 的假设（质量高的视图簇更紧凑）。

    pl = sns.scatterplot(x=x[:, 0], y=x[:, 1], hue=hue, ax=ax, legend="full", palette=cmap,
                         **kwargs)  # 绘制散点图：x/y是降维后的坐标，hue是颜色标签
    """
    hue=hue：根据标签（真实标签 / 预测标签 / 原型标签）着色；
    legend="full"：显示所有图例；
    palette=cmap：颜色映射（如tab10、hls）。
    """

    leg = pl.get_legend()  # 获取图例对象
    leg._loc = legend_loc  # 设置图例位置（1=右上角，非官方推荐但可用）

    if title is not None:
        ax.set_title(title)  # 设置子图标题
    if legend_title is not None:
        leg.set_title(legend_title)  # 设置图例标题

def main():
    """
    主流程（数据探索与可视化）
    实现 “加载数据→单视图 KMeans→跨视图原型挖掘→t-SNE 可视化” 的完整流程，对应论文中对多视图数据特性的分析。
    """
    # 加载数据
    name = "Caltech-6V"  # 指定数据集
    dataset, view_dims, n_views, n_clusters, data_size = load_data(name)  # 调用dataloader.py的load_data加载数据
    # Caltech-3V是论文中用于验证方法有效性的核心数据集（3 视图、1400 样本、7 类），符合论文的实验设置。

    # n_views = dataset.n_views  # 冗余代码，已从load_data返回
    # n_clusters = dataset.n_clusters  # 冗余代码
    labels = np.squeeze(dataset.labels)  # squeeze去掉多余维度：从(N,1)转为(N,)
    views = dataset.data_views  # 获取所有视图的原始特征列表
    # data_size = dataset.data_size  # 冗余代码

    # 每个视角做k-means
    local_clustering = run_k_means(views, n_clusters, n_views)  # 对所有视图单独做KMeans
    # 生成单视图聚类基线，用于对比多视图聚类的性能提升。

    for v in range(1, n_views):
        local_clustering[v] = best_map(local_clustering[0], local_clustering[v],
                                       n_clusters)  # 从v=1开始，将所有视图的KMeans标签对齐到v0的标签顺序
    # 以视图 0 的 KMeans 结果为参考，对齐其他视图的标签，确保不同视图的簇 ID 可比较。
    # 对齐后才能分析 “跨视图聚类一致性”，这是论文中 “可靠模态对权重” 计算的基础（NMI 需要对齐的标签）。

    proto_idx = np.where(np.all(local_clustering[0][np.newaxis, :] == local_clustering, axis=0))[
        0]  # 找原型样本索引：所有视图在该样本的聚类结果都与v0一致
    """
    local_clustering[0][np.newaxis, :]：将 v0 的聚类结果从(N,)扩展为(1, N)；
    local_clustering是长度为n_views的列表，转为数组后为(n_views, N)；
    np.all(..., axis=0)：沿视图维度（axis=0）判断 “所有视图的聚类结果是否与 v0 一致”，返回(N,)的布尔数组；
    np.where(...)：提取布尔数组为 True 的索引，即跨视图一致的原型样本。
    这些原型样本是 “高质量样本” 的代表 —— 它们在所有视图中都被聚到同一个簇，说明其特征一致性强、噪声少；
    这与论文中 “可靠对比学习” 的核心思想高度契合：强化高质量样本 / 模态对的学习，抑制低质量的干扰。
    """

    proto2cluster = local_clustering[0][proto_idx]  # 原型样本在v0中的簇ID

    proto_label = []  # 初始化原型标签列表（用于可视化）
    for v in range(n_views):
        l = np.zeros_like(labels)  # 创建与labels同形状的全零数组
        l[proto_idx] = proto2cluster  # 原型样本位置设为对应的簇ID
        not_proto_idx = np.array(list(set(range(data_size)) - set(proto_idx)))  # 非原型样本索引
        l[not_proto_idx] = labels.max() + 1  # 非原型样本设为“新类别”（labels.max()+1），用于在图中区分
        proto_label.append(l)  # 加入原型标签列表
    # 构造专门的proto_label，原型样本显示为真实簇 ID，非原型样本显示为统一的 “其他类”，方便在 t-SNE 图中观察原型样本的分布。

    # t-sne画图
    fig, ax = plt.subplots(n_views, 3, figsize=(20, 10))  # 创建子图：n_views行，3列，画布大小(20,10)
    # 每行对应一个视图，3 列分别展示 “真实标签”、“KMeans 预测”、“原型样本”。

    for v in range(n_views):
        # 第1列：真实标签分布
        t_sne(x=views[v], hue=labels, ax=ax[v][0], title="true", legend_title="cluster",
              hue_order=sorted(list(set(labels))), cmap="tab10")
        # 第2列：单视图KMeans预测分布（已对齐标签）
        t_sne(x=views[v], hue=local_clustering[v], ax=ax[v][1], title="pred", legend_title="cluster",
              hue_order=sorted(list(set(labels))), cmap="hls")
        # 第3列：原型样本分布
        t_sne(x=views[v], hue=proto_label[v], ax=ax[v][2], title="pred", legend_title="cluster",
              hue_order=sorted(list(set(labels))), cmap="hls")
    """
    第 1 列（true）：用真实标签着色，展示原始数据的簇结构；
    第 2 列（pred）：用对齐后的 KMeans 预测标签着色，展示单视图聚类的效果；
    第 3 列（pred）：用proto_label着色，展示跨视图一致的原型样本分布。
    该可视化直接验证论文的核心观察：“不同视图质量不均”—— 质量高的视图，第 1 列的真实簇更紧凑，第 2 列的 KMeans 预测更准确；
    第 3 列的原型样本通常位于簇的中心，验证了 “原型样本是高质量代表” 的假设，为论文中 “可靠对比学习权重” 提供数据支撑。
    """
    plt.show()


if __name__ == '__main__':
    main()
