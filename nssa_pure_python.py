import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_selection import mutual_info_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import  cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings

warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class NSSAAlgorithm:
    """
    网络安全态势感知核心算法
    实现特征选择、模型训练和评估
    """

    def __init__(self, n_clusters=25, k_neighbors=5, random_state=42):
        self.n_clusters = n_clusters
        self.k_neighbors = k_neighbors
        self.random_state = random_state
        self.selected_features = None
        self.feature_importance = None
        self.model = None

    def hybrid_feature_selection(self, X, y, feature_names):
        """
        混合特征选择: KMeans聚类 + 互信息分析
        """
        print(" 开始混合特征选择...")
        start_time = time.time()

        n_features = X.shape[1]

        # 阶段1: 使用KMeans对特征进行聚类
        print("阶段1: 使用KMeans进行特征聚类...")
        X_features = X.T
        kmeans = KMeans(n_clusters=self.n_clusters, random_state=self.random_state)
        feature_clusters = kmeans.fit_predict(X_features)

        # 阶段2: 计算互信息
        print("阶段2: 互信息分析...")
        mi_scores = mutual_info_classif(X, y, random_state=self.random_state)

        # 阶段3: 从每个簇中选择多个最优特征
        print("阶段3: 从每个簇中选择最优特征...")
        selected_features = []
        feature_scores = []

        for cluster_id in range(self.n_clusters):
            cluster_features = [idx for idx, cluster in enumerate(feature_clusters)
                                if cluster == cluster_id]

            if cluster_features:
                # 选择当前簇中MI最高的2个特征
                cluster_features_sorted = sorted(cluster_features,
                                                 key=lambda x: mi_scores[x], reverse=True)
                num_to_select = min(2, len(cluster_features_sorted))
                selected_features.extend(cluster_features_sorted[:num_to_select])

                for idx in cluster_features_sorted[:num_to_select]:
                    feature_scores.append((idx, mi_scores[idx]))

        # 去重并排序
        selected_features = list(set(selected_features))
        feature_scores.sort(key=lambda x: x[1], reverse=True)

        self.selected_features = selected_features
        self.feature_importance = {feature_names[idx]: score for idx, score in feature_scores}

        selection_time = time.time() - start_time

        print(f" 从 {n_features} 个原始特征中选择了 {len(selected_features)} 个特征")
        print(f"特征选择完成，耗时: {selection_time:.2f} 秒")
        print(" 按互信息排序的前15个特征:")
        for i, (idx, score) in enumerate(feature_scores[:15]):
            print(f"  {i + 1}. {feature_names[idx]}: {score:.4f}")

        return self.selected_features

    def create_feature_subset(self, X, selected_indices):
        """
        创建选定特征的子集
        """
        return X[:, selected_indices]

    def train_model(self, X_train, y_train, use_knn=False):
        """
        训练分类模型
        """
        print(" 训练分类模型...")
        start_time = time.time()

        if use_knn:
            self.model = KNeighborsClassifier(n_neighbors=self.k_neighbors)
            model_name = "K近邻(KNN)"
        else:
            self.model = RandomForestClassifier(
                n_estimators=150,
                max_depth=25,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=self.random_state
            )
            model_name = "随机森林"

        self.model.fit(X_train, y_train)
        training_time = time.time() - start_time

        print(f" {model_name}模型训练完成，耗时: {training_time:.2f} 秒")

        return self.model

    def evaluate_model(self, X_test, y_test, dataset_name="测试集"):
        """
        评估模型性能
        """
        if self.model is None:
            raise ValueError("模型未训练，请先调用train_model方法")

        print(f"\n {dataset_name}评估结果:")

        # 预测
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)

        # 计算指标
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)

        # 计算AUC
        if len(np.unique(y_test)) == 2:
            fpr, tpr, _ = roc_curve(y_test, y_pred_proba[:, 1])
            auc_score = auc(fpr, tpr)
        else:
            from sklearn.preprocessing import label_binarize
            from sklearn.metrics import roc_auc_score
            y_test_bin = label_binarize(y_test, classes=np.unique(y_test))
            try:
                auc_score = roc_auc_score(y_test_bin, y_pred_proba, average='macro', multi_class='ovr')
            except:
                auc_score = 0.5

        print(f"准确率: {accuracy:.4f}")
        print(f"精确率: {precision:.4f}")
        print(f"召回率: {recall:.4f}")
        print(f"F1分数: {f1:.4f}")
        print(f"AUC: {auc_score:.4f}")

        # 详细分类报告
        print(f"\n详细分类报告:")
        print(classification_report(y_test, y_pred, zero_division=0))

        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'auc': auc_score,
            'predictions': y_pred
        }

    def plot_feature_importance(self, top_n=15, save_path='feature_importance.png'):
        """
        绘制特征重要性图
        """
        if not self.feature_importance:
            print("没有可用的特征重要性数据")
            return

        top_features = sorted(self.feature_importance.items(),
                              key=lambda x: x[1], reverse=True)[:top_n]

        features, scores = zip(*top_features)

        plt.figure(figsize=(12, 8))
        plt.barh(range(len(features)), scores, color='steelblue', alpha=0.7)
        plt.yticks(range(len(features)), features, fontsize=10)
        plt.xlabel('互信息分数')
        plt.title(f'前 {top_n} 个最重要特征')
        plt.gca().invert_yaxis()
        plt.grid(axis='x', alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

        return top_features

    def plot_confusion_matrix(self, y_true, y_pred, save_path='confusion_matrix.png'):
        """
        绘制混淆矩阵
        """
        cm = confusion_matrix(y_true, y_pred)

        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True)
        plt.title('混淆矩阵')
        plt.ylabel('真实标签')
        plt.xlabel('预测标签')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

        return cm

    def quick_evaluate_feature_subset(self, X, y, feature_indices):
        """
        快速评估特征子集的质量
        """
        X_subset = X[:, feature_indices]
        model = RandomForestClassifier(n_estimators=50, random_state=self.random_state)
        scores = cross_val_score(model, X_subset, y, cv=3, scoring='accuracy')
        return scores.mean()