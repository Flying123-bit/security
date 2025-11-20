import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import VarianceThreshold

class DataPreprocessor:
    """
    数据预处理工具类
    负责数据加载、清洗、特征工程和数据集划分
    """

    @staticmethod
    def load_and_preprocess_data(file_path, label_column='label', test_size=0.3, random_state=42):
        """
        加载和预处理数据
        """
        print("正在加载和预处理数据...")

        # 读取数据
        if file_path.endswith('.csv'):
            df = pd.read_csv(file_path)
        else:
            raise ValueError("不支持的文件格式，请使用CSV文件")

        print(f"原始数据形状: {df.shape}")

        # 数据清洗
        df_clean = DataPreprocessor.advanced_data_cleaning(df)

        # 分离特征和标签
        if label_column not in df_clean.columns:
            raise ValueError(f"标签列 '{label_column}' 在数据中未找到")

        X = df_clean.drop(columns=[label_column])
        y = df_clean[label_column]

        # 标签编码
        label_encoder = None
        if y.dtype == 'object':
            label_encoder = LabelEncoder()
            y = label_encoder.fit_transform(y)
            print(f"标签编码映射: {dict(zip(label_encoder.classes_, range(len(label_encoder.classes_))))}")

        # 特征归一化
        scaler = MinMaxScaler()
        X_scaled = scaler.fit_transform(X)

        feature_names = X.columns.tolist()

        # 数据分割 - 分层抽样
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=test_size, random_state=random_state, stratify=y
        )

        print(f"处理后数据: {X_scaled.shape[0]} 个样本, {X_scaled.shape[1]} 个特征")
        print(f"训练集: {X_train.shape}, 测试集: {X_test.shape}")

        return X_train, X_test, y_train, y_test, feature_names, label_encoder, scaler

    @staticmethod
    def advanced_data_cleaning(df):
        """
        高级数据清洗策略
        """
        print("进行高级数据清洗...")

        # 1. 移除完全空值的列
        initial_cols = df.shape[1]
        df = df.dropna(axis=1, how='all')
        if initial_cols != df.shape[1]:
            print(f"移除了 {initial_cols - df.shape[1]} 个完全空值的列")

        # 2. 移除重复行
        initial_rows = df.shape[0]
        df = df.drop_duplicates()
        if initial_rows != df.shape[0]:
            print(f"移除了 {initial_rows - df.shape[0]} 个重复行")

        # 3. 处理缺失值
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        categorical_columns = df.select_dtypes(include=['object']).columns

        # 数值列用中位数填充
        for col in numeric_columns:
            if df[col].isnull().sum() > 0:
                df[col].fillna(df[col].median(), inplace=True)

        # 类别列用众数填充
        for col in categorical_columns:
            if df[col].isnull().sum() > 0:
                mode_val = df[col].mode()[0] if not df[col].mode().empty else 'Unknown'
                df[col].fillna(mode_val, inplace=True)

        # 4. 移除低方差列
        selector = VarianceThreshold(threshold=0.01)
        numeric_data = df.select_dtypes(include=[np.number])
        if not numeric_data.empty:
            selector.fit(numeric_data)
            low_variance_cols = numeric_data.columns[~selector.get_support()].tolist()
            if low_variance_cols:
                df = df.drop(columns=low_variance_cols)
                print(f"移除了 {len(low_variance_cols)} 个低方差列")

        print(f"清洗后数据形状: {df.shape}")
        return df

    @staticmethod
    def create_sample_dataset(output_path='sample_network_data.csv', n_samples=2000):
        """
        创建示例网络安全数据集
        """
        from sklearn.datasets import make_classification

        print("创建网络安全示例数据集...")

        n_features = 100
        n_classes = 6

        # 创建数据
        X, y = make_classification(
            n_samples=n_samples,
            n_features=n_features,
            n_informative=40,
            n_redundant=30,
            n_repeated=10,
            n_classes=n_classes,
            n_clusters_per_class=2,
            flip_y=0.01,
            random_state=42
        )

        # 创建特征名称
        base_features = [
            '流量持续时间', '协议类型', '服务类型', 'TCP标志', '源端口', '目标端口',
            '源字节数', '目标字节数', '相同主机计数', '相同服务计数', '错误率'
        ]

        # 扩展特征名称
        feature_names = base_features + [f'网络特征_{i}' for i in range(n_features - len(base_features))]

        # 创建DataFrame
        df = pd.DataFrame(X, columns=feature_names[:n_features])

        # 添加标签
        attack_types = ['正常流量', 'DoS攻击', '端口扫描', '暴力破解', 'Web攻击', '僵尸网络']
        y_labels = [attack_types[i % len(attack_types)] for i in y]
        df['攻击类型'] = y_labels

        # 保存数据
        df.to_csv(output_path, index=False, encoding='utf-8')

        print(f"示例数据集已保存到: {output_path}")
        print(f"数据集形状: {df.shape}")
        print("标签分布:")
        print(df['攻击类型'].value_counts())

        return df

    @staticmethod
    def analyze_dataset(file_path):
        """
        分析数据集的基本信息
        """
        df = pd.read_csv(file_path)

        print("数据集分析报告:")
        print("=" * 50)
        print(f"数据集形状: {df.shape}")
        print(f"特征数量: {df.shape[1] - 1}")
        print(f"样本数量: {df.shape[0]}")

        # 数据类型分析
        print("\n数据类型分布:")
        print(df.dtypes.value_counts())

        # 缺失值分析
        missing_values = df.isnull().sum()
        missing_percentage = (missing_values / len(df)) * 100
        missing_info = pd.DataFrame({
            '缺失数量': missing_values,
            '缺失比例%': missing_percentage
        })
        missing_info = missing_info[missing_info['缺失数量'] > 0]

        if not missing_info.empty:
            print("\n缺失值分析:")
            print(missing_info)
        else:
            print("\n没有缺失值")

        # 标签分布
        label_column = df.columns[-1]
        print(f"\n标签分布 ({label_column}):")
        print(df[label_column].value_counts())

        return df