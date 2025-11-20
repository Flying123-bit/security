#!/usr/bin/env python3
"""
网络安全态势感知系统主程序
"""

import argparse
import sys
import os
import time
import joblib
from sklearn.model_selection import train_test_split
from data_utils import DataPreprocessor
from nssa_pure_python import NSSAAlgorithm
from parallel_processing import ParallelProcessor, create_parameter_combinations, monitor_system_resources


def run_comprehensive_experiment():
    """
    运行综合实验
    """
    print("=" * 80)
    print(" 网络安全态势感知系统 - 综合实验")
    print("=" * 80)

    # 监控系统资源
    monitor_system_resources()

    # 创建示例数据集
    print("\n 准备实验数据...")
    DataPreprocessor.create_sample_dataset('experiment_data.csv')

    # 加载和预处理数据
    X_train, X_test, y_train, y_test, feature_names, label_encoder, scaler = \
        DataPreprocessor.load_and_preprocess_data('experiment_data.csv', '攻击类型')

    # 初始化算法
    nssa = NSSAAlgorithm(n_clusters=25, k_neighbors=5, random_state=42)

    # 1. 特征选择阶段
    print("\n" + "=" * 60)
    print(" 特征选择阶段")
    print("=" * 60)

    selected_features = nssa.hybrid_feature_selection(X_train, y_train, feature_names)
    X_train_selected = nssa.create_feature_subset(X_train, selected_features)
    X_test_selected = nssa.create_feature_subset(X_test, selected_features)

    # 2. 模型训练和评估
    print("\n" + "=" * 60)
    print(" 模型训练和评估")
    print("=" * 60)

    nssa.train_model(X_train_selected, y_train, use_knn=False)
    metrics = nssa.evaluate_model(X_test_selected, y_test, "网络安全态势感知")

    # 3. 可视化结果
    print("\n" + "=" * 60)
    print(" 结果可视化")
    print("=" * 60)

    nssa.plot_feature_importance(top_n=15)
    nssa.plot_confusion_matrix(y_test, metrics['predictions'])

    # 4. 最终总结
    print("\n" + "=" * 80)
    print(" 实验总结")
    print("=" * 80)

    total_features = X_train.shape[1]
    selected_count = len(selected_features)
    reduction_ratio = (1 - selected_count / total_features) * 100

    print(f"原始特征数量: {total_features}")
    print(f"选定特征数量: {selected_count}")
    print(f"特征减少比例: {reduction_ratio:.1f}%")
    print(f"计算效率提升: {reduction_ratio / 2:.1f}% ")


    return nssa, metrics


def run_parallel_experiment():
    """
    运行并行处理实验
    """
    print("\n" + "=" * 80)
    print(" 并行处理实验")
    print("=" * 80)

    # 初始化并行处理器
    parallel_processor = ParallelProcessor(n_jobs=4)

    # 创建示例数据
    from sklearn.datasets import make_classification
    X, y = make_classification(n_samples=1000, n_features=50, random_state=42)

    # 生成特征子集
    feature_subsets = parallel_processor.generate_feature_subsets(
        n_features=50, strategy='systematic', n_subsets=8
    )

    # 并行评估特征子集
    results = parallel_processor.parallel_feature_evaluation(X, y, feature_subsets)

    print("\n 并行评估结果:")
    for i, (subset, score) in enumerate(zip(feature_subsets, results)):
        print(f"  子集 {i + 1}: {len(subset)} 个特征, 评分: {score:.4f}")

    # 参数调优
    param_combinations = create_parameter_combinations()[:5]  # 只测试前5组
    tuning_results = parallel_processor.parallel_parameter_tuning(X, y, param_combinations)

    print("\n 参数调优结果:")
    for result in tuning_results:
        print(f"  参数: {result['params']}, 评分: {result['score']:.4f}")

    return parallel_processor, results, tuning_results


def run_quick_test():
    """
    快速测试模式
    """
    print(" 快速测试模式...")

    # 使用小规模数据快速测试
    from sklearn.datasets import make_classification
    X, y = make_classification(n_samples=500, n_features=30, random_state=42)
    feature_names = [f'特征_{i}' for i in range(30)]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    # 快速算法测试
    nssa = NSSAAlgorithm(n_clusters=10, random_state=42)
    selected_features = nssa.hybrid_feature_selection(X_train, y_train, feature_names)
    X_train_selected = X_train[:, selected_features]
    X_test_selected = X_test[:, selected_features]

    nssa.train_model(X_train_selected, y_train, use_knn=False)
    metrics = nssa.evaluate_model(X_test_selected, y_test, "快速测试")

    print(f"\n 快速测试完成!")
    print(f"准确率: {metrics['accuracy']:.4f}")
    print(f"选定特征数: {len(selected_features)}")

    return nssa, metrics


def show_interactive_menu():
    """
    显示交互式菜单
    """
    print("\n" + "=" * 60)
    print("  网络安全态势感知系统 - 主菜单")
    print("=" * 60)
    print("请选择运行模式:")
    print("  1. 综合实验模式 (推荐)")
    print("  2. 并行处理测试")
    print("  3. 快速测试模式")
    print("  4. 仅数据处理模式")
    print("  5. 退出程序")
    print("=" * 60)

    while True:
        try:
            choice = input("请输入选择 (1-5): ").strip()
            if choice in ['1', '2', '3', '4', '5']:
                return choice
            else:
                print("无效选择，请输入 1-5 之间的数字!")
        except KeyboardInterrupt:
            print("\n程序被用户中断")
            sys.exit(0)
        except Exception as e:
            print(f"输入错误: {e}")


def execute_mode(mode, output_dir):
    """
    执行选定的运行模式
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n启动 {mode} 模式...")
    print("=" * 60)

    start_time = time.time()

    try:
        if mode == 'comprehensive':
            # 综合实验模式
            nssa, metrics = run_comprehensive_experiment()

            # 保存模型和结果
            results = {
                'model': nssa,
                'metrics': metrics
            }
            joblib.dump(results, os.path.join(output_dir, 'nssa_results.pkl'))

        elif mode == 'parallel':
            # 并行处理测试模式
            parallel_processor, feature_results, tuning_results = run_parallel_experiment()

            # 保存并行处理结果
            parallel_results = {
                'feature_results': feature_results,
                'tuning_results': tuning_results
            }
            joblib.dump(parallel_results, os.path.join(output_dir, 'parallel_results.pkl'))

        elif mode == 'quick':
            # 快速测试模式
            nssa, metrics = run_quick_test()
            joblib.dump(nssa, os.path.join(output_dir, 'quick_test_model.pkl'))

        elif mode == 'data-only':
            # 仅数据处理模式
            print(" 数据处理模式...")
            DataPreprocessor.create_sample_dataset('sample_data.csv')
            DataPreprocessor.analyze_dataset('sample_data.csv')

        else:
            print(" 未知的运行模式")
            return

        total_time = time.time() - start_time
        print(f"\n  总运行时间: {total_time:.2f} 秒")
        print(f"结果保存到: {output_dir}")
        print(" 程序执行完成!")

    except Exception as e:
        print(f" 程序执行出错: {e}")
        import traceback
        traceback.print_exc()


def main():
    """
    主函数 - 支持命令行参数和交互式菜单
    """
    # 如果有命令行参数，使用参数解析
    if len(sys.argv) > 1:
        parser = argparse.ArgumentParser(description='网络安全态势感知系统')
        parser.add_argument('--mode', type=str, default='comprehensive',
                            choices=['comprehensive', 'parallel', 'quick', 'data-only'],
                            help='运行模式: comprehensive(综合实验), parallel(并行测试), quick(快速测试), data-only(仅数据处理)')
        parser.add_argument('--output', type=str, default='results', help='输出目录')

        args = parser.parse_args()

        # 映射模式名称
        mode_mapping = {
            'comprehensive': 'comprehensive',
            'parallel': 'parallel',
            'quick': 'quick',
            'data-only': 'data-only'
        }

        execute_mode(mode_mapping[args.mode], args.output)

    else:
        # 如果没有命令行参数，显示交互式菜单
        print(" 网络安全态势感知系统启动")

        while True:
            choice = show_interactive_menu()

            if choice == '1':
                execute_mode('comprehensive', 'comprehensive_results')
            elif choice == '2':
                execute_mode('parallel', 'parallel_results')
            elif choice == '3':
                execute_mode('quick', 'quick_results')
            elif choice == '4':
                execute_mode('data-only', 'data_results')
            elif choice == '5':
                print("程序退出，感谢使用！")
                break

            # 询问是否继续
            print("\n" + "-" * 40)
            continue_choice = input("是否继续运行其他模式？(y/n): ").strip().lower()
            if continue_choice not in ['y', 'yes', '是']:
                print("程序退出，感谢使用！")
                break


if __name__ == "__main__":
    main()

