
import argparse
import os
import sys
import yaml

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import run_pipeline


def load_config(config_path):
    """加载配置文件，支持从模型专用配置路径加载"""
    if not os.path.isabs(config_path):
        config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), config_path)

    if not os.path.exists(config_path):
        raise FileNotFoundError(f"配置文件不存在: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # 如果指定了模型专用配置路径，加载并合并
    model_config_path = config.get("model", {}).get("model_config_path", "")
    if model_config_path:
        if not os.path.isabs(model_config_path):
            model_config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), model_config_path)

        if os.path.exists(model_config_path):
            with open(model_config_path, "r", encoding="utf-8") as f:
                model_config = yaml.safe_load(f)

            # 合并配置，模型专用配置优先级更高
            if "model" in model_config:
                config["model"] = {**config.get("model", {}), **model_config["model"]}
            if "training" in model_config:
                config["training"] = {**config.get("training", {}), **model_config["training"]}
            if "data" in model_config:
                config["data"] = {**config.get("data", {}), **model_config["data"]}

            print(f"已加载模型配置: {model_config_path}")
        else:
            print(f"警告: 模型配置文件不存在: {model_config_path}")

    return config


def main():
    parser = argparse.ArgumentParser(description="PeMSD7 图神经网络交通流量预测")
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="配置文件路径",
    )
    args = parser.parse_args()

    try:
        config = load_config(args.config)
    except FileNotFoundError as e:
        print(f"错误: {e}")
        return

    try:
        model, metrics, losses = run_pipeline(config)
    except FileNotFoundError as e:
        print(f"错误: {e}")
        print("请确保数据集位于正确的路径下。")
        return


if __name__ == "__main__":
    main()
