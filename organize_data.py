"""
整理数据集的脚本
将 D:\论文2\data\ 下的数据整理到 D:\论文2\datasets\ 供训练使用
"""

import os
import shutil
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split


def organize_figshare():
    """整理 DS2 (Figshare) 数据: 按 8:2 分为 train/test"""
    src_dir = Path("D:/论文2/data/figshare")
    dst_dir = Path("D:/论文2/datasets/DS2")

    prefix_map = {"G": "glioma", "M": "meningioma", "P": "pituitary"}

    for prefix, class_name in prefix_map.items():
        # 找到该类别所有文件
        files = sorted(src_dir.glob(f"{prefix}_*.jpg"))
        if not files:
            files = sorted(src_dir.glob(f"{prefix}_*.jpeg"))
        if not files:
            files = sorted(src_dir.glob(f"{prefix}_*.png"))

        print(f"{class_name}: {len(files)} 张")

        if len(files) == 0:
            continue

        # 8:2 划分
        train_files, test_files = train_test_split(
            files, test_size=0.2, random_state=42
        )

        # 复制到目标目录
        for split_name, split_files in [("train", train_files), ("test", test_files)]:
            out_dir = dst_dir / split_name / class_name
            out_dir.mkdir(parents=True, exist_ok=True)
            for f in split_files:
                shutil.copy2(str(f), str(out_dir / f.name))

        print(f"  -> train: {len(train_files)}, test: {len(test_files)}")


def organize_kaggle():
    """整理 DS1 (Kaggle) 数据"""
    src_dir = Path("D:/论文2/data/kaggle")
    dst_dir = Path("D:/论文2/datasets/DS1")

    if not src_dir.exists():
        print("Kaggle 数据目录不存在，跳过")
        return

    # Kaggle 数据通常在 Training/ Testing/ 或 train/ test/ 目录下
    for split in ["train", "test", "Training", "Testing"]:
        split_dir = src_dir / split
        if split_dir.exists():
            print(f"发现目录: {split_dir}")
            for class_dir in split_dir.iterdir():
                if class_dir.is_dir():
                    out_dir = dst_dir / split.lower() / class_dir.name
                    out_dir.mkdir(parents=True, exist_ok=True)
                    for f in class_dir.iterdir():
                        if f.is_file():
                            shutil.copy2(str(f), str(out_dir / f.name))

                    cnt = len(list(out_dir.glob("*")))
                    print(f"  {split.lower()}/{class_dir.name}: {cnt} 张")


if __name__ == "__main__":
    print("=" * 50)
    print("整理 DS2 (Figshare) 数据集...")
    print("=" * 50)
    organize_figshare()

    print("\n" + "=" * 50)
    print("整理 DS1 (Kaggle) 数据集...")
    print("=" * 50)
    organize_kaggle()

    print("\n" + "=" * 50)
    print("完成！")
    print("查看目录结构:")
    os.system("find D:/论文2/datasets -maxdepth 3 -type d")
    print("=" * 50)
