"""
数据集下载脚本

论文使用的三个数据集:
1. DS1 (Kaggle): Brain Tumor MRI Dataset (7,023张, 4类)
   - https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset
2. DS2 (Figshare): Cheng脑肿瘤数据集 (3,064张, 3类)
   - https://figshare.com/articles/dataset/brain_tumor_dataset/1512427
3. Private: 医院私有数据（需自行准备）

使用方法:
   python download_datasets.py --auto      # 自动下载所有
   python download_datasets.py --ds1       # 仅DS1 (需Kaggle API)
   python download_datasets.py --ds2       # 仅DS2 (Figshare)
"""

import os
import sys
import argparse
import zipfile
import shutil
from pathlib import Path


def download_ds1_kaggle(target_dir):
    """
    下载 DS1 (Kaggle Brain Tumor MRI Dataset)
    需要 Kaggle API 认证 (kaggle.json)
    包含: 7,023张 MRI 图像, 4类 (glioma/meningioma/pituitary/no_tumor)
    """
    kaggle_dataset = "masoudnickparvar/brain-tumor-mri-dataset"

    # 方法1: 使用 kagglehub
    try:
        import kagglehub
        path = kagglehub.dataset_download(kaggle_dataset)
        target_dir = Path(target_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        for item in os.listdir(path):
            src = os.path.join(path, item)
            dst = os.path.join(target_dir, item)
            if os.path.isdir(src):
                shutil.copytree(src, dst, dirs_exist_ok=True)
            else:
                shutil.copy2(src, dst)
        print(f"[DS1] 下载完成: {target_dir}")
        return True
    except ImportError:
        pass
    except Exception as e:
        print(f"kagglehub 失败: {e}")

    # 方法2: 使用 opendatasets
    try:
        import opendatasets as od
        od.download(f"https://www.kaggle.com/datasets/{kaggle_dataset}", data_dir=target_dir)
        print(f"[DS1] 下载完成: {target_dir}")
        return True
    except ImportError:
        pass
    except Exception as e:
        print(f"opendatasets 失败: {e}")

    # 手动提示
    print(f"\n请手动下载 DS1:")
    print(f"  1. https://www.kaggle.com/datasets/{kaggle_dataset}")
    print(f"  2. 解压到: {target_dir}")
    print(f"  3. 目录结构: {target_dir}/Training/ 和 {target_dir}/Testing/")
    return False


def download_ds2_figshare(target_dir):
    """
    下载 DS2 (Figshare Cheng Brain Tumor Dataset)
    论文: Cheng, Jun. "brain tumor dataset." Figshare (2017)

    包含: 3,064张 T1-weighted CE-MRI, 3类
    脑膜瘤708 / 胶质瘤1426 / 垂体瘤930
    """
    figshare_url = "https://ndownloader.figshare.com/articles/1512427/versions/5"
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    try:
        import requests
        from tqdm import tqdm

        print(f"[DS2] 从 Figshare 下载...")
        r = requests.get(figshare_url, stream=True, timeout=30)
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        zip_path = target_dir / "ds2_raw.zip"

        with open(zip_path, "wb") as f:
            with tqdm(total=total, unit="B", unit_scale=True, desc="下载") as pbar:
                for chunk in r.iter_content(8192):
                    f.write(chunk)
                    pbar.update(len(chunk))

        # 解压
        extract_dir = target_dir / "raw"
        extract_dir.mkdir(exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
        print(f"[DS2] 解压完成: {extract_dir}")

        # 整理成 train/test 结构 (8:2)
        _organize_ds2(extract_dir, target_dir)
        return True

    except ImportError:
        print("需要 requests 和 tqdm")
        print("pip install requests tqdm")
        return False
    except Exception as e:
        print(f"下载失败: {e}")
        print(f"\n请手动下载: https://figshare.com/articles/dataset/brain_tumor_dataset/1512427")
        return False


def _organize_ds2(raw_dir, target_dir):
    """
    整理 DS2 为 train/test 目录结构
    论文表1: 训练2451 / 测试613 (8:2)
    """
    print("[DS2] 整理为 train/test 结构...")
    try:
        import numpy as np
        from sklearn.model_selection import train_test_split

        label_names = {1: "meningioma", 2: "glioma", 3: "pituitary"}
        images, labels = [], []

        # 尝试读取 .npy 或 .mat
        npy_files = list(raw_dir.rglob("*.npy"))
        mat_files = list(raw_dir.rglob("*.mat"))

        if npy_files:
            imgs = np.load(raw_dir / "images.npy")
            lbls = np.load(raw_dir / "labels.npy").flatten()
            images, labels = imgs, lbls
        elif mat_files:
            try:
                import h5py
                for mp in mat_files:
                    with h5py.File(mp, "r") as f:
                        cj = f["cjdata"]
                        img = np.array(cj["image"]).T
                        label = int(cj["label"][0, 0])
                        images.append(img)
                        labels.append(label)
                images = np.array(images)
                labels = np.array(labels)
            except Exception:
                # 如果是旧版 .mat
                try:
                    from scipy.io import loadmat
                    for mp in mat_files:
                        d = loadmat(mp)
                        cj = d["cjdata"]
                        img = cj[0, 0]["image"]
                        label = cj[0, 0]["label"][0, 0]
                        images.append(img)
                        labels.append(label)
                    images = np.array(images)
                    labels = np.array(labels)
                except Exception as e2:
                    print(f"无法读取 .mat: {e2}")
                    return

        if len(images) == 0:
            print("未找到图像数据")
            return

        train_idx, test_idx = train_test_split(
            np.arange(len(labels)), test_size=0.2, random_state=42, stratify=labels
        )

        import cv2
        for split_name, indices in [("train", train_idx), ("test", test_idx)]:
            for idx in indices:
                label = int(labels[idx])
                cn = label_names.get(label, f"cls{label}")
                sd = target_dir / split_name / cn
                sd.mkdir(parents=True, exist_ok=True)
                img = images[idx]
                if img.ndim == 2:
                    img = np.stack([img] * 3, axis=-1)
                img = ((img - img.min()) / (img.max() - img.min() + 1e-7) * 255).astype(np.uint8)
                cv2.imwrite(str(sd / f"img_{idx:05d}.png"), img)

        print(f"[DS2] 整理完成: 训练{train_idx.size} / 测试{test_idx.size}")

    except ImportError as e:
        print(f"需安装依赖: {e}")
    except Exception as e:
        print(f"整理失败: {e}")


def main():
    parser = argparse.ArgumentParser(description="下载脑肿瘤数据集")
    parser.add_argument("--auto", action="store_true", help="下载所有公开数据集")
    parser.add_argument("--ds1", action="store_true", help="仅下载 DS1")
    parser.add_argument("--ds2", action="store_true", help="仅下载 DS2")
    parser.add_argument("--data_dir", type=str, default=None, help="存储根目录")
    args = parser.parse_args()

    data_root = Path(args.data_dir) if args.data_dir else Path(__file__).resolve().parent / "datasets"
    data_root.mkdir(parents=True, exist_ok=True)
    print(f"数据集根目录: {data_root}\n")

    do_all = args.auto or not (args.ds1 or args.ds2)

    if args.ds1 or do_all:
        download_ds1_kaggle(data_root / "DS1")

    if args.ds2 or do_all:
        download_ds2_figshare(data_root / "DS2")

    if do_all:
        print("\n注意: 私人数据集请自行放入:", data_root / "private")
        print("  结构: private/train/{glioma,DLBCL,metastatic}/")
        print("        private/test/{glioma,DLBCL,metastatic}/")

    print("\n下载完成! 训练命令:")
    print("  python train.py --dataset DS1")
    print("  python train.py --dataset DS2")


if __name__ == "__main__":
    main()
