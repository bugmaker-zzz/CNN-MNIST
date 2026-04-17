# """
# 下载MNIST数据集
# """

import os
from pathlib import Path
import logging
import requests

logging.basicConfig(level=logging.INFO, format="%(message)s")

MIRROR_BASE = "https://storage.googleapis.com/cvdf-datasets/mnist/"
FILES = {
    "train-images-idx3-ubyte.gz": MIRROR_BASE + "train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz": MIRROR_BASE + "train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz": MIRROR_BASE + "t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz": MIRROR_BASE + "t10k-labels-idx1-ubyte.gz",
}

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
}

def download_minst(save_dir: str = "./mnist_dataset") -> bool:
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    success = True
    for filename, url in FILES.items():
        filepath = save_dir / filename
        if filepath.exists():
            logging.info(f"{filename} 已存在，跳过下载。")
            continue

        try:
            logging.info(f"正在下载 {filename} ...")
            response = requests.get(url, headers=HEADERS, stream=True)
            response.raise_for_status()  # 检查请求是否成功

            # 写入文件，并显示进度（通过 chunk 方式）
            total_size = int(response.headers.get('content-length', 0))
            downloaded = 0
            with open(filepath, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
                    downloaded += len(chunk)
                    # 简单进度显示
                    if total_size > 0:
                        progress = downloaded / total_size * 100
                        print(f"\r{filename}: {progress:.1f}%", end="")
            print("")  # 换行
            logging.info(f"{filename} 下载完成！")
        except Exception as e:
            logging.error(f"下载 {filename} 失败：{str(e)}")
            success = False

    return success

if __name__ == "__main__":
    download_minst()