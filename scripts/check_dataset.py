"""檢查資料集：每類張數、原圖組數、重複圖與多標籤圖。

    python scripts/check_dataset.py data/train
"""

import sys

from image_recognition.data import scan_dataset, summarize

if __name__ == "__main__":
    print(summarize(scan_dataset(sys.argv[1] if len(sys.argv) > 1 else "data/train")))
