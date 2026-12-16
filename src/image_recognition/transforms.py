"""影像前處理與線上資料增強（每個 epoch 隨機產生，不另外存檔）。"""

from __future__ import annotations

from torchvision import transforms as T

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def eval_transform(image_size: tuple[int, int]):
    return T.Compose([T.Resize(tuple(image_size)), T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


def train_transform(image_size: tuple[int, int]):
    h, w = image_size
    return T.Compose(
        [
            # 輕微平移／縮放：不能裁太多，不然瓶蓋、液面這些關鍵區域會被裁掉
            T.RandomResizedCrop((h, w), scale=(0.85, 1.0), ratio=(w / h * 0.95, w / h * 1.05)),
            T.RandomRotation(5),
            T.RandomHorizontalFlip(),
            # 不做上下翻轉：水量異常是看液面高度，上下翻轉會改變語意
            T.ColorJitter(brightness=0.3, contrast=0.3),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
