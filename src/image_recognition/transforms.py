"""影像前處理與線上資料增強（每個 epoch 隨機產生，不另外存檔）。"""

from __future__ import annotations

from torchvision import transforms as T

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class Crop:
    """先裁出管子附近的區域（原圖座標 [左, 上, 右, 下]），再縮放，細小的裂痕才不會被縮到看不見。"""

    def __init__(self, box):
        self.box = tuple(int(v) for v in box)

    def __call__(self, img):
        return img.crop(self.box)


def _crop(crop) -> list:
    return [Crop(crop)] if crop else []


def eval_transform(image_size: tuple[int, int], crop=None):
    return T.Compose([*_crop(crop), T.Resize(tuple(image_size)), T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


def train_transform(image_size: tuple[int, int], crop=None):
    h, w = image_size
    return T.Compose(
        [
            *_crop(crop),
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
