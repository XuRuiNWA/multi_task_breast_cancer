from __future__ import print_function, division

import random
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision.transforms.functional import rotate, hflip, vflip

from src.utils.images import min_max_scaler
from src.utils.custom_transforms import apply_SOBEL_filter


class BUSI(Dataset):
    """BUSI (Breast UltraSound Image) dataset."""

    def __init__(
            self,
            mapping_file: pd.DataFrame,
            transforms=None,
            augmentations=None,
            normalization=None,
            semantic_segmentation=False,
            use_s2s2=False,
            synthetic_dir=None
    ):
        super(BUSI, self).__init__()

        if augmentations is None:
            augmentations = {}

        self.mapping_file = mapping_file
        self.transforms = transforms
        self.semantic_segmentation = semantic_segmentation
        self.use_s2s2 = use_s2s2 and not semantic_segmentation
        self.transforms_applied = {}
        self.augmentations = True if sum([v for k, v in augmentations.items()]) else False
        if augmentations:
            self.CLAHE = augmentations.get("CLAHE", False)
            self.SOBEL = augmentations.get("SOBEL", False)
            self.brightness_brighter = augmentations.get("brightness_brighter", False)
            self.brightness_darker = augmentations.get("brightness_darker", False)
            self.contrast_high = augmentations.get("contrast_high", False)
            self.contrast_low = augmentations.get("contrast_low", False)

        self.normalization = normalization
        self.synthetic_pool = self._build_synthetic_pool(synthetic_dir) if self.use_s2s2 else {}

        self.data = []
        for _, row in self.mapping_file.iterrows():
            image = cv2.imread(row['img_path'], 0)
            if semantic_segmentation:
                mask = cv2.imread(row['mask_path'], 1).transpose((2, 0, 1))
            else:
                mask = cv2.imread(row['mask_path'], 0)
                mask[mask == 255] = 1

            patient_id = row['id']
            class_ = row['class']
            image_stem = Path(row['img_path']).stem
            dim1 = row['dim1']
            dim2 = row['dim2']
            tumor_pixels = row['tumor_pixels']
            if self.semantic_segmentation:
                if class_ == 'benign':
                    label = torch.ones(1)
                elif class_ == 'normal':
                    label = torch.zeros(1)
                elif class_ == 'malignant':
                    label = 2 * torch.ones(1)
                else:
                    raise Exception(f"\n\t-> Unknown class: {row['class']}")
            else:
                if class_ == 'malignant':
                    label = torch.ones(1)
                elif class_ == 'benign':
                    label = torch.zeros(1)
                elif class_ == 'normal':
                    label = 2 * torch.ones(1)
                else:
                    raise Exception(f"\n\t-> Unknown class: {row['class']}")

            self.data.append({
                'patient_id': patient_id,
                'label': label,
                'class_': class_,
                'image_stem': image_stem,
                'image': image,
                'mask': mask,
                'dim1': dim1,
                'dim2': dim2,
                'tumor_pixels': tumor_pixels,
                'synthetic_paths': self.synthetic_pool.get(image_stem, [])
            })

    def __len__(self):
        return len(self.data)

    @staticmethod
    def _build_synthetic_pool(synthetic_dir):
        synthetic_dir = Path(synthetic_dir) if synthetic_dir is not None else None
        if synthetic_dir is None or not synthetic_dir.exists():
            return {}

        synthetic_pool = {}
        pattern = re.compile(r"^(?P<stem>.+)_(?P<variant>\d+)$")
        for synthetic_path in synthetic_dir.iterdir():
            if not synthetic_path.is_file():
                continue
            if synthetic_path.suffix.lower() not in {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}:
                continue
            match = pattern.match(synthetic_path.stem)
            if match is None:
                continue
            sample_stem = match.group('stem')
            synthetic_pool.setdefault(sample_stem, []).append(str(synthetic_path))

        for paths in synthetic_pool.values():
            paths.sort()

        return synthetic_pool

    def _build_augmented_channels(self, image_array):
        base_channel = torch.unsqueeze(torch.as_tensor(image_array, dtype=torch.float32), 0)
        if self.normalization is not None:
            base_channel = min_max_scaler(base_channel)

        channels = [base_channel]
        if self.augmentations and not self.semantic_segmentation:
            if self.CLAHE:
                clahe = cv2.createCLAHE(clipLimit=5, tileGridSize=(4, 4))
                channels.append(torch.unsqueeze(torch.as_tensor(clahe.apply(image_array), dtype=torch.float32), 0))

            if self.SOBEL:
                channels.append(torch.unsqueeze(torch.as_tensor(apply_SOBEL_filter(image_array), dtype=torch.float32), 0))

            if self.brightness_brighter:
                brightness_matrix = np.ones(image_array.shape, dtype='uint8') * 80
                img_brighter = cv2.add(image_array, brightness_matrix)
                channels.append(torch.unsqueeze(torch.as_tensor(img_brighter, dtype=torch.float32), 0))
            if self.brightness_darker:
                brightness_matrix = np.ones(image_array.shape, dtype='uint8') * 80
                img_darker = cv2.subtract(image_array, brightness_matrix)
                channels.append(torch.unsqueeze(torch.as_tensor(img_darker, dtype=torch.float32), 0))

            if self.contrast_low:
                matrix1 = np.ones(image_array.shape) * .02
                img_low_contrast = np.uint8(cv2.multiply(np.float64(image_array), matrix1))
                channels.append(torch.unsqueeze(torch.as_tensor(img_low_contrast, dtype=torch.float32), 0))
            if self.contrast_high:
                matrix2 = np.ones(image_array.shape) * 1.5
                img_high_contrast = np.uint8(np.clip(cv2.multiply(np.float64(image_array), matrix2), 0, 255))
                channels.append(torch.unsqueeze(torch.as_tensor(img_high_contrast, dtype=torch.float32), 0))

        return torch.cat(channels, dim=0)

    @staticmethod
    def _split_transformed_channels(joined, counts):
        split_tensors = []
        start = 0
        for count in counts:
            split_tensors.append(joined[start:start + count, :, :])
            start += count
        return split_tensors

    def __getitem__(self, idx):
        patient_info = self.data[idx]

        image = self._build_augmented_channels(patient_info['image'])
        mask = torch.as_tensor(patient_info['mask'], dtype=torch.float32)
        if not self.semantic_segmentation:
            mask = torch.unsqueeze(mask, 0)

        synthetic_image = None
        has_synthetic = False
        if self.use_s2s2:
            synthetic_paths = patient_info.get('synthetic_paths', [])
            if synthetic_paths:
                synthetic_image_array = cv2.imread(random.choice(synthetic_paths), 0)
                if synthetic_image_array is not None:
                    synthetic_image = self._build_augmented_channels(synthetic_image_array)
                    has_synthetic = True

        if self.transforms is not None:
            joined_tensors = [mask, image]
            channel_counts = [mask.shape[0], image.shape[0]]
            if synthetic_image is not None:
                joined_tensors.append(synthetic_image)
                channel_counts.append(synthetic_image.shape[0])

            joined = self.transforms(torch.cat(joined_tensors, dim=0))
            split_tensors = self._split_transformed_channels(joined, channel_counts)
            mask, image = split_tensors[0], split_tensors[1]
            if synthetic_image is not None:
                synthetic_image = split_tensors[2]

            if not self.semantic_segmentation:
                mask = torch.unsqueeze(mask[0, :, :], 0)

        sample = {
            'patient_id': patient_info['patient_id'],
            'label': patient_info['label'],
            'class': patient_info['class_'],
            'image': image,
            'mask': mask,
            'dim1': patient_info['dim1'],
            'dim2': patient_info['dim2'],
            'tumor_pixels': patient_info['tumor_pixels'],
        }
        if self.use_s2s2:
            sample['synthetic_image'] = synthetic_image if synthetic_image is not None else image.clone()
            sample['has_synthetic'] = torch.tensor(float(has_synthetic), dtype=torch.float32)

        return sample


def testing_apply_transformations(image, transforms_sequential):

    transforms_applied = {'horizontal_flip': False, 'vertical_flip': False, 'rotation': 0}

    if random.random() < transforms_sequential.get('horizontal_flip') != .0:
        transforms_applied['horizontal_flip'] = True
        image = hflip(image)

    if random.random() < transforms_sequential.get('vertical_flip') != .0:
        transforms_applied['vertical_flip'] = True
        image = vflip(image)

    if random.random() < transforms_sequential.get('rotation'):
        angle = int(np.random.choice(range(0, 360)))
        transforms_applied['rotation'] = angle
        image = rotate(image, angle)

    return image, transforms_applied
