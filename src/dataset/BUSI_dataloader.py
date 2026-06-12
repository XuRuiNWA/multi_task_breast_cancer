import logging
import warnings
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from torch.utils.data import DataLoader

from src.dataset.BUSI_dataset import BUSI

warnings.filterwarnings("ignore")
desired_width = 320
pd.set_option('display.width', desired_width)
pd.set_option('display.max_columns', 10)


def BUSI_dataloader(seed, batch_size, transforms, remove_outliers=False, augmentations=None, normalization=None,
                    train_size=0.8, classes=None, path_images="./Datasets/Dataset_BUSI_with_GT_postprocessed_128/",
                    oversampling=True, semantic_segmentation=False, use_s2s2=False, synthetic_dir=None):

    if classes is None:
        classes = ['benign', 'malignant']

    path_images = Path(path_images).resolve()
    assert path_images.exists(), f"Path '{path_images}' it doesn't exist"
    logging.info(f"Images are contained in the following path: {path_images}")

    mapping = pd.read_csv(f"{path_images}/mapping.csv")

    if use_s2s2:
        synthetic_dir = Path(synthetic_dir).resolve() if synthetic_dir is not None else path_images / 'vis'
        assert synthetic_dir.exists(), f"Synthetic directory '{synthetic_dir}' it doesn't exist"
        logging.info(f"Synthetic images are contained in the following path: {synthetic_dir}")

    mapping = mapping[mapping['class'].isin(classes)]

    train_mapping, val_mapping_ = train_test_split(mapping, train_size=train_size, random_state=int(seed), shuffle=True,
                                                   stratify=mapping['class'])
    val_mapping, test_mapping = train_test_split(val_mapping_, test_size=0.5, random_state=int(seed), shuffle=True,
                                                 stratify=val_mapping_['class'])

    if remove_outliers:
        train_mapping = filter_anomalous_cases(train_mapping)
        val_mapping = filter_anomalous_cases(val_mapping)
        test_mapping = filter_anomalous_cases(test_mapping)

    if oversampling:
        train_mapping_malignant = train_mapping[train_mapping['class'] == 'malignant']
        train_mapping = pd.concat([train_mapping, train_mapping_malignant])

    logging.info(train_mapping)
    logging.info(val_mapping)
    logging.info(test_mapping)

    train_dataset = BUSI(mapping_file=train_mapping, transforms=transforms, augmentations=augmentations,
                         normalization=normalization, semantic_segmentation=semantic_segmentation,
                         use_s2s2=use_s2s2, synthetic_dir=synthetic_dir)
    val_dataset = BUSI(mapping_file=val_mapping, transforms=None, augmentations=augmentations,
                       normalization=normalization, semantic_segmentation=semantic_segmentation)
    test_dataset = BUSI(mapping_file=test_mapping, transforms=None, augmentations=augmentations,
                        normalization=normalization, semantic_segmentation=semantic_segmentation)

    logging.info(f"Size of train dataset: {train_dataset.__len__()}")
    logging.info(f"Shape of images used for training: {train_dataset.__getitem__(0)['image'].shape}")
    logging.info(f"Size of validation dataset: {val_dataset.__len__()}")
    logging.info(f"Shape of images used for validating: {val_dataset.__getitem__(0)['image'].shape}")
    logging.info(f"Size of test dataset: {test_dataset.__len__()}")
    logging.info(f"Shape of images used for testing: {test_dataset.__getitem__(0)['image'].shape}")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=False, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=True, drop_last=False, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=1, drop_last=False, num_workers=4, pin_memory=True)

    return train_loader, val_loader, test_loader


def BUSI_dataloader_CV(seed, batch_size, transforms, remove_outliers=False, augmentations=None, normalization=None,
                       train_size=0.8, classes=None, n_folds=5, oversampling=True, use_duplicated_to_train=False,
                       path_images="./Datasets/Dataset_BUSI_with_GT_postprocessed_128/", semantic_segmentation=False,
                       use_s2s2=False, synthetic_dir=None):

    if classes is None:
        classes = ['benign', 'malignant']

    path_images = Path(path_images).resolve()
    assert path_images.exists(), f"Path '{path_images}' it doesn't exist"
    logging.info(f"Images are contained in the following path: {path_images}")

    mapping = pd.read_csv(f"{path_images}/mapping.csv")

    if use_s2s2:
        synthetic_dir = Path(synthetic_dir).resolve() if synthetic_dir is not None else path_images / 'vis'
        assert synthetic_dir.exists(), f"Synthetic directory '{synthetic_dir}' it doesn't exist"
        logging.info(f"Synthetic images are contained in the following path: {synthetic_dir}")

    if use_duplicated_to_train:
        mapping = filter_incongruent_cases(mapping)
        mapping, mapping_out_complementary = filter_train_cases(mapping)

    mapping = mapping[mapping['class'].isin(classes)]

    fold_trainset, fold_valset, fold_testset = [], [], []
    kfold = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=int(seed))
    for n, (train_ix, test_ix) in enumerate(kfold.split(mapping, mapping['class'])):
        train_val_mapping, test_mapping = mapping.iloc[train_ix], mapping.iloc[test_ix]
        test_mapping['fold'] = [n] * len(test_mapping)

        train_mapping, val_mapping = train_test_split(train_val_mapping, train_size=train_size, random_state=int(seed),
                                                      shuffle=True, stratify=train_val_mapping['class'])

        if remove_outliers:
            train_mapping = filter_anomalous_cases(train_mapping)
            val_mapping = filter_anomalous_cases(val_mapping)
            test_mapping = filter_anomalous_cases(test_mapping)

        if use_duplicated_to_train:
            logging.info(f"DD: {train_mapping.shape} {mapping_out_complementary.shape}")
            train_mapping = pd.concat([train_mapping, mapping_out_complementary])

        if oversampling:
            train_mapping = deterministic_oversampling(train_mapping)

        if n == 0:
            logging.info(f"\nClass distribution for train set:"
                         f"\n{train_mapping['class'].value_counts(normalize=True).reset_index()}")
            logging.info(f"\nClass distribution for validation set:"
                         f"\n{val_mapping['class'].value_counts(normalize=True).reset_index()}")
            logging.info(f"\nClass distribution for test set:"
                         f"\n{test_mapping['class'].value_counts(normalize=True).reset_index()}")
            logging.info(f"Train size: {train_mapping.shape}")
            logging.info(f"Validation size: {val_mapping.shape}")
            logging.info(f"Test size: {test_mapping.shape}")

        fold_trainset.append(BUSI(mapping_file=train_mapping, transforms=transforms, augmentations=augmentations,
                                  normalization=normalization, semantic_segmentation=semantic_segmentation,
                                  use_s2s2=use_s2s2, synthetic_dir=synthetic_dir))
        fold_valset.append(BUSI(mapping_file=val_mapping, transforms=None, augmentations=augmentations,
                                normalization=normalization, semantic_segmentation=semantic_segmentation))
        fold_testset.append(BUSI(mapping_file=test_mapping, transforms=None, augmentations=augmentations,
                                 normalization=normalization, semantic_segmentation=semantic_segmentation))

    train_loader = [DataLoader(fold, batch_size=batch_size, shuffle=True) for fold in fold_trainset]
    val_loader = [DataLoader(fold, batch_size=batch_size, shuffle=True) for fold in fold_valset]
    test_loader = [DataLoader(fold, batch_size=1) for fold in fold_testset]

    return train_loader, val_loader, test_loader


def BUSI_dataloader_CV_prod(seed, batch_size, transforms, remove_outliers=False, augmentations=None, normalization=None,
                            train_size=0.8, classes=None, n_folds=5, oversampling=True, use_duplicated_to_train=False,
                            path_images="./Datasets/Dataset_BUSI_with_GT_postprocessed_128/", semantic_segmentation=False,
                            use_s2s2=False, synthetic_dir=None):

    if classes is None:
        classes = ['benign', 'malignant']

    path_images = Path(path_images).resolve()
    assert path_images.exists(), f"Path '{path_images}' it doesn't exist"
    logging.info(f"Images are contained in the following path: {path_images}")

    mapping = pd.read_csv(f"{path_images}/mapping.csv")

    if use_s2s2:
        synthetic_dir = Path(synthetic_dir).resolve() if synthetic_dir is not None else path_images / 'vis'
        assert synthetic_dir.exists(), f"Synthetic directory '{synthetic_dir}' it doesn't exist"
        logging.info(f"Synthetic images are contained in the following path: {synthetic_dir}")

    if use_duplicated_to_train:
        mapping = filter_incongruent_cases(mapping)
        mapping, mapping_out_complementary = filter_train_cases(mapping)

    mapping = mapping[mapping['class'].isin(classes)]

    fold_trainset, fold_testset = [], []
    kfold = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=int(seed))
    for n, (train_ix, test_ix) in enumerate(kfold.split(mapping, mapping['class'])):
        train_val_mapping, test_mapping = mapping.iloc[train_ix], mapping.iloc[test_ix]
        test_mapping['fold'] = [n] * len(test_mapping)

        train_mapping, val_mapping = train_test_split(train_val_mapping, train_size=train_size, random_state=int(seed),
                                                      shuffle=True, stratify=train_val_mapping['class'])

        if remove_outliers:
            train_mapping = filter_anomalous_cases(train_mapping)
            val_mapping = filter_anomalous_cases(val_mapping)
            test_mapping = filter_anomalous_cases(test_mapping)

        if use_duplicated_to_train:
            train_mapping = pd.concat([train_mapping, mapping_out_complementary])

        if oversampling:
            train_mapping = deterministic_oversampling(train_mapping)

        train_mapping = pd.concat([train_mapping, val_mapping])
        if n == 0:
            logging.info(f"\nClass distribution for train set:"
                         f"\n{train_mapping['class'].value_counts(normalize=True).reset_index()}")
            logging.info(f"\nClass distribution for test set:"
                         f"\n{test_mapping['class'].value_counts(normalize=True).reset_index()}")
            logging.info(f"Train size: {train_mapping.shape}")
            logging.info(f"Test size: {test_mapping.shape}")

        fold_trainset.append(BUSI(mapping_file=train_mapping, transforms=transforms, augmentations=augmentations,
                                  normalization=normalization, semantic_segmentation=semantic_segmentation,
                                  use_s2s2=use_s2s2, synthetic_dir=synthetic_dir))
        fold_testset.append(BUSI(mapping_file=test_mapping, transforms=None, augmentations=augmentations,
                                 normalization=normalization, semantic_segmentation=semantic_segmentation))

    train_loader = [DataLoader(fold, batch_size=batch_size, shuffle=True) for fold in fold_trainset]
    test_loader = [DataLoader(fold, batch_size=1) for fold in fold_testset]

    return train_loader, test_loader


def UCLM_dataloader(batch_size, path_images, augmentations=None, normalization=None, classes=None):

    if classes is None:
        classes = ['benign', 'malignant']

    path_images = Path(path_images).resolve()
    assert path_images.exists(), f"Path '{path_images}' it doesn't exist"
    logging.info(f"Images are contained in the following path: {path_images}")

    mapping = pd.read_csv(f"{path_images}/mapping.csv")
    mapping = mapping[mapping['class'].isin(classes)]

    logging.info(f"\nClass distribution dataset: {mapping['class'].value_counts(normalize=True).reset_index()}")
    logging.info(f"Train size: {mapping.shape}")

    dataset = BUSI(mapping_file=mapping, transforms=None, augmentations=augmentations, normalization=normalization,
                   semantic_segmentation=None)

    return DataLoader(dataset, batch_size=batch_size, shuffle=True)


def filter_anomalous_cases(mapping):
    logging.info("Filtering anomalous cases")
    anomalous_cases = {
        'benign': [435, 433, 42, 131, 437, 269, 333, 399, 403, 406, 85, 164, 61, 94, 108, 114, 116, 119, 122, 201, 302,
                   394, 402, 199, 248, 242, 288, 236, 247, 233, 299, 4, 321, 25, 153],
        'malignant': [145, 51, 77, 78, 93, 94, 52, 106, 107, 18, 116],
        'normal': [34, 1]
    }

    for cls, ids in anomalous_cases.items():
        mapping = mapping[~((mapping['class'] == cls) & (mapping['id'].isin(ids)))]

    return mapping


def filter_incongruent_cases(mapping):
    return mapping


def filter_train_cases(mapping):
    return mapping, pd.DataFrame(columns=mapping.columns)


def deterministic_oversampling(train_mapping):
    malignant = train_mapping[train_mapping['class'] == 'malignant']
    benign = train_mapping[train_mapping['class'] == 'benign']
    normal = train_mapping[train_mapping['class'] == 'normal']

    max_size = max(len(malignant), len(benign), len(normal) if len(normal) else 0)
    frames = []
    for frame in [benign, malignant, normal]:
        if len(frame) == 0:
            continue
        repeats = max_size // len(frame)
        remainder = max_size % len(frame)
        oversampled = pd.concat([frame] * repeats + [frame.iloc[:remainder]])
        frames.append(oversampled)

    if not frames:
        return train_mapping

    return pd.concat(frames).sample(frac=1.0, random_state=42).reset_index(drop=True)


def load_datasets(config_training, config_data, transforms, mode='CV'):
    s2s2_config = config_data.get('s2s2', {})
    use_s2s2 = bool(s2s2_config.get('enabled', False))
    synthetic_dir = s2s2_config.get('synthetic_dir')

    if mode == 'CV':
        train_loaders, val_loaders, test_loaders = BUSI_dataloader_CV(seed=config_training['seed'],
                                                                      batch_size=config_data['batch_size'],
                                                                      transforms=transforms,
                                                                      remove_outliers=config_data['remove_outliers'],
                                                                      train_size=config_data['train_size'],
                                                                      n_folds=config_training['CV'],
                                                                      augmentations=config_data['augmentation'],
                                                                      normalization=None,
                                                                      classes=config_data['classes'],
                                                                      oversampling=config_data['oversampling'],
                                                                      use_duplicated_to_train=config_data['use_duplicated_to_train'],
                                                                      path_images=config_data['input_img'],
                                                                      use_s2s2=use_s2s2,
                                                                      synthetic_dir=synthetic_dir)
        return train_loaders, val_loaders, test_loaders
    if mode == 'CV_PROD':
        train_loaders, test_loaders = BUSI_dataloader_CV_prod(seed=config_training['seed'],
                                                              batch_size=config_data['batch_size'],
                                                              transforms=transforms,
                                                              remove_outliers=config_data['remove_outliers'],
                                                              train_size=config_data['train_size'],
                                                              n_folds=config_training['CV'],
                                                              augmentations=config_data['augmentation'],
                                                              normalization=None,
                                                              classes=config_data['classes'],
                                                              oversampling=config_data['oversampling'],
                                                              path_images=config_data['input_img'],
                                                              use_s2s2=use_s2s2,
                                                              synthetic_dir=synthetic_dir)
        return train_loaders, test_loaders
    if mode == 'UCLM':
        dataloader = UCLM_dataloader(batch_size=1,
                                     path_images="/home/carlos/Documentos/proyectos/breast_cancer/Datasets/BUS_UCLM_postprocessed_128",
                                     augmentations=config_data['augmentation'],
                                     normalization=None,
                                     classes=config_data['classes'])
        return dataloader
