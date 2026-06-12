import logging
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torchvision import transforms

from src.dataset.BUSI_dataloader import load_datasets
from src.utils.criterions import apply_criterion_binary_segmentation
from src.utils.criterions import feature_consistency_loss
from src.utils.experiment_init import device_setup
from src.utils.experiment_init import load_segmentation_experiment_artefacts
from src.utils.metrics import dice_score_from_tensor
from src.utils.miscellany import init_log
from src.utils.miscellany import load_config_file
from src.utils.miscellany import save_segmentation_results
from src.utils.miscellany import seed_everything
from src.utils.miscellany import write_metrics_file
from src.utils.models import extract_feature_maps
from src.utils.models import get_last_segmentation_prediction
from src.utils.models import inference_binary_segmentation
from src.utils.visualization import plot_evolution


def _forward_segmentation_model(inputs, with_features=False):
    if with_features:
        return model(inputs, return_features=True)
    return model(inputs)


def _dice_from_model_output(masks, outputs):
    logits = get_last_segmentation_prediction(outputs)
    predictions = torch.sigmoid(logits) > .5
    return dice_score_from_tensor(masks, predictions)


def train_one_epoch():
    training_loss = 0.0
    running_dice = 0.0

    for data in training_loader:
        inputs = data['image'].to(dev)
        masks = data['mask'].to(dev)

        optimizer.zero_grad(set_to_none=True)

        outputs = _forward_segmentation_model(inputs, with_features=s2s2_enabled)
        batch_loss = apply_criterion_binary_segmentation(
            criterion=criterion,
            ground_truth=masks,
            segmentation=outputs,
            inversely_weighted=config_loss['inversely_weighted'],
        )

        if s2s2_enabled:
            available_pairs = data['has_synthetic'].to(dev).view(-1) > 0.5
            if torch.any(available_pairs):
                synthetic_images = data['synthetic_image'].to(dev)
                synthetic_inputs = synthetic_images[available_pairs]
                synthetic_masks = masks[available_pairs]
                synthetic_outputs = _forward_segmentation_model(synthetic_inputs, with_features=True)

                synthetic_loss = apply_criterion_binary_segmentation(
                    criterion=criterion,
                    ground_truth=synthetic_masks,
                    segmentation=synthetic_outputs,
                    inversely_weighted=config_loss['inversely_weighted'],
                )
                batch_loss = batch_loss + s2s2_synthetic_weight * synthetic_loss

                encoder_features_real, decoder_features_real = extract_feature_maps(outputs)
                encoder_features_syn, decoder_features_syn = extract_feature_maps(synthetic_outputs)

                if s2s2_encoder_weight > 0:
                    encoder_loss = feature_consistency_loss(
                        encoder_features_real[available_pairs],
                        encoder_features_syn,
                    )
                    batch_loss = batch_loss + s2s2_encoder_weight * encoder_loss

                if s2s2_decoder_weight > 0:
                    decoder_loss = feature_consistency_loss(
                        decoder_features_real[available_pairs],
                        decoder_features_syn,
                    )
                    batch_loss = batch_loss + s2s2_decoder_weight * decoder_loss

        training_loss += batch_loss.item()
        batch_loss.backward()
        optimizer.step()
        running_dice += _dice_from_model_output(masks, outputs)

    return training_loss / len(training_loader), running_dice / len(training_loader)


@torch.no_grad()
def validate_one_epoch():
    validation_loss = 0.0
    validation_dice = 0.0
    for validation_data in validation_loader:
        validation_images = validation_data['image'].to(dev)
        validation_masks = validation_data['mask'].to(dev)
        validation_outputs = model(validation_images)

        batch_validation_loss = apply_criterion_binary_segmentation(
            criterion=criterion,
            ground_truth=validation_masks,
            segmentation=validation_outputs,
            inversely_weighted=config_loss['inversely_weighted'],
        )
        validation_loss += batch_validation_loss.item()
        validation_dice += _dice_from_model_output(validation_masks, validation_outputs)

    return validation_loss / len(validation_loader), validation_dice / len(validation_loader)


init_time = time.perf_counter()
timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

config_model, config_opt, config_loss, config_training, config_data = load_config_file(path='./src/config.yaml')
if config_training['CV'] < 2:
    sys.exit('This code is prepared for receiving a CV greater than 1')

s2s2_data_config = config_data.get('s2s2', {})
s2s2_training_config = config_training.get('s2s2', {})
s2s2_enabled = bool(s2s2_data_config.get('enabled', False))
s2s2_synthetic_weight = float(s2s2_training_config.get('synthetic_weight', 0.5))
s2s2_encoder_weight = float(s2s2_training_config.get('encoder_weight', 0.1))
s2s2_decoder_weight = float(s2s2_training_config.get('decoder_weight', 0.0))

seed_everything(config_training['seed'], cuda_benchmark=config_training['cuda_benchmark'])
dev = device_setup()

run_suffix = '_s2s2' if s2s2_enabled else ''
run_path = (
    f"runs/{timestamp}_{config_model['architecture']}_{config_model['width']}{run_suffix}_batch_"
    f"{config_data['batch_size']}_{'_'.join(config_data['classes'])}"
)
Path(run_path).mkdir(parents=True, exist_ok=True)
init_log(log_name=f'./{run_path}/execution.log')
shutil.copyfile('./src/config.yaml', f'./{run_path}/config.yaml')

n_augments = sum([v for _, v in config_data['augmentation'].items()])
transforms = torch.nn.Sequential(
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5),
    transforms.RandomRotation(degrees=np.random.choice(range(0, 360))),
)
train_loaders, val_loaders, test_loaders = load_datasets(config_training, config_data, transforms, mode='CV')

for n, (training_loader, validation_loader, test_loader) in enumerate(zip(train_loaders, val_loaders, test_loaders)):
    logging.info(f"\n\n *********************  FOLD {n}  ********************* \n\n")
    logging.info(f"\n\n ###############  TRAINING PHASE  ###############  \n\n")

    fold_time = time.perf_counter()
    Path(f'{run_path}/fold_{n}/segs/').mkdir(parents=True, exist_ok=True)
    Path(f'{run_path}/fold_{n}/features_map/').mkdir(parents=True, exist_ok=True)
    Path(f'{run_path}/fold_{n}/plots/').mkdir(parents=True, exist_ok=True)

    model, optimizer, criterion, scheduler = load_segmentation_experiment_artefacts(
        config_model, config_opt, config_loss, n_augments, run_path
    )
    model = model.to(dev)

    if s2s2_enabled and not getattr(model, 'supports_s2s2', False):
        sys.exit(
            f"S2S2 prototype currently supports segmentation models with feature export only. "
            f"Current architecture '{config_model['architecture']}' is unsupported."
        )

    write_metrics_file(
        path_file=f'{run_path}/fold_{n}/metrics.csv',
        text_to_write='epoch,LR,Train,Validation,Test,Train_loss,Val_loss'
    )

    best_validation_loss = 1_000_000.0
    patience = 0
    for epoch in range(config_training['epochs']):
        start_epoch_time = time.perf_counter()
        model.train(True)
        avg_train_loss, avg_dice = train_one_epoch()

        model.train(False)
        with torch.no_grad():
            avg_validation_loss, avg_validation_dice = validate_one_epoch()

        if config_opt['scheduler'] == 'cosine':
            scheduler.step()
        else:
            scheduler.step(avg_validation_loss)

        if avg_validation_loss < best_validation_loss:
            patience = 0
            best_validation_loss = avg_validation_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler': 'scheduler',
                'val_loss': best_validation_loss
            }, f'{run_path}/fold_{n}/model_{timestamp}_fold_{n}.tar')
        else:
            patience += 1

        end_epoch_time = time.perf_counter()
        test_results = inference_binary_segmentation(
            model=model,
            test_loader=test_loader,
            path=f'{run_path}/fold_{n}/',
            device=dev,
        )
        logging.info(
            f'EPOCH {epoch} --> '
            f'|| Training loss {avg_train_loss:.4f} '
            f'|| Validation loss {avg_validation_loss:.4f} '
            f'|| Training DICE {avg_dice:.4f} '
            f'|| Validation DICE  {avg_validation_dice:.4f} '
            f'|| Patience: {patience} '
            f'|| Epoch time: {end_epoch_time - start_epoch_time:.4f} '
            f'|| LR: {optimizer.param_groups[0]["lr"]:.8f}'
        )

        write_metrics_file(
            path_file=f'{run_path}/fold_{n}/metrics.csv',
            text_to_write=(
                f'{epoch},{optimizer.param_groups[0]["lr"]:.8f},'
                f'{avg_dice:.4f}, {avg_validation_dice:.4f},{test_results["DICE"].mean():.4f},'
                f'{avg_train_loss:.4f},{avg_validation_loss:.4f}'
            ),
            close=True,
        )

        if patience > config_training['max_patience']:
            logging.info(f"\nValidation loss did not improve over the last {patience} epochs. Stopping training")
            break

    metrics = pd.read_csv(f'{run_path}/fold_{n}/metrics.csv')
    plot_evolution(metrics, columns=['Train', 'Validation', 'Test'],
                   path=f'{run_path}/fold_{n}/plots/metrics_evolution.png',
                   title='DICE coefficient', ylabel='DICE')
    plot_evolution(metrics, columns=['Train_loss', 'Val_loss'],
                   path=f'{run_path}/fold_{n}/plots/loss_evolution.png',
                   title='DICE loss function', ylabel='Loss DICE')

    logging.info(f"\n\n ###############  TESTING PHASE  ###############  \n\n")
    test_results = inference_binary_segmentation(model=model, test_loader=test_loader, path=f'{run_path}/fold_{n}/',
                                                 device=dev)
    logging.info(test_results.mean())

    end_time = time.perf_counter()
    logging.info(f'Total time for fold {n}: {end_time - fold_time:.2f}')
    torch.cuda.empty_cache()

save_segmentation_results(run_path)
end_time = time.perf_counter()
logging.info(f'Total time for all of the folds: {end_time - init_time:.2f}')
