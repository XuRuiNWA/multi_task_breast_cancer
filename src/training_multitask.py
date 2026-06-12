import logging
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from pprint import pformat

import pandas as pd
import torch
from sklearn.metrics import accuracy_score
from sklearn.metrics import f1_score as f1
from torchvision.transforms import RandomRotation, RandomHorizontalFlip, RandomVerticalFlip

from src.dataset.BUSI_dataloader import load_datasets
from src.utils.criterions import apply_criterion_multitask_segmentation_classification
from src.utils.criterions import feature_consistency_loss
from src.utils.experiment_init import device_setup
from src.utils.experiment_init import load_multitask_experiment_artefacts
from src.utils.metrics import binary_classification_metrics
from src.utils.metrics import dice_score_from_tensor
from src.utils.metrics import multiclass_classification_metrics
from src.utils.miscellany import init_log
from src.utils.miscellany import load_config_file
from src.utils.miscellany import save_classification_results
from src.utils.miscellany import save_segmentation_results
from src.utils.miscellany import seed_everything
from src.utils.miscellany import write_metrics_file
from src.utils.models import inference_multitask_binary_classification_segmentation
from src.utils.models import inference_multitask_multiclass_classification_segmentation
from src.utils.models import load_pretrained_model
from src.utils.visualization import plot_evolution


def _forward_multitask_model(inputs, with_features=False):
    if with_features:
        return model(inputs, return_features=True)
    return model(inputs)


def processes_classification_predicted(num_classes, pred_logits, gt_label, gt_list, pred_list):
    if isinstance(pred_logits, list):
        pred_logits = torch.mean(torch.stack(pred_logits, dim=0), dim=0)

    if num_classes > 2:
        pred_class = torch.argmax(pred_logits, dim=1)
        gt_label = gt_label.view(-1).to(torch.int64)
        gt_list.extend(gt_label.detach().cpu().tolist())
        pred_list.extend(pred_class.detach().cpu().tolist())
    else:
        if pred_logits.shape[0] > 1:
            for i in range(pred_logits.shape[0]):
                pred_list.append((torch.sigmoid(pred_logits[i, :]) > .5).double().detach().item())
                gt_list.append(gt_label[i, :].detach().item())
        else:
            pred_list.append((torch.sigmoid(pred_logits) > .5).double().detach().item())
            gt_list.append(gt_label.detach().item())

    return gt_list, pred_list


def process_segmentation_predicted(outputs, masks):
    # measuring DICE error
    if isinstance(outputs, list):
        outputs = outputs[-1]
    outputs = torch.sigmoid(outputs) > .5  # converting continuous values into probability [0, 1]

    return dice_score_from_tensor(masks, outputs)


def train_one_epoch(num_classes):
    training_loss, training_dice = 0., 0.
    gt_label, pred_label = [], []

    s2s2_config = config_training.get('s2s2', {})
    use_s2s2 = bool(config_data.get('s2s2', {}).get('enabled', False))
    synthetic_weight = s2s2_config.get('synthetic_weight', 0.5)
    encoder_weight = s2s2_config.get('encoder_weight', 0.1)
    decoder_weight = s2s2_config.get('decoder_weight', 0.0)
    encoder_keys = ['enc_0', 'enc_1', 'enc_2', 'enc_3', 'enc_4']
    decoder_keys = ['dec_0_1', 'dec_0_2', 'dec_0_3', 'dec_0_4']

    for k, data in enumerate(training_loader):

        inputs, masks, label = data['image'].to(dev), data['mask'].to(dev), data['label'].to(dev)

        optimizer.zero_grad(set_to_none=True)

        if use_s2s2 and 'synthetic_image' in data:
            logits, outputs, enc_feat, dec_feat = _forward_multitask_model(inputs, with_features=True)

            seg_loss, cls_loss = apply_criterion_multitask_segmentation_classification(
                seg_criterion, masks, outputs, cls_criterion, label, logits,
                config_loss['inversely_weighted'])
            total_loss = alpha * seg_loss + (1 - alpha) * cls_loss

            available_pairs = data['has_synthetic'].to(dev).view(-1) > 0.5
            if torch.any(available_pairs):
                synthetic_image = data['synthetic_image'].to(dev)[available_pairs]
                synthetic_masks = masks[available_pairs]
                synthetic_labels = label[available_pairs]

                syn_logits, syn_outputs, syn_enc_feat, syn_dec_feat = _forward_multitask_model(
                    synthetic_image, with_features=True
                )

                syn_seg_loss, syn_cls_loss = apply_criterion_multitask_segmentation_classification(
                    seg_criterion, synthetic_masks, syn_outputs, cls_criterion, synthetic_labels, syn_logits,
                    config_loss['inversely_weighted'])
                syn_loss = alpha * syn_seg_loss + (1 - alpha) * syn_cls_loss

                enc_cons_loss = torch.stack([
                    feature_consistency_loss(enc_feat[key][available_pairs], syn_enc_feat[key])
                    for key in encoder_keys
                ]).mean()
                total_loss = total_loss + synthetic_weight * syn_loss + encoder_weight * enc_cons_loss

                if decoder_weight > 0:
                    dec_cons_loss_val = torch.stack([
                        feature_consistency_loss(dec_feat[key][available_pairs], syn_dec_feat[key])
                        for key in decoder_keys
                    ]).mean()
                    total_loss = total_loss + decoder_weight * dec_cons_loss_val
        else:
            logits, outputs = _forward_multitask_model(inputs)

            seg_loss, cls_loss = apply_criterion_multitask_segmentation_classification(
                seg_criterion, masks, outputs, cls_criterion, label, logits,
                config_loss['inversely_weighted'])
            total_loss = alpha * seg_loss + (1 - alpha) * cls_loss

        training_loss += total_loss.item()

        total_loss.backward()
        optimizer.step()

        training_dice += process_segmentation_predicted(outputs, masks)
        gt_label, pred_label = processes_classification_predicted(num_classes, logits, label, gt_label, pred_label)

    avg_training_loss = training_loss / training_loader.__len__()
    avg_training_dice = training_dice / training_loader.__len__()
    training_acc = accuracy_score(gt_label, pred_label)
    training_f1 = f1(y_true=gt_label, y_pred=pred_label, labels=list(range(num_classes)), average='weighted')

    del training_dice, gt_label, pred_label
    return avg_training_loss, avg_training_dice, training_acc, training_f1


@torch.inference_mode()
def validate_one_epoch(num_classes):
    val_loss, seg_val_loss, cls_val_loss, val_dice = 0.0, 0.0, 0.0, 0.0
    val_gt_label, val_pred_label = [], []

    # Iterating over training loader
    for k, val_data in enumerate(validation_loader):

        # Loading the input data
        val_inputs, val_masks, val_label = val_data['image'].to(dev), val_data['mask'].to(dev), val_data['label'].to(dev)

        # Make predictions for this batch
        val_logits, val_outputs = model(val_inputs)

        # Compute the loss and its gradients. It is not necessary to apply either softmax or sigmoid before logits as
        # all classification criteria do it. The same happens for segmentation criteria
        seg_loss, cls_loss = apply_criterion_multitask_segmentation_classification(seg_criterion, val_masks, val_outputs,
                                                                                   cls_criterion, val_label, val_logits,
                                                                                   config_loss['inversely_weighted'])
        # weighting each of the loss functions
        total_loss = alpha * seg_loss + (1 - alpha) * cls_loss
        seg_val_loss += seg_loss.item()
        cls_val_loss += cls_loss.item()
        val_loss += total_loss.item()

        # processing predictions to calculate training metrics
        val_dice += process_segmentation_predicted(val_outputs, val_masks)
        val_gt_label, val_pred_label = processes_classification_predicted(num_classes, val_logits, val_label, val_gt_label, val_pred_label)

    # total segmentation loss and DICE metric for the epoch
    avg_val_loss = val_loss / validation_loader.__len__()
    avg_cls_val_loss = cls_val_loss / validation_loader.__len__()
    avg_seg_val_loss = seg_val_loss / validation_loader.__len__()
    avg_val_dice = val_dice / validation_loader.__len__()
    val_acc = accuracy_score(val_gt_label, val_pred_label)
    val_f1 = f1(y_true=val_gt_label, y_pred=val_pred_label, labels=list(range(num_classes)), average='weighted')

    del val_dice, val_pred_label, val_gt_label
    return avg_val_loss, avg_val_dice, val_acc, val_f1, avg_seg_val_loss, avg_cls_val_loss


# alphas = [1, .95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5, 0.45, .4, .35, .3, .25, .2, .15, .1, .05, .0]
# # alphas = [.25, .2, .15, .1, .05, .0, -1, -2, -5]
# for alpha in alphas:
# for beta in betas:
# beta = 5
# print(beta)
# initializing times
init_time = time.perf_counter()
timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

# loading config file
config_model, config_opt, config_loss, config_training, config_data = load_config_file(path='./src/config.yaml')
if config_training['CV'] < 2:
    sys.exit("This code is prepared for receiving a CV greater than 1")

# initializing seed and gpu if possible
seed_everything(config_training['seed'], cuda_benchmark=config_training['cuda_benchmark'])
dev = device_setup()

# initializing folder structures and log
# config_training['alpha'] = alpha
alpha = config_training['alpha']
use_s2s2 = bool(config_data.get('s2s2', {}).get('enabled', False))
run_suffix = '_s2s2' if use_s2s2 else ''
run_path = f"runs/{timestamp}_{config_model['architecture']}_{config_model['width']}{run_suffix}_alpha_{config_training['alpha']}" \
           f"_batch_{config_data['batch_size']}_{'_'.join(config_data['classes'])}"
Path(f"{run_path}").mkdir(parents=True, exist_ok=True)
init_log(log_name=f"./{run_path}/execution.log")
shutil.copyfile('./src/config.yaml', f'./{run_path}/config.yaml')

# initializing experiment's objects
n_classes = len(config_data['classes'])
n_augments = sum([v for k, v in config_data['augmentation'].items()])
transforms = torch.nn.Sequential(
    RandomHorizontalFlip(p=0.5),
    RandomVerticalFlip(p=0.5),
    RandomRotation(degrees=360)
)
train_loaders, val_loaders, test_loaders = load_datasets(config_training, config_data, transforms, mode='CV')


for n, (training_loader, validation_loader, test_loader) in enumerate(zip(train_loaders, val_loaders, test_loaders)):
    logging.info(f"\n\n *********************  FOLD {n}  ********************* \n\n")
    logging.info(f"\n\n ###############  TRAINING PHASE  ###############  \n\n")

    # creating specific paths and experiment's objects for each fold
    fold_time = time.perf_counter()
    Path(f"{run_path}/fold_{n}/segs/").mkdir(parents=True, exist_ok=True)
    Path(f"{run_path}/fold_{n}/plots/").mkdir(parents=True, exist_ok=True)
    Path(f"{run_path}/fold_{n}/features_map/").mkdir(parents=True, exist_ok=True)

    # artefacts initialization
    model, optimizer, seg_criterion, cls_criterion, scheduler = load_multitask_experiment_artefacts(config_data, config_model, config_opt, config_loss, n_augments, run_path)
    model = model.to(dev)
    if use_s2s2 and not getattr(model, 'supports_s2s2', False):
        raise ValueError(
            f"Model {config_model['architecture']} does not expose S2S2 feature maps required for multitask training."
        )

    # init metrics file
    write_metrics_file(path_file=f'{run_path}/fold_{n}/metrics.csv',
                       text_to_write=f'epoch,LR,Train_loss,Validation_loss,Train_dice,Validation_dice,Train_acc,Train_F1,Validation_acc,Validation_F1')

    best_validation_loss = 1_000_000.
    patience = 0
    for epoch in range(config_training['epochs']):
        current_lr = optimizer.param_groups[0]["lr"]
        start_epoch_time = time.perf_counter()

        # Make sure gradient tracking is on, and do a pass over the data
        model.train(True)
        avg_train_loss, avg_dice, train_acc, train_f1_score = train_one_epoch(n_classes)

        # We don't need gradients on to do reporting
        model.train(False)
        avg_validation_loss, avg_validation_dice, val_acc_score, val_f1_score, segmentation_val_loss, classification_val_loss = validate_one_epoch(n_classes)

        # # Update the learning rate at the end of each epoch
        if config_opt['scheduler'] == 'cosine':
            scheduler.step()
        else:
            scheduler.step(avg_validation_loss)

        # Track the best performance, and save the model's state
        if avg_validation_loss < best_validation_loss:
            patience = 0  # restarting patience
            best_validation_loss = avg_validation_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler': 'scheduler',
                'val_loss': best_validation_loss
            }, f'{run_path}/fold_{n}/model_{timestamp}_fold_{n}')
        else:
            patience += 1

        # logging results of current epoch
        end_epoch_time = time.perf_counter()
        logging.info(f'EPOCH {epoch} --> '
                     f'|| Training loss {avg_train_loss:.4f} '
                     f'|| Validation loss {avg_validation_loss:.4f} '
                     f'|| Segmentation val loss {segmentation_val_loss:.4f} '
                     f'|| Classification val loss {classification_val_loss:.4f} '
                     f'|| Training DICE {avg_dice:.4f} '
                     f'|| Validation DICE  {avg_validation_dice:.4f} '
                     f'|| Training ACC {train_acc:.4f} '
                     f'|| Training F1 {train_f1_score:.4f} '
                     f'|| Validation ACC {val_acc_score:.4f} '
                     f'|| Validation F1 {val_f1_score:.4f} '
                     f'|| Patience: {patience} '
                     f'|| Epoch time: {end_epoch_time - start_epoch_time:.4f}'
                     f'|| Best validation performance: {best_validation_loss:.4f}'
        )

        write_metrics_file(path_file=f'{run_path}/fold_{n}/metrics.csv',
                           text_to_write=f'{epoch},{current_lr:.8f},{avg_train_loss:.4f},{avg_validation_loss:.4f},'
                                         f'{avg_dice:.4f}, {avg_validation_dice:.4f},{train_acc:.4f},'
                                         f'{train_f1_score:.4f},{val_acc_score:.4f},{val_f1_score:.4f}',
                           close=True)

        # early stopping
        if patience > config_training['max_patience']:
            logging.info(f"\nValidation loss did not improve over the last {patience} epochs. Stopping training")
            break

    # store metrics
    metrics = pd.read_csv(f'{run_path}/fold_{n}/metrics.csv')
    plot_evolution(metrics, columns=['Train_loss', 'Validation_loss'], path=f'{run_path}/fold_{n}/loss_evolution.png')
    plot_evolution(metrics, columns=['Train_dice', 'Validation_dice'], path=f'{run_path}/fold_{n}/segmentation_metrics_evolution.png')
    plot_evolution(metrics, columns=['Train_acc', 'Train_F1', 'Validation_acc', 'Validation_F1'], path=f'{run_path}/fold_{n}/classification_metrics_evolution.png')

    """
    INFERENCE PHASE
    """

    # results for validation dataset
    logging.info(f"\n\n ###############  VALIDATION PHASE  ###############  \n\n")
    model = load_pretrained_model(model, f'{run_path}/fold_{n}/model_{timestamp}_fold_{n}')

    # results for test dataset
    logging.info(f"\n\n ###############  TESTING PHASE  ###############  \n\n")
    if len(config_data['classes']) <= 2:
        test_results_segmentation, test_results_classification = inference_multitask_binary_classification_segmentation(model=model, test_loader=test_loader, path=f"{run_path}/fold_{n}/", device=dev)
    else:
        test_results_segmentation, test_results_classification = inference_multitask_multiclass_classification_segmentation(model=model, test_loader=test_loader, path=f"{run_path}/fold_{n}/", device=dev, threshold=config_training["threshold_postprocessing"], overlap_seg_based_on_class=config_training["overlap_seg_based_on_class"], overlap_class_based_on_seg=config_training["overlap_class_based_on_seg"])
    logging.info(f"Segmentation metric:\n\n{test_results_segmentation.mean(numeric_only=True)}\n")

    # classification metrics
    if len(config_data['classes']) <= 2:
        logging.info(f"\nClassification metrics:\n\n{pformat(binary_classification_metrics(test_results_classification.ground_truth, test_results_classification.predicted_label))}")
    else:
        logging.info(f"\nClassification metrics:\n\n{pformat(multiclass_classification_metrics(test_results_classification.ground_truth, test_results_classification.predicted_label))}")

    # Clear the GPU memory after evaluating on the test data for this fold
    torch.cuda.empty_cache()

    del model


# saving final results as an Excel file
save_segmentation_results(run_path)

# saving final results as an Excel file
save_classification_results(run_path, len(config_data['classes']))

# Measuring total time
end_time = time.perf_counter()
logging.info(f"Total time for all of the folds: {end_time - init_time:.2f}")
