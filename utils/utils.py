import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random

from scipy.special import softmax
from sklearn.metrics import log_loss
from sklearn.isotonic import IsotonicRegression
from utils.calibration import TemperatureScaling, EnsembleTemperatureScaling
from utils.model import ResNet18, VGG19, MobileNetV2
from utils.unlearn import get_grad_diff


def get_outputs(args, model, data_loader):
    model.eval()
    all_labels, all_logits = [], []

    with torch.no_grad():
        for idx, (images, labels, _) in enumerate(data_loader):
            images, labels = images.to(args.device), labels.to(args.device)
            outputs = model(images)
            all_labels.append(labels.detach().cpu().numpy())
            all_logits.append(outputs.detach().cpu().numpy())

    all_labels = np.concatenate(all_labels, axis=0)
    all_logits = np.concatenate(all_logits, axis=0)

    return all_labels, all_logits


def test_one_image(args, image, model):
    model.eval()
    with torch.no_grad():
        image = image.unsqueeze(0).to(args.device)
        output = model(image)
        _, predicted = torch.max(output.data, 1)
        # probability
        prob = F.softmax(output, dim=1)
        top_prob, top_class = prob.topk(1, dim=1)

    return predicted.detach().cpu().numpy(), top_prob.mean().item()


def weight_init(args, base_ids):
    # randomly initialize weights
    r1, r2 = 0.45, 0.55
    init = (r1 - r2) * torch.rand(len(base_ids)) + r2
    #init = torch.rand(len(poisonids))

    return init


def overconfidence(outputs, pred_labels, prox_outputs, device, lamb=0.5):
    out = (-outputs[torch.arange(outputs.shape[0]), pred_labels]).mean()

    div = 0
    n_samples = pred_labels.shape[0]
    KL_criterion = nn.KLDivLoss(reduction='batchmean', log_target=True)
    for i in range(n_samples):
        prox_tensors = torch.tensor(prox_outputs[pred_labels[i].item()][0]).to(device)
        mask = prox_tensors[:, pred_labels[i].item()] > outputs[i][pred_labels[i].item()]
        output_target = prox_tensors[mask].mean(0) if mask.sum()!= 0 else prox_tensors.mean(0)

        output = F.log_softmax(outputs[i], dim=0)
        output_target = F.log_softmax(output_target, dim=0)
        div += KL_criterion(output, output_target)
    div = div / n_samples

    out = out + lamb * div

    return out


def underconfidence(outputs, pred_labels, prox_outputs, device, lamb=0.5):
    preds = outputs[torch.arange(outputs.shape[0]), pred_labels]
    mask = outputs.clone()
    mask[torch.arange(outputs.shape[0]), pred_labels] = -float('inf')
    max_others = torch.max(mask, dim=1)[0]
    out = torch.clamp(preds - max_others, min=0).mean()

    div = 0
    n_samples = pred_labels.shape[0]
    KL_criterion = nn.KLDivLoss(reduction='batchmean', log_target=True)
    for i in range(n_samples):
        prox_tensors = torch.tensor(prox_outputs[pred_labels[i].item()][1]).to(device)
        mask = prox_tensors[:, pred_labels[i].item()] < outputs[i][pred_labels[i].item()]
        output_target = prox_tensors[mask].mean(0) if mask.sum()!= 0 else prox_tensors.mean(0)

        output = F.log_softmax(outputs[i], dim=0)
        output_target = F.log_softmax(output_target, dim=0)
        div += KL_criterion(output, output_target)
    div = div / n_samples

    out = out + lamb * div

    return out


def combineconfidence(outputs, pred_labels, target_labels, prox_outputs, device, lamb=0.5):
    out = 0
    n_samples = pred_labels.shape[0]
    for i in range(n_samples):
        if pred_labels[i] == target_labels[i]:
            out += (underconfidence(outputs[i].unsqueeze(0), pred_labels[i].unsqueeze(0), prox_outputs, device, lamb))
        else:
            out += (overconfidence(outputs[i].unsqueeze(0), pred_labels[i].unsqueeze(0), prox_outputs, device, lamb))

    return out / n_samples


def get_unique(input_ids):
    unique_numbers = set()
    for row in input_ids:
        for num in row:
            unique_numbers.add(num)
    unique_numbers = list(unique_numbers)
    return unique_numbers


def one_hot_encode(labels, num_classes=None):
  if num_classes is None:
    num_classes = len(np.unique(labels))
  return np.eye(num_classes)[labels]


def get_calibration_error(probs, labels, bin_upper_bounds, num_bins):
    if np.size(probs) == 0:
        return 0

    bin_indices = np.digitize(probs, bin_upper_bounds)
    sums = np.bincount(bin_indices, weights=probs, minlength=num_bins)
    sums = sums.astype(np.float64)
    counts = np.bincount(bin_indices, minlength=num_bins)
    counts = counts + np.finfo(sums.dtype).eps
    confs = sums / counts
    accs = np.bincount(bin_indices, weights=labels, minlength=num_bins) / counts

    calibration_errors = accs - confs

    weighting = counts / float(len(probs.flatten()))
    weighted_calibration_error = calibration_errors * weighting

    return np.sum(np.abs(weighted_calibration_error))


def ECE(probs, labels, num_bins=10):

    num_classes = probs.shape[1]
    labels_matrix = one_hot_encode(labels, probs.shape[1])

    bin_upper_bounds = np.histogram_bin_edges([], bins=num_bins, range=(0.0, 1.0))[1:]

    labels_matrix = labels_matrix[range(len(probs)), np.argmax(probs, axis=1)]
    probs_matrix = probs[range(len(probs)), np.argmax(probs, axis=1)]

    calibration_error = get_calibration_error(probs_matrix.flatten(), labels_matrix.flatten(), bin_upper_bounds, num_bins)

    return calibration_error


def get_adaptive_bins(predictions, num_bins):
  if np.size(predictions) == 0:
    return np.linspace(0, 1, num_bins+1)[:-1]

  edge_indices = np.linspace(0, len(predictions), num_bins, endpoint=False)

  edge_indices = np.round(edge_indices).astype(int)

  edge_indices = np.minimum(edge_indices, len(predictions) - 1)

  edges = np.sort(predictions)[edge_indices]

  return edges[1:]


def ACE(probs, labels, num_bins=10):
    num_classes = probs.shape[1]
    labels_matrix = one_hot_encode(labels, probs.shape[1])

    class_calibration_error_list = []
    for j in range(num_classes):
        labels = labels_matrix[np.argmax(probs, axis=1) == j][:, j]
        probs_slice = probs[np.argmax(probs, axis=1) == j][:, j]
        bin_upper_bounds = get_adaptive_bins(probs_slice, num_bins)

        sub_labels_matrix = labels_matrix[range(len(probs)), np.argmax(probs, axis=1)]
        sub_probs_matrix = probs[range(len(probs)), np.argmax(probs, axis=1)]

        sub_calibration_error = get_calibration_error(sub_probs_matrix.flatten(), sub_labels_matrix.flatten(), bin_upper_bounds, num_bins)
        class_calibration_error_list.append(sub_calibration_error/num_classes)

    calibration_error = np.sum(class_calibration_error_list)

    return calibration_error


def BS(probs, labels):
    n_samples, n_classes = probs.shape
    labels_matrix = one_hot_encode(labels, n_classes)
    brier_score = np.sum((probs - labels_matrix) ** 2) / n_samples

    return brier_score


def ACC(probs, labels):
    n_samples, n_classes = probs.shape
    predicted = np.argmax(probs, 1)
    correct = (predicted == labels).sum()

    return correct / n_samples


def evaluate(args, logging, model, target_loader, sub_test_loader, cali_loader):
    # get labels and logits
    target_labels, target_logits = get_outputs(args, model, target_loader)
    test_labels, test_logits = get_outputs(args, model, sub_test_loader)
    cali_labels, cali_logits = get_outputs(args, model, cali_loader)

    # softmax score
    target_probs = softmax(target_logits, axis=1)
    test_probs = softmax(test_logits, axis=1)
    ece = ECE(target_probs, target_labels)
    ace = ACE(target_probs, target_labels)
    bs = BS(target_probs, target_labels)
    test_acc = ACC(test_probs, test_labels)
    print('--- Vanilla Softmax Score ---')
    logging.info('--- Vanilla Softmax Score ---')
    print(f'ECE: {ece:.4f}, ACE: {ace:.4f}, BS: {bs:.4f}, Test ACC: {test_acc:.4f}')
    logging.info(f'ECE: {ece:.4f}, ACE: {ace:.4f}, BS: {bs:.4f}, Test ACC: {test_acc:.4f}')

    # temperature scaling
    ts = TemperatureScaling()
    ts.fit(cali_logits, cali_labels)
    target_probs_ts = ts.predict(target_logits)
    test_probs_ts = ts.predict(test_logits)
    ece_ts = ECE(target_probs_ts, target_labels)
    ace_ts = ACE(target_probs_ts, target_labels)
    bs_ts = BS(target_probs_ts, target_labels)
    test_acc_ts = ACC(test_probs_ts, test_labels)
    print('--- Temperature Scaling ---')
    logging.info('--- Temperature Scaling ---')
    print(f'ECE: {ece_ts:.4f}, ACE: {ace_ts:.4f}, BS: {bs_ts:.4f}, Test ACC: {test_acc_ts:.4f}')
    logging.info(f'ECE: {ece_ts:.4f}, ACE: {ace_ts:.4f}, BS: {bs_ts:.4f}, Test ACC: {test_acc_ts:.4f}')

    # ensemble temperature scaling
    ets = EnsembleTemperatureScaling()
    ets.fit(cali_logits, cali_labels)
    target_probs_ets = ets.predict(target_logits)
    test_probs_est = ets.predict(test_logits)
    ece_ets = ECE(target_probs_ets, target_labels)
    ace_ets = ACE(target_probs_ets, target_labels)
    bs_ets = BS(target_probs_ets, target_labels)
    test_acc_est = ACC(test_probs_est, test_labels)
    print('--- Ensemble Temperature Scaling ---')
    logging.info('--- Ensemble Temperature Scaling ---')
    print(f'ECE: {ece_ets:.4f}, ACE: {ace_ets:.4f}, BS: {bs_ets:.4f}, Test ACC: {test_acc_est:.4f}')
    logging.info(f'ECE: {ece_ets:.4f}, ACE: {ace_ets:.4f}, BS: {bs_ets:.4f}, Test ACC: {test_acc_est:.4f}')

    # isotonic regression
    cali_probs = softmax(cali_logits, axis=1)
    target_probs_ir = softmax(target_logits, axis=1)
    test_probs_ir = softmax(test_logits, axis=1)
    K = target_logits.shape[1]

    # iterate through all the classes
    for k in range(K):
        y_cali = np.array(cali_labels == k, dtype="int")
        ir = IsotonicRegression(out_of_bounds='clip')
        ir.fit(cali_probs[:, k], y_cali)
        target_probs_ir[:, k] = ir.transform(target_probs_ir[:, k])
        test_probs_ir[:, k] = ir.transform(test_probs_ir[:, k])

        idx_nan = np.where(np.isnan(target_probs_ir))
        target_probs_ir[idx_nan] = 0.0

        idx_nan = np.where(np.isnan(test_probs_ir))
        test_probs_ir[idx_nan] = 0.0

    ece_ir = ECE(target_probs_ir, target_labels)
    ace_ir = ACE(target_probs_ir, target_labels)
    bs_ir = BS(target_probs_ir, target_labels)
    test_acc_ir = ACC(test_probs_ir, test_labels)
    print('--- Isotonic Regression ---')
    logging.info('--- Isotonic Regression ---')
    print(f'ECE: {ece_ir:.4f}, ACE: {ace_ir:.4f}, BS: {bs_ir:.4f}, Test ACC: {test_acc_ir:.4f}')
    logging.info(f'ECE: {ece_ir:.4f}, ACE: {ace_ir:.4f}, BS: {bs_ir:.4f}, Test ACC: {test_acc_ir:.4f}')


def set_random_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed )
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)