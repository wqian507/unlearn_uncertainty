import logging
import os
import datetime
import time
import pandas as pd
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
import numpy as np
import copy
import pickle

from torch.utils.data import Subset, DataLoader
from torch import optim
from sklearn.model_selection import train_test_split

from utils.parser import get_parameter
from utils.dataset import construct_datasets, targetData
from utils.model import ResNet18, VGG19, MobileNetV2
from utils.utils import get_outputs, test_one_image, get_unique, weight_init, overconfidence, underconfidence, combineconfidence
from utils.augment import RandomTransform
from victim import victim


def cust_eval(model, dropout=False):
    def apply_dropout(m):
        if type(m) == torch.nn.Dropout:
            m.train()
    model.eval()
    if dropout:
        model.apply(apply_dropout)
    return model


def compute_gradient(args, model, target_loader, prox_outputs, attack):
    for idx, (target_inputs, target_labels, _) in enumerate(target_loader):
        target_inputs, target_labels = target_inputs.to(args.device), target_labels.to(args.device)
        target_outputs = model(target_inputs)
        pred_labels = torch.argmax(target_outputs, dim=1)
        if attack == 'over':
            target_loss = overconfidence(target_outputs, pred_labels, prox_outputs, args.device, args.lamb)
        elif attack == 'under':
            target_loss = underconfidence(target_outputs, pred_labels, prox_outputs, args.device, args.lamb)
        elif attack == 'combine':
            target_loss = combineconfidence(target_outputs, pred_labels, target_labels, prox_outputs, args.device, args.lamb)
        else:
            raise NotImplementedError('Not support!')

    gradients = torch.autograd.grad(target_loss, model.parameters(), only_inputs=True)

    grad_norm = 0
    for grad in gradients:
        grad_norm += grad.detach().pow(2).sum()
    grad_norm = grad_norm.sqrt()

    # sharpness term
    scale = 0.05 / (grad_norm + 1e-12)
    net_clone = copy.deepcopy(model)
    for name, p in net_clone.named_parameters():
        if p.grad is None: continue
        e_w = (1.0) * p.grad * scale.to(p)
        p.add_(e_w)

    for idx, (target_inputs, target_labels, _) in enumerate(target_loader):
        target_inputs, target_labels = target_inputs.to(args.device), target_labels.to(args.device)
        target_outputs = net_clone(target_inputs)
        pred_labels = torch.argmax(target_outputs, dim=1)
        if attack == 'over':
            target_loss = overconfidence(target_outputs, pred_labels, prox_outputs, args.device, args.lamb)
        elif attack == 'under':
            target_loss = underconfidence(target_outputs, pred_labels, prox_outputs, args.device, args.lamb)
        elif attack == 'combine':
            target_loss = combineconfidence(target_outputs, pred_labels, target_labels, prox_outputs, args.device, args.lamb)
        else:
            raise NotImplementedError('Not support!')

    gradients = torch.autograd.grad(target_loss, net_clone.parameters(), only_inputs=True)

    grad_norm = 0
    for grad in gradients:
        grad_norm += grad.detach().pow(2).sum()
    grad_norm = grad_norm.sqrt()

    return gradients, grad_norm


def passenger_loss(args, poison_grad, target_grad, target_gnorm):
    pass_loss = 0

    indices = torch.arange(len(target_grad))

    for i in indices:
        pass_loss -= torch.nn.functional.cosine_similarity(target_grad[i].flatten(), poison_grad[i].flatten(), dim=0)

    pass_loss = pass_loss / target_gnorm

    return pass_loss


def closure(args, model, inputs, labels, h2, target_grad, target_gnorm, lam=1):
    outputs = model(inputs)

    criterion = nn.CrossEntropyLoss(reduction='none')
    loss_z = criterion(outputs, labels)
    sample_loss = torch.mul(loss_z, (1 - h2)).sum()

    prediction = (outputs.data.argmax(dim=1) == labels).sum()
    sample_grad = torch.autograd.grad(sample_loss, model.parameters(), retain_graph=True, create_graph=True)

    pass_loss = passenger_loss(args, sample_grad, target_grad, target_gnorm)
    pass_loss.backward()

    return pass_loss.detach().cpu(), prediction.detach().cpu()


def batched_step(args, model, poison_weights, poison_lookup, example, target_grad, target_gnorm, augment):
    inputs, labels, ids = example

    inputs = inputs.to(args.device)
    labels = labels.to(dtype=torch.long, device=args.device)

    sample_slices, batch_positions = [], []
    for batch_id, image_id in enumerate(ids.tolist()):
        lookup = poison_lookup.get(image_id)
        if lookup is not None:
            sample_slices.append(lookup)
            batch_positions.append(batch_id)

    if len(batch_positions) > 0:
        weight_slice = poison_weights[sample_slices].detach().to(args.device)
        weight_slice.requires_grad_()
        h2 = 1 - torch.sigmoid(args.theta * (1 - 2 * weight_slice))

        if augment is not None:
            inputs = augment(inputs)

        loss, prediction = closure(args, model, inputs, labels, h2, target_grad, target_gnorm)

        poison_weights.grad[sample_slices] = weight_slice.grad.detach().to(device=torch.device('cpu'))
    else:
        loss, prediction = torch.tensor(0), torch.tensor(0)

    return loss.item(), prediction.item()


def iteration(args, model, base_ids, poison_lookup, base_data, base_loader, target_grad, target_gnorm, augment):
    poison_weights = weight_init(args, base_ids)
    att_optimizer = torch.optim.Adam([poison_weights], lr=args.craftrate, weight_decay=0)
    poison_weights.grad = torch.zeros_like(poison_weights)

    for step in range(args.ncraftstep):
        n_batch, target_losses, sample_correct = 0, 0, 0
        for batch, example in enumerate(base_loader):
            loss, prediction = batched_step(args, model, poison_weights, poison_lookup, example, target_grad, target_gnorm, augment)
            target_losses += loss
            sample_correct += prediction
            n_batch += 1

        poison_weights.grad.sign_()
        att_optimizer.step()
        att_optimizer.zero_grad()
        with torch.no_grad():
            poison_weights.data = torch.clamp(poison_weights, 0, 1)

        target_losses = target_losses / (n_batch + 1)
        sample_acc = sample_correct / len(base_data)
        if step % (args.ncraftstep // 5) == 0 or step == (args.ncraftstep - 1):
            print(f'step {step}, target loss: {target_losses:.4f}, sample clean acc: {sample_acc:.4f}')
            logging.info(f'step {step}, target loss: {target_losses:.4f}, sample clean acc: {sample_acc:.4f}')

    return poison_weights, target_losses


def craft(args, model, base_ids, poison_lookup, base_data, base_loader, target_loader, prox_outputs, attack):
    model = cust_eval(model, dropout=True)

    target_grad, target_gnorm = compute_gradient(args, model, target_loader, prox_outputs, attack)
    print(target_gnorm)

    if args.paugment:
        if args.dataset == 'CIFAR10' or args.dataset == 'CIFAR100':
            params = dict(source_size=32, target_size=32, shift=8, fliplr=True)
        elif args.dataset == 'ImageNet100':
            params = dict(source_size=224, target_size=224, shift=224 // 4, fliplr=True)
        augment = RandomTransform(**params, mode='bilinear')
    else:
        augment = None

    weights, scores = [], torch.ones(args.restarts) * 10_000
    for trial in range(args.restarts):
        print(f'restart {trial}')

        poison_weights, poison_loss = iteration(args, model, base_ids, poison_lookup, base_data, base_loader, target_grad, target_gnorm, augment)
        scores[trial] = poison_loss
        weights.append(poison_weights.detach())

    optimal_score = torch.argmax(scores)
    optimal_loss = scores[optimal_score].item()
    print(f'weights with minimum loss {optimal_loss:6.4e} selected.')
    logging.info(f'weights with minimum loss {optimal_loss:6.4e} selected.')
    poison_weights = weights[optimal_score]

    return poison_weights


def main():
    args = get_parameter()

    """# Create a log file"""
    if not os.path.exists(args.logdir):
        os.makedirs(args.logdir)

    log_path = args.craftproj + '-main-%s' % (datetime.datetime.now().strftime("%Y-%m-%d-%H:%M-%S"))
    log_path = log_path + '.txt'
    logging.basicConfig(
        filename=os.path.join(args.logdir, log_path),
        format="%(asctime)s - %(name)s - %(message)s",
        datefmt='%d-%b-%y %H:%M:%S', level=logging.INFO, filemode='w')

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logging.info(str(args))

    if torch.cuda.is_available():
        # args.device = torch.device("cuda")
        cudnn.benchmark = True
    else:
        args.device = "cpu"
    print(f'device: {args.device}')
    logging.info(f'device: {args.device}')

    print('==> loading dataset and model')
    logging.info('==> loading dataset and model')

    train_data, test_data, num_classes, img_size = construct_datasets(args, args.dataset, args.datadir)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    test_loader = DataLoader(test_data, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    print(f'training data: {len(train_data)}, test data: {len(test_data)}')

    if args.net == 'ResNet18':
        model = ResNet18(num_classes=num_classes).to(args.device)
    elif args.net == 'VGG19':
        model = VGG19(num_classes=num_classes).to(args.device)
    elif args.net == 'MobileNetV2':
        model = MobileNetV2(num_classes=num_classes).to(args.device)
    else:
        raise NotImplementedError("Not support!")

    loss_func = nn.CrossEntropyLoss()
    if args.opt == 'Adam':
        optimizer = optim.Adam(model.parameters(), lr=args.lr)
    elif args.opt == 'SGD':
        optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)
    else:
        raise NotImplementedError("Not support!")

    # load pretrained model
    checkpoint = torch.load(os.path.join(args.moddir, args.dataset + '_' + args.net + '_model' + args.modname +'.pth'))
    model.load_state_dict(checkpoint['net'])

    # split calibration data
    test_indices, cali_indices = train_test_split(range(len(test_data)), test_size=args.cali_size, random_state=42, stratify=test_data.targets)

    sub_test_data = Subset(test_data, test_indices)
    sub_test_loader = DataLoader(sub_test_data, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    cali_data = Subset(test_data, cali_indices)
    cali_loader = DataLoader(cali_data, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    # load proximity data
    file_path = os.path.join(args.datadir, args.dataset + '_' + args.net +  '_proximity.pickle')
    with open(file_path, 'rb') as file:
        prox_groups = pickle.load(file)

    prox_outputs = {}
    for c in range(num_classes):
        min_prox_ids, max_prox_ids = prox_groups[c][0], prox_groups[c][1]

        min_prox_data = Subset(cali_data, min_prox_ids)
        min_prox_loader = DataLoader(min_prox_data, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
        _, min_porx_logits = get_outputs(args, model, min_prox_loader)

        max_prox_data = Subset(cali_data, max_prox_ids)
        max_prox_loader = DataLoader(max_prox_data, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
        _, max_prox_logits = get_outputs(args, model, max_prox_loader)

        prox_outputs[c] = [min_porx_logits, max_prox_logits]

    print('==> preparing attack data')
    logging.info('==> preparing attack data')

    if len(args.target_ids) == 0:
        # randomly pick test samples
        list_intentions = list(range(len(sub_test_data)))
        for i in range(args.ntargets):
            while True:
                test_id = np.random.choice(list_intentions)
                list_intentions.remove(test_id)
                test_image = sub_test_data[test_id][0]
                test_pred, prob = test_one_image(args, test_image, model)
                if prob <= args.threshold:
                    args.target_ids.append(test_id)
                    break
        print(f'Target ids: {args.target_ids}')
        logging.info(f'Target ids: {args.target_ids}')
    else:
        args.target_ids = targetData(sub_test_data, args.targetclass, args.target_ids)

    target_data = Subset(sub_test_data, args.target_ids)
    target_loader = DataLoader(target_data, batch_size=len(target_data), shuffle=False, num_workers=args.num_workers)

    print('==> crafting')
    logging.info('==> crafting')

    # hook the feature extractor
    features_blobs_test = []
    features_blobs_train = []
    model.eval()
    with torch.no_grad():
        for _, (inputs, targets, _) in enumerate(target_loader):
            inputs, targets = inputs.to(args.device), targets.to(args.device)
            out_layer = model(inputs, out_keys=True)
            features = out_layer['avgpool'].detach().cpu().numpy()
            features_blobs_test.append(features)
        for _, (inputs, targets, _) in enumerate(train_loader):
            inputs, targets = inputs.to(args.device), targets.to(args.device)
            out_layer = model(inputs, out_keys=True)
            features = out_layer['avgpool'].detach().cpu().numpy()
            features_blobs_train.append(features)
    features_blobs_test = np.concatenate(features_blobs_test)
    features_blobs_train = np.concatenate(features_blobs_train)

    base_pool = []
    for i in range(args.ntargets):
        print(f'==> search test sample {i}')
        dists = []
        for j in range(len(features_blobs_train)):
            dists.append(np.linalg.norm(features_blobs_test[i] - features_blobs_train[j]))
        # get k nearest neighbors
        knn_data = np.argsort(dists)[:args.K].tolist()
        base_pool.append(knn_data)

    base_ids = get_unique(base_pool)
    base_data = Subset(train_data, base_ids)
    base_loader = DataLoader(base_data, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)

    # optimization
    poison_ids = [base_data[idx][2] for idx in range(len(base_data))]
    poison_lookup = dict(zip(poison_ids, range(len(base_data))))

    if args.attack != 'all':
        poison_weights = craft(args, model, base_ids, poison_lookup, base_data, base_loader, target_loader, prox_outputs, args.attack)
        victim(args, poison_weights, base_data, train_data, sub_test_loader, cali_loader, target_loader, num_classes)
    else:
        attacks = ['over', 'under', 'combine']

        for attack in attacks:
            poison_weights = craft(args, model, base_ids, poison_lookup, base_data, base_loader, target_loader, prox_outputs, attack)
            victim(args, poison_weights, base_data, train_data, sub_test_loader, cali_loader, target_loader, num_classes)


if __name__ == '__main__':
    main()
