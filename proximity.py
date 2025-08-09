import logging
import os
import datetime
import time
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
import numpy as np
import copy
import pickle
import faiss

from torch.utils.data import Subset, DataLoader
from torch import optim
from sklearn.model_selection import train_test_split

from utils.parser import get_parameter
from utils.dataset import construct_datasets
from utils.model import ResNet18, VGG19, MobileNetV2
from train import train


def main():
    args = get_parameter()

    """# Create a log file"""
    if not os.path.exists(args.logdir):
        os.makedirs(args.logdir)

    log_path = args.craftproj + '-proximity-%s' % (datetime.datetime.now().strftime("%Y-%m-%d-%H:%M-%S"))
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

    checkpoint = torch.load(os.path.join(args.moddir, args.dataset + '_' + args.net + '_model' + args.modname +'.pth'))
    model.load_state_dict(checkpoint['net'])

    # split calibration data
    test_indices, cali_indices = train_test_split(range(len(test_data)), test_size=args.cali_size, random_state=42, stratify=test_data.targets)

    sub_test_data = Subset(test_data, test_indices)
    sub_test_loader = DataLoader(sub_test_data, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    cali_data = Subset(test_data, cali_indices)
    cali_loader = DataLoader(cali_data, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    # hook the feature extractor
    features_blobs_test = []
    features_blobs_train = []
    for _, (inputs, targets, _) in enumerate(cali_loader):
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

    features_blobs_test = features_blobs_test.reshape(features_blobs_test.shape[0], -1)
    features_blobs_train = features_blobs_train.reshape(features_blobs_train.shape[0], -1)

    dim = features_blobs_train.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(features_blobs_train)
    test_dists, I = index.search(features_blobs_test, args.K)
    test_proximity = np.exp(-test_dists)
    test_knndists = np.mean(test_proximity, axis=1)

    # group by predicted labels
    model.eval()
    preds = []
    with torch.no_grad():
        for idx, (images, labels, _) in enumerate(cali_loader):
            images, labels = images.to(args.device), labels.to(args.device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            preds.append(predicted.detach().cpu().numpy())

    preds = np.concatenate(preds)

    prox_groups = {}
    for c in range(num_classes):
        pool, dists = [], []
        for i in range(len(preds)):
            if preds[i] == c:
                pool.append(i)
                dists.append(test_knndists[i])

        dists_ids = np.argsort(dists)

        pool = np.array(pool)
        shard = len(pool) // args.groups

        min_ids, max_ids = dists_ids[:shard], dists_ids[-shard:]
        min_data, max_data = pool[min_ids], pool[max_ids]

        prox_groups[c] = [min_data, max_data]

    # save proximity data
    if not os.path.exists(args.datadir):
        os.makedirs(args.datadir)

    file_path = os.path.join(args.datadir, args.dataset + '_' + args.net +  '_proximity.pickle')

    with open(file_path, 'wb') as file:
        pickle.dump(prox_groups, file)


if __name__ == '__main__':
    main()
