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

from torch.utils.data import Subset, DataLoader
from torch import optim

from utils.model import ResNet18, VGG19, MobileNetV2
from utils.utils import evaluate
from utils.unlearn import get_grad_diff


def victim(args, poison_weights, base_data, train_data, sub_test_loader, cali_loader, target_loader, num_classes):
    print('==> evaluating')
    logging.info('==> evaluating')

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

    # post-hoc estimation
    evaluate(args, logging, model, target_loader, sub_test_loader, cali_loader)

    # unlearning data
    unlearn_ids = (poison_weights > 0.5).nonzero().squeeze().tolist()
    unlearn_data = Subset(base_data, unlearn_ids)
    unlearn_loader = DataLoader(unlearn_data, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    net_unlearn = copy.deepcopy(model)
    diff = get_grad_diff(args, net_unlearn, unlearn_loader)
    d_theta = diff

    net_unlearn.eval()
    with torch.no_grad():
        for p in net_unlearn.parameters():
            if p.requires_grad:
                new_p = p - args.tau * d_theta.pop(0)
                p.copy_(new_p)

    evaluate(args, logging, net_unlearn, target_loader, sub_test_loader, cali_loader)
