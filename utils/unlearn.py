import os
import copy
import random
import numpy as np
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn


def get_grad_diff(args, model, unlearn_loader):
    loss_func = nn.CrossEntropyLoss(reduction="sum")
    model.train()
    grads = []

    for i, (images, labels, _) in enumerate(unlearn_loader):
        images, labels = images.to(args.device), labels.to(args.device)

        result_z = model(images)
        loss_z = loss_func(result_z, labels)
        loss_diff = -loss_z

        differentiable_params = [p for p in model.parameters() if p.requires_grad]
        gradients = torch.autograd.grad(loss_diff, differentiable_params)
        grads.append(gradients)

    # add all grads from batch
    grads = list(zip(*grads))
    for i in range(len(grads)):
        tmp = grads[i][0]
        for j in range(1, len(grads[i])):
            tmp = torch.add(tmp, grads[i][j])
        grads[i] = tmp

    return grads


def hvp_train(model, x, y, v):
    """ Hessian vector product. """
    grad_L = get_gradients_train(model, x, y, v)
    # v_dot_L = [v_i * grad_i for v_i, grad_i in zip(v, grad_L)]
    differentiable_params = [p for p in model.parameters() if p.requires_grad]
    v_dot_L = torch.sum(torch.stack([torch.sum(grad_i * v_i) for grad_i, v_i in zip(grad_L, v)]))

    hvp = list(torch.autograd.grad(v_dot_L, differentiable_params, retain_graph=True))
    return hvp


def get_gradients_train(model, x, y, v):
    """ Calculate dL/dW (x, y) """
    loss_func = nn.CrossEntropyLoss()
    result = model(x)
    loss = loss_func(result, y)

    differentiable_params = [p for p in model.parameters() if p.requires_grad]
    grads = torch.autograd.grad(loss, differentiable_params, retain_graph=True, create_graph=True, only_inputs=True)

    return grads


def get_inv_hvp_train(args, model, data_loader, v, damping=0.1, scale=200, rounds=1):
    estimate = None
    for r in range(rounds):
        u = [torch.zeros_like(v_i) for v_i in v]
        for i, (images, labels, _) in enumerate(data_loader):
            images, labels = images.to(args.device), labels.to(args.device)
            batch_hvp = hvp_train(model, images, labels, v)

            new_estimate = [a + (1 - damping) * b - c / scale for (a, b, c) in zip(v, u, batch_hvp)]

        res_upscaled = [r / scale for r in new_estimate]
        if estimate is None:
            estimate = [r / rounds for r in res_upscaled]
        else:
            for j in range(len(estimate)):
                estimate[j] += res_upscaled[j] / rounds

    return estimate


def hessian(args, model, dataset, loss_fn):
    model.eval()
    train_loader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=False)

    for p in model.parameters():
        p.grad_acc = 0
        p.grad2_acc = 0

    for data, orig_target, _ in train_loader:
        data, orig_target = data.to(args.device), orig_target.to(args.device)
        output = model(data)
        prob = torch.nn.functional.softmax(output, dim=-1).data

        for y in range(output.shape[1]):
            target = torch.empty_like(orig_target).fill_(y)
            loss = loss_fn(output, target)
            model.zero_grad()
            loss.backward(retain_graph=True)
            for p in model.parameters():
                if p.requires_grad:
                    p.grad2_acc += torch.mean(prob[:, y]) * p.grad.data.pow(2)

    for p in model.parameters():
        p.grad2_acc /= len(train_loader)


def get_mean_var(args, p, num_classes, is_base_dist=False):
    var = copy.deepcopy(1.0 / (p.grad2_acc + 1e-8))
    var = var.clamp(max=1e3)
    if p.shape[0] == num_classes:
        var = var.clamp(max=1e2)
    var = args.alpha * var
    if p.ndim > 1:
        var = var.mean(dim=1, keepdim=True).expand_as(p).clone()
    if not is_base_dist:
        mu = copy.deepcopy(p.data0.clone())
    else:
        mu = copy.deepcopy(p.data0.clone())

    if p.shape[0] == num_classes:
        # Last layer
        var *= 10
    elif p.ndim == 1:
        # BatchNorm
        var *= 10
    return mu, var


def fisher(args, model, retain_loader, criterion, num_classes):
    dataset = retain_loader.dataset
    for p in model.parameters():
        p.data0 = copy.deepcopy(p.data.clone())

    hessian(args, model, dataset, criterion)

    for i, p in enumerate(model.parameters()):
        mu, var = get_mean_var(args, p, num_classes, False)
        p.data = mu + var.sqrt() * torch.empty_like(p.data).normal_()

    return model