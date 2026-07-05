import copy

import torch


def fedavg(g_w, w, aggregate_rate=1):
    w_avg = copy.deepcopy(g_w)
    w_grad = copy.deepcopy(g_w)
    for key in w_grad.keys():
        if 'weight' in key or 'bias' in key:
            w_grad[key] = torch.zeros_like(g_w[key])
            w_avg[key] = torch.zeros_like(g_w[key])

    for key in w_grad.keys():
        if 'weight' in key or 'bias' in key:
            for i in range(0, len(w)):
                w_grad[key] += w[i][key] - g_w[key]
            w_grad[key] = torch.div(w_grad[key], len(w))
            w_avg[key] = g_w[key] + w_grad[key] * aggregate_rate
    return w_avg

