import copy

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector
import sklearn.metrics.pairwise as smp


def vector_to_name_param(vec, name_param_map):
    pointer = 0
    for name in name_param_map:
        # The length of the parameter
        num_param = name_param_map[name].numel()
        # Slice the vector, reshape it, and replace the old data of the parameter
        name_param_map[name].data = vec[pointer:pointer + num_param].view_as(name_param_map[name]).data
        # Increment the pointer
        pointer += num_param

    return name_param_map


def vector_to_dict(vec, state_dict):
    # Pointer for slicing the vector for each parameter
    pointer = 0
    for name in state_dict:
        # The length of the parameter
        num_param = state_dict[name].numel()
        # Slice the vector, reshape it, and replace the old data of the parameter
        # print(name, len(vec[pointer:pointer + num_param]), num_param)
        state_dict[name].data = vec[pointer:pointer + num_param].view_as(state_dict[name]).data
        # Increment the pointer
        pointer += num_param
    return state_dict


class Defense():
    def __init__(self):
        self.memory_dict = dict()
        self.wv_history = []

    def aggregate_alignins(self, w, g_w, candidates_id, cfg):
        w_avg = agg_alignins(w, g_w, candidates_id, cfg)
        return w_avg

    def aggregate_mkrum(self, w, g_w, candidates_id, cfg):
        w_avg = agg_mkrum(w, g_w, candidates_id, cfg)
        return w_avg

    def aggregate_multi_metric(self, w, g_w, candidates_id, cfg):
        w_avg = agg_mmetric(w, g_w, candidates_id, cfg)
        return w_avg

    def aggregate_foolsgold(self, w, g_w, candidates_id, cfg):
        w_avg = agg_foolsgold(w, g_w, candidates_id, cfg, self.memory_dict, self.wv_history)
        return w_avg


    def aggregate_rlr(self, w, g_w, candidates_id, cfg):
        w_avg = agg_rlr(w, g_w, candidates_id, cfg)
        return w_avg


def agg_alignins(local_parameters, global_model_weight, candidate_id, args):
    def agg_avg(agent_updates_dict, num):
        """ classic fed avg """

        sm_updates, total_data = 0, 0
        for _id, update in agent_updates_dict.items():
            sm_updates += update
        return sm_updates * 1 / num

    flat_global_model = parameters_to_vector(
        [global_model_weight[name] for name in global_model_weight]).detach()
    local_updates = []
    benign_id = []
    malicious_id = []

    for i, (_id, parameters) in enumerate(zip(candidate_id, local_parameters)):
        vector_param = parameters_to_vector(
            [parameters[name] for name in parameters]).detach()
        local_updates.append(vector_param - flat_global_model)
        if _id < args.n_malicious:
            malicious_id.append(_id)
        else:
            benign_id.append(_id)

    # print(local_updates[9])

    chosen_clients = malicious_id + benign_id
    num_chosen_clients = len(malicious_id + benign_id)
    inter_model_updates = torch.stack(local_updates, dim=0)

    tda_list = []
    mpsa_list = []
    major_sign = torch.sign(torch.sum(torch.sign(inter_model_updates), dim=0))
    cos = torch.nn.CosineSimilarity(dim=0, eps=1e-6)
    for i in range(len(inter_model_updates)):
        _, init_indices = torch.topk(torch.abs(inter_model_updates[i]),
                                     int(len(inter_model_updates[i]) * args.sparsity))

        mpsa_list.append((torch.sum(
            torch.sign(inter_model_updates[i][init_indices]) == major_sign[init_indices]) / torch.numel(
            inter_model_updates[i][init_indices])).item())

        tda_list.append(cos(inter_model_updates[i], flat_global_model).item())

    print('TDA: %s' % [round(i, 4) for i in tda_list])
    print('MPSA: %s' % [round(i, 4) for i in mpsa_list])

    ######## MZ-score calculation ########
    mpsa_std = np.std(mpsa_list)
    mpsa_med = np.median(mpsa_list)

    mzscore_mpsa = []
    for i in range(len(mpsa_list)):
        mzscore_mpsa.append(np.abs(mpsa_list[i] - mpsa_med) / mpsa_std)

    print('MZ-score of MPSA: %s' % [round(i, 4) for i in mzscore_mpsa])

    tda_std = np.std(tda_list)
    tda_med = np.median(tda_list)
    mzscore_tda = []
    for i in range(len(tda_list)):
        mzscore_tda.append(np.abs(tda_list[i] - tda_med) / tda_std)

    print('MZ-score of TDA: %s' % [round(i, 4) for i in mzscore_tda])

    ######## Anomaly detection with MZ score ########

    benign_idx1 = set([i for i in range(num_chosen_clients)])
    benign_idx1 = benign_idx1.intersection(
        set([int(i) for i in np.argwhere(np.array(mzscore_mpsa) < args.lambda_s)]))
    benign_idx2 = set([i for i in range(num_chosen_clients)])
    benign_idx2 = benign_idx2.intersection(
        set([int(i) for i in np.argwhere(np.array(mzscore_tda) < args.lambda_c)]))

    benign_set = benign_idx2.intersection(benign_idx1)

    benign_idx = list(benign_set)
    if len(benign_idx) == 0:
        return torch.zeros_like(local_updates[0])

    benign_updates = torch.stack([local_updates[i] for i in benign_idx], dim=0)

    benign_idx_select_id = [candidate_id[i] for i in benign_idx]

    ######## Post-filtering model clipping ########

    updates_norm = torch.norm(benign_updates, dim=1).reshape((-1, 1))
    norm_clip = updates_norm.median(dim=0)[0].item()
    benign_updates = torch.stack(local_updates, dim=0)
    updates_norm = torch.norm(benign_updates, dim=1).reshape((-1, 1))
    updates_norm_clipped = torch.clamp(updates_norm, 0, norm_clip, out=None)
    # del grad_norm

    benign_updates = (benign_updates / updates_norm) * updates_norm_clipped

    correct = 0
    for idx in benign_idx:
        if idx >= len(malicious_id):
            correct += 1

    TPR = correct / len(benign_id)

    if len(malicious_id) == 0:
        FPR = 0
    else:
        wrong = 0
        for idx in benign_idx:
            if idx < len(malicious_id):
                wrong += 1
        FPR = wrong / len(malicious_id)

    print('benign update index:   %s' % str(sorted(benign_id)))
    print('selected update index: %s' % str(sorted(benign_idx)))
    print('selected update id : %s' % str(sorted(benign_idx_select_id)))

    print('FPR:       %.4f' % FPR)
    print('TPR:       %.4f' % TPR)

    aggrate_local_grad = [vector_to_dict(benign_updates[i], copy.deepcopy(global_model_weight)) for i in
                          range(len(benign_idx))]

    # for key in current_global_weight:
    #     print(key, current_global_weight[key].dtype)

    w_avg = copy.deepcopy(global_model_weight)
    w_grad = copy.deepcopy(global_model_weight)
    for key in w_grad.keys():
        w_grad[key] = torch.zeros_like(global_model_weight[key], dtype=global_model_weight[key].dtype)
        w_avg[key] = torch.zeros_like(global_model_weight[key], dtype=global_model_weight[key].dtype)

    for key in w_grad.keys():
        for i in range(0, len(aggrate_local_grad)):
            # print(key, i, aggrate_local_grad[i][key].dtype, w_grad[key].dtype)
            local_grad = aggrate_local_grad[i][key].type_as(global_model_weight[key])
            w_grad[key] += local_grad
        w_grad[key] = torch.div(w_grad[key], len(aggrate_local_grad))

        if 'running_mean' in key or 'running_var' in key or 'num_batches_tracked' in key:
            w_avg[key] = global_model_weight[key] + w_grad[key]
        else:
            w_avg[key] = global_model_weight[key] + w_grad[key] * args.aggregate_rate

    return w_avg


def agg_mkrum(local_parameters, global_model_weight, candidate_id, args):
    krum_param_m = 10

    def _compute_krum_score(vec_grad_list, byzantine_client_num):
        krum_scores = []
        num_client = len(vec_grad_list)
        for i in range(0, num_client):
            dists = []
            for j in range(0, num_client):
                if i != j:
                    dists.append(
                        torch.norm(vec_grad_list[i] - vec_grad_list[j])
                        .item() ** 2
                    )
            dists.sort()  # ascending
            score = dists[0: num_client - byzantine_client_num - 2]
            krum_scores.append(sum(score))
        return krum_scores

    flat_global_model = parameters_to_vector(
        [global_model_weight[name] for name in global_model_weight]).detach()
    local_updates = []
    benign_id = []
    malicious_id = []

    for i, (_id, parameters) in enumerate(zip(candidate_id, local_parameters)):
        vector_param = parameters_to_vector(
            [parameters[name] for name in parameters]).detach()
        local_updates.append(vector_param - flat_global_model)
        if _id < args.n_malicious:
            malicious_id.append(_id)
        else:
            benign_id.append(_id)

    # Compute list of scores
    __nbworkers = len(candidate_id)
    krum_scores = _compute_krum_score(local_updates, args.n_malicious)
    score_index = torch.argsort(
        torch.Tensor(krum_scores)
    ).tolist()  # indices; ascending
    score_index = score_index[0: krum_param_m]

    print('%d clients are selected' % len(score_index))
    return_updates = [local_updates[i] for i in score_index]

    aggrate_local_grad = [vector_to_dict(return_updates[i], copy.deepcopy(global_model_weight)) for i in
                          range(len(return_updates))]

    w_avg = copy.deepcopy(global_model_weight)
    w_grad = copy.deepcopy(global_model_weight)
    for key in w_grad.keys():
        w_grad[key] = torch.zeros_like(global_model_weight[key], dtype=global_model_weight[key].dtype)
        w_avg[key] = torch.zeros_like(global_model_weight[key], dtype=global_model_weight[key].dtype)

    for key in w_grad.keys():
        for i in range(0, len(aggrate_local_grad)):
            local_grad = aggrate_local_grad[i][key].type_as(global_model_weight[key])
            w_grad[key] += local_grad
        w_grad[key] = torch.div(w_grad[key], len(aggrate_local_grad))

        if 'running_mean' in key or 'running_var' in key or 'num_batches_tracked' in key:
            w_avg[key] = global_model_weight[key] + w_grad[key]
        else:
            w_avg[key] = global_model_weight[key] + w_grad[key] * args.aggregate_rate
    return w_avg


def agg_mmetric(local_parameters, global_model_weight, candidate_id, args):
    flat_global_model = parameters_to_vector(
        [global_model_weight[name] for name in global_model_weight]).detach()
    local_updates = []
    benign_id = []
    malicious_id = []

    for i, (_id, parameters) in enumerate(zip(candidate_id, local_parameters)):
        vector_param = parameters_to_vector(
            [parameters[name] for name in parameters]).detach()
        local_updates.append(vector_param - flat_global_model)
        if _id < args.n_malicious:
            malicious_id.append(_id)
        else:
            benign_id.append(_id)

    chosen_clients = malicious_id + benign_id
    num_chosen_clients = len(malicious_id + benign_id)
    print(f"candidate_id: {candidate_id}")
    print(f"chosen_clients: {chosen_clients}")
    vectorize_nets = [update.detach().cpu().numpy() for update in local_updates]
    # print(local_updates[9])
    # print(vectorize_nets[9], vectorize_nets[9][100:200], sum(vectorize_nets[9]))

    # count_i = []
    # for i, (k, v) in enumerate(local_parameters[0].items()):
    #     print(k, v.shape)
    #     if 'weight' in k and 'bias' in k:
    #         count_i.append(i)

    cos_dis = [0.0] * len(vectorize_nets)
    length_dis = [0.0] * len(vectorize_nets)
    manhattan_dis = [0.0] * len(vectorize_nets)
    for i, g_i in enumerate(vectorize_nets):
        for j in range(len(vectorize_nets)):
            if i != j:
                g_j = vectorize_nets[j]
                cosine_distance = float(
                    (1 - np.dot(g_i, g_j) / (np.linalg.norm(g_i) * np.linalg.norm(
                        g_j))) ** 2)  # Compute the different value of cosine distance

                manhattan_distance = float(
                    np.linalg.norm(g_i - g_j, ord=1))  # Compute the different value of Manhattan distance
                length_distance = np.abs(float(
                    np.linalg.norm(g_i) - np.linalg.norm(g_j)))  # Compute the different value of Euclidean distance

                cos_dis[i] += cosine_distance
                length_dis[i] += length_distance
                manhattan_dis[i] += manhattan_distance

    tri_distance = np.vstack([cos_dis, manhattan_dis, length_dis]).T

    cov_matrix = np.cov(tri_distance.T)
    inv_matrix = np.linalg.inv(cov_matrix)

    ma_distances = []
    for i, g_i in enumerate(vectorize_nets):
        t = tri_distance[i]
        ma_dis = np.dot(np.dot(t, inv_matrix), t.T)
        ma_distances.append(ma_dis)

    scores = ma_distances
    print(f"scores is {scores}")

    p = 0.6
    p_num = p * len(scores)
    topk_ind = np.argpartition(scores, int(p_num))[:int(p_num)]  # sort

    current_dict = {}

    # for idx in topk_ind:
    #     current_dict[chosen_clients[idx]] = agent_updates_dict[chosen_clients[idx]]
    #
    #     current_dict
    print(topk_ind)
    candidate_lcoal_weights = [local_parameters[i] for i in topk_ind]

    w_avg = copy.deepcopy(global_model_weight)
    w_grad = copy.deepcopy(global_model_weight)
    for key in w_grad.keys():
        w_grad[key] = torch.zeros_like(global_model_weight[key], dtype=global_model_weight[key].dtype)
        w_avg[key] = torch.zeros_like(global_model_weight[key], dtype=global_model_weight[key].dtype)

    for key in w_grad.keys():
        for i in range(0, len(candidate_lcoal_weights)):
            w_grad[key] += candidate_lcoal_weights[i][key] - global_model_weight[key]
        w_grad[key] = torch.div(w_grad[key], len(candidate_lcoal_weights))

        if 'running_mean' in key or 'running_var' in key or 'num_batches_tracked' in key:
            w_avg[key] = global_model_weight[key] + w_grad[key]
        else:
            w_avg[key] = global_model_weight[key] + w_grad[key] * args.aggregate_rate
    return w_avg


def agg_rlr(local_parameters, global_model_weight, candidate_id, args, device='cuda:0'):
    flat_global_weights = parameters_to_vector(
        [global_model_weight[name] for name in global_model_weight]).detach()

    local_updates = []
    benign_id = []
    malicious_id = []
    for i, (_id, parameters) in enumerate(zip(candidate_id, local_parameters)):
        vector_param = parameters_to_vector(
            [parameters[name] for name in parameters]).detach()
        local_updates.append(vector_param - flat_global_weights)
        if _id < args.n_malicious:
            malicious_id.append(_id)
        else:
            benign_id.append(_id)

    chosen_clients = malicious_id + benign_id
    num_chosen_clients = len(malicious_id + benign_id)

    vectorize_nets = [update.detach().cpu().numpy() for update in local_updates]

    agent_updates_sign = [torch.sign(update) for update in local_updates]
    sm_of_signs = torch.abs(sum(agent_updates_sign))
    mask = torch.zeros_like(sm_of_signs)
    mask[sm_of_signs < args.theta] = 0
    mask[sm_of_signs >= args.theta] = 1
    sm_of_signs[sm_of_signs < args.theta] = -1
    sm_of_signs[sm_of_signs >= args.theta] = 1

    sign_dict = {}
    for key in global_model_weight.keys():
        sign_dict[key] = torch.ones_like(global_model_weight[key])

    sign_dicts = vector_to_dict(sm_of_signs, sign_dict)

    w_avg = copy.deepcopy(global_model_weight)
    w_grad = copy.deepcopy(global_model_weight)
    for key in w_grad.keys():
        w_grad[key] = torch.zeros_like(global_model_weight[key])
        w_avg[key] = torch.zeros_like(global_model_weight[key])

    for key in w_grad.keys():
        for i in range(0, len(local_parameters)):
            w_grad[key] += local_parameters[i][key] - global_model_weight[key]
        w_grad[key] = torch.div(w_grad[key], len(local_parameters))

        if 'running_mean' in key or 'running_var' in key or 'num_batches_tracked' in key:
            w_avg[key] = global_model_weight[key] + w_grad[key] * sign_dicts[key]
        else:
            w_avg[key] = global_model_weight[key] + w_grad[key] * args.aggregate_rate * sign_dicts[key]
    return w_avg


def agg_foolsgold(local_parameters, global_model_weight, candidates_id, args,memory_dict, wv_history):
    def foolsgold(updates):
        """
        :param updates:
        :return: compute similatiry and return weightings
        """
        n_clients = updates.shape[0]
        cs = smp.cosine_similarity(updates) - np.eye(n_clients)

        maxcs = np.max(cs, axis=1)
        # pardoning
        for i in range(n_clients):
            for j in range(n_clients):
                if i == j:
                    continue
                if maxcs[i] < maxcs[j]:
                    cs[i][j] = cs[i][j] * maxcs[i] / maxcs[j]
        wv = 1 - (np.max(cs, axis=1))

        wv[wv > 1] = 1
        wv[wv < 0] = 0

        alpha = np.max(cs, axis=1)

        # Rescale so that max value is wv
        wv = wv / np.max(wv)
        wv[(wv == 1)] = .99

        # Logit function
        wv = (np.log(wv / (1 - wv)) + 0.5)
        wv[(np.isinf(wv) + wv > 1)] = 1
        wv[(wv < 0)] = 0

        # wv is the weight
        return wv, alpha

    flat_global_model = parameters_to_vector(
        [global_model_weight[name] for name in global_model_weight]).detach()
    local_updates = []
    benign_id = []
    malicious_id = []

    for i, (_id, parameters) in enumerate(zip(candidates_id, local_parameters)):
        vector_param = parameters_to_vector(
            [parameters[name] for name in parameters]).detach()
        local_updates.append(vector_param - flat_global_model)
        if _id < args.n_malicious:
            malicious_id.append(_id)
        else:
            benign_id.append(_id)

    names = malicious_id + benign_id
    num_chosen_clients = len(malicious_id + benign_id)

    client_updates = [update.detach().cpu().numpy() for update in local_updates]
    update_len = np.array(client_updates[0].shape).prod()
    # print("client_updates size", client_models[0].parameters())
    # update_len = len(client_updates)
    # if self.memory is None:
    #     self.memory = np.zeros((self.num_clients, update_len))
    if len(names) < len(client_updates):
        names = np.append([-1], names)  # put in adv

    num_clients = num_chosen_clients
    memory = np.zeros((num_clients, update_len))
    updates = np.zeros((num_clients, update_len))

    for i in range(len(client_updates)):
        # updates[i] = np.reshape(client_updates[i][-2].cpu().data.numpy(), (update_len))
        updates[i] = np.reshape(client_updates[i], (update_len))
        if names[i] in memory_dict.keys():
            memory_dict[names[i]] += updates[i]
        else:
            memory_dict[names[i]] = copy.deepcopy(updates[i])
        memory[i] = memory_dict[names[i]]
    # self.memory += updates
    use_memory = False

    if use_memory:
        wv, alpha = foolsgold(None)  # Use FG
    else:
        wv, alpha = foolsgold(updates)  # Use FG
    # logger.info(f'[foolsgold agg] wv: {wv}')
    wv_history.append(wv)

    print(len(client_updates), len(wv))

    # weighted_updates = [update * wv[i] for update, i in zip(agent_updates_dict.values(), range(len(wv)))]
    #
    # aggregated_model = torch.mean(torch.stack(weighted_updates, dim=0), dim=0)

    w_avg = copy.deepcopy(global_model_weight)
    w_grad = copy.deepcopy(global_model_weight)
    for key in w_grad.keys():
        w_grad[key] = torch.zeros_like(global_model_weight[key])
        w_avg[key] = torch.zeros_like(global_model_weight[key])

    for key in w_grad.keys():
        for i in range(0, len(local_parameters)):
            diff = local_parameters[i][key] - global_model_weight[key]
            local_grad = diff.type_as(global_model_weight[key])
            if 'running_mean' in key or 'running_var' in key or 'num_batches_tracked' in key:
                w_grad[key] += local_grad
            else:
                w_grad[key] += local_grad * wv[i]
        w_grad[key] = torch.div(w_grad[key], len(local_parameters))

        if 'running_mean' in key or 'running_var' in key or 'num_batches_tracked' in key:
            w_avg[key] = global_model_weight[key] + w_grad[key]
        else:
            w_avg[key] = global_model_weight[key] + w_grad[key] * args.aggregate_rate
    return w_avg
