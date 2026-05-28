import json
import logging
import os
import pickle
import csv
import random
import numpy as np
import torch
import pandas as pd
import copy
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.utils import resample
import random
from itertools import combinations
from collections import defaultdict
from torch.utils.data import DataLoader, TensorDataset

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def read_data(dataset, data_dir, seq_len, client_num_in_total):
    set_seed(42) 
    if dataset == 'movielens100k':
        user_set = []
        item_set = []
        data = []
        data_dir = 'u.data'
        item_dict = np.load('item_dict_movielens100k.npy', allow_pickle=True).item()
        user_dict = np.load('user_dict_movielens100k.npy', allow_pickle=True).item()
        with open(data_dir, 'r') as f:
            for line in f.readlines():
                context = line.strip().split()
                data.append([context[0], context[1], int(context[3])])
                user_set.append(context[0])
                item_set.append(context[1])
        user_set = set(user_set)
        print('num_user:', len(user_set))
        item_set = set(item_set)
        print('num_item:', len(item_set))
        
        if item_dict is None:
            item_id2id = {}
            j = 0
            for i in item_set:
                item_id2id[i] = j
                j += 1
            np.save('item_dict_movielens100k.npy', item_id2id)
        else:
            item_id2id = item_dict
        
        if user_dict is None:
            user_id2id = {}
            j = 0
            for i in user_set:
                user_id2id[i] = j
                j += 1
            np.save('user_dict_movielens100k.npy', user_id2id)
        else:
            user_id2id = user_dict

    user_his_dic = {}
    for i in data:
        if i[0] not in user_his_dic.keys():
            user_his_dic[i[0]] = [(i[1],i[2])]
        else:
            user_his_dic[i[0]].append((i[1],i[2]))

    user_interaction_counts = {user_id: len(items) for user_id, items in user_his_dic.items()}
    counts = list(user_interaction_counts.values())
  
    seq = []
    for i in user_his_dic.keys():
        one_list = sorted(user_his_dic[i], key=lambda x: x[1], reverse=False)
        seq.append([user_id2id[i]]+[item_id2id[o[0]] for o in one_list])

    clients = {}
    for user_id in user_his_dic.keys():
        client_id = user_id2id[user_id]  
        if client_id < client_num_in_total:  
            clients[client_id] = {'data': [], 'train_data': [], 'val_data': [], 'test_data': []}
    
    for i in range(client_num_in_total):
        if i not in clients:
            clients[i] = {'data': [], 'train_data': [], 'val_data': [], 'test_data': []}

    for s in seq:
        user_id = s[0]
        client_id = int(user_id)
        if client_id < client_num_in_total: 
            clients[client_id]['data'].append(s)

    seq_len = seq_len + 1

    for client_id in clients:
        for s in clients[client_id]['data']:
            user_id = s[0]
            items = s[1:] 
            
            if len(items) < 3:
                continue
            
            train_items = items[:-2]
            val_item = items[-2:-1]
            test_item = items[-1:]
            
            if len(train_items) > 0:
                current_items = train_items.copy()
                while len(current_items) >= 2:
                    padded_seq = [-1] * seq_len + current_items
                    padded_seq = padded_seq[-seq_len:]
                    clients[client_id]['train_data'].append(padded_seq)

                    valid_idx = [i for i, x in enumerate(padded_seq) if x != -1]

                    for mask_start in range(1, len(valid_idx) - 1):
                        masked_seq = padded_seq.copy()
                        for i in valid_idx[:mask_start]:
                            masked_seq[i] = -1
                        clients[client_id]['train_data'].append(masked_seq)

                    current_items = current_items[:-1]

            if len(val_item) > 0:
                val_seq = [-1] * seq_len + train_items + val_item
                val_seq = val_seq[-seq_len:]
                clients[client_id]['val_data'].append(val_seq)
            
            if len(test_item) > 0:
                test_seq = [-1] * seq_len + train_items + val_item + test_item
                test_seq = test_seq[-seq_len:]
                clients[client_id]['test_data'].append(test_seq)
                    
    return data, clients

def batch_data_train(data_list, batch_size, padding_value, device=torch.device('cuda')):
    all_inputs = []
    all_targets = []
    
    for seq in data_list:
        processed_seq = [padding_value if item == -1 else item for item in seq]
        all_inputs.append(processed_seq[:-1])
        all_targets.append(processed_seq[1:])
    
    X = torch.tensor(all_inputs, dtype=torch.long)
    y = torch.tensor(all_targets, dtype=torch.long)
    
    X = X.to(device)
    y = y.to(device)
    
    dataset = TensorDataset(X, y)
    data_iter = DataLoader(dataset, batch_size, shuffle=True)
    
    return data_iter

def batch_data_test(data_list, batch_size, padding_value, device=torch.device('cuda')):
    all_inputs = []
    all_targets = []
    
    for seq in data_list:
        processed_seq = [padding_value if item == -1 else item for item in seq]

        all_inputs.append(processed_seq[:-1])
        all_targets.append(processed_seq[1:])
    
    X = torch.tensor(all_inputs, dtype=torch.long)
    y = torch.tensor(all_targets, dtype=torch.long)
    
    dataset = TensorDataset(X, y)
    data_iter = DataLoader(dataset, batch_size, shuffle=False)
    
    return data_iter

def load_partition_data(batch_size,
                        client_num_in_total,
                        data_dir,
                        dataset,
                        padding_value,
                        seq_len,
                        device):
    train_data_num = 0
    test_data_num = 0
    val_data_num = 0
    train_data_local_dict = dict()
    test_data_local_dict = dict()
    val_data_local_dict = dict()
    train_data_local_num_dict = dict()
    train_data_global = list()
    test_data_global = list()
    client_idx = 0

    data, clients = read_data(dataset, data_dir, seq_len, client_num_in_total)

    logging.info("loading data...")

    for client_id in range(client_num_in_total):
        user_train_data_num = len(clients[client_id]['data'][0])
        user_test_data_num = len(clients[client_id]['test_data'])
        user_val_data_num = len(clients[client_id]['val_data'])
        train_data_num += user_train_data_num
        test_data_num += user_test_data_num
        val_data_num += user_val_data_num
        train_data_local_num_dict[client_id] = user_train_data_num

        train_batch = batch_data_train(clients[client_id]['train_data'], batch_size, padding_value)
        test_batch = batch_data_test(clients[client_id]['test_data'], batch_size, padding_value)
        val_batch = batch_data_test(clients[client_id]['val_data'], batch_size, padding_value)

        del clients[client_id]['train_data']
        del clients[client_id]['test_data']
        del clients[client_id]['val_data']

        train_data_local_dict[client_id] = train_batch
        test_data_local_dict[client_id] = test_batch
        val_data_local_dict[client_id] = val_batch
        client_idx += 1

    return clients, train_data_num, [test_data_num, val_data_num], \
            train_data_local_num_dict, train_data_local_dict, [test_data_local_dict, val_data_local_dict]
