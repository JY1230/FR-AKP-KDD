import copy
import logging
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import os
from math import sqrt
from collections import OrderedDict
from typing import Dict, List, Tuple, Optional
import gc
from client import Client
from sklearn.decomposition import PCA


class FusionNetwork(nn.Module):
    def __init__(self, 
                input_dim: int,
                client_num: int,
                hidden_dim: int = 256,
                num_layers: int = 3,
                dropout: float = 0.1,
                out_layers: int = 2):  
        super().__init__()
        self.client_num = client_num
        self.input_dim = input_dim
        self.out_layers = out_layers

        layers = []
        current_dim = input_dim
        for _ in range(num_layers - 1):
            layers.extend([
                nn.Linear(current_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            current_dim = hidden_dim

        layers.append(nn.Linear(current_dim, client_num * out_layers))
        self.network = nn.Sequential(*layers)
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
    
    def forward(self, client_features: torch.Tensor) -> torch.Tensor:
        logits = self.network(client_features)                       
        logits = logits.view(self.out_layers, self.client_num)         
        weights = F.softmax(logits, dim=-1)                         
        return weights                                            

class FRAKP(object):
    def __init__(self, dataset, device, args, model_trainer):
        self.device = device
        self.args = args
        [client_data_all, train_data_num, test_data_num,
        train_data_local_num_dict, train_data_local_dict, test_data_local_dict] = dataset
        self.client_all = client_data_all
        self.train_data_num_in_total = train_data_num
        self.test_data_num_in_total = test_data_num[0]
        self.val_data_num_in_total = test_data_num[1]

        self.client_indexes = []
        self.client_list = []
        self.train_data_local_num_dict = train_data_local_num_dict
        self.train_data_local_dict = train_data_local_dict
        self.test_data_local_dict = test_data_local_dict[0]
        self.val_data_local_dict = test_data_local_dict[1]
        
        self.val_recall5 = []
        self.test_recall5 = []
        self.val_ndcg5 = []
        self.test_ndcg5 = []
        self.val_recall10 = []
        self.test_recall10 = []
        self.val_ndcg10 = []
        self.test_ndcg10 = []
        self.search_rounds = int(self.args.comm_round * 0.3)

        self.freq_energy_per_round = {}

        self.model_trainer = model_trainer

        self._setup_clients(train_data_local_num_dict, train_data_local_dict, test_data_local_dict, model_trainer)

        embed_dim = self._init_feature_projection()

        self.fusionnet = FusionNetwork(
            input_dim=embed_dim,
            client_num=self.args.client_num,
            hidden_dim=getattr(self.args, 'fusionnet_hidden_dim', 256),
            num_layers=3,
            dropout=0.1,
            out_layers=2
        ).to(device)

        self.cutoff_table = torch.full(
            (self.args.client_num, 2), fill_value=-1, dtype=torch.long, device=self.device
        )

        self.optimizer = torch.optim.Adam(
            self.fusionnet.parameters(),
            lr=getattr(self.args, 'fusionnet_lr', 1e-3),
        )
        if self.feature_proj is not None:
            self.optimizer.add_param_group({
                'params': self.feature_proj.parameters(),
                'lr': getattr(self.args, 'feature_proj_lr', 1e-3),
            })

        self._client_features_cache = {}
        self._aggregation_weights_cache = {}
        self._cache_valid = False

    def _setup_clients(self, train_data_local_num_dict, train_data_local_dict, test_data_local_dict, model_trainer):
        logging.info("############setup_clients (START)#############")
        for client_idx in range(self.args.client_num):
            c = Client(client_idx, train_data_local_dict[client_idx], test_data_local_dict[0][client_idx], test_data_local_dict[1][client_idx],
                    train_data_local_num_dict[client_idx], self.args, self.device, copy.deepcopy(model_trainer))
            self.client_list.append(c)
        logging.info("############setup_clients (END)#############")
    
    def _get_client_model_params(self, client_id: int) -> Dict:
        return self.client_list[client_id].model_trainer.get_model_params()
    
    def _get_all_client_model_params(self) -> Dict[int, Dict]:
        client_params = {}
        for client_id in range(self.args.client_num):
            client_params[client_id] = self._get_client_model_params(client_id)
        return client_params

    def _invalidate_cache(self):
        self._client_features_cache.clear()
        self._aggregation_weights_cache.clear()
        self._cache_valid = False
    
    def _get_client_features_cached(self, client_id: int) -> torch.Tensor:
        if client_id not in self._client_features_cache or not self._cache_valid:
            self._client_features_cache[client_id] = self._get_client_features(client_id)
        return self._client_features_cache[client_id]
    
    def _get_aggregation_weights_cached(self, client_id: int) -> torch.Tensor:
        if client_id not in self._aggregation_weights_cache or not self._cache_valid:
            client_features = self._get_client_features_cached(client_id)
            self._aggregation_weights_cache[client_id] = self.fusionnet(client_features)
        return self._aggregation_weights_cache[client_id]

    def _batch_compute_freq_gates(self, target_clients: List[int], source_clients: List[int], 
                                 layer_idx: int, gamma: float = 1.0) -> torch.Tensor:
        target_cutoffs = self.cutoff_table[target_clients, layer_idx]
        source_cutoffs = self.cutoff_table[source_clients, layer_idx]
        
        cutoff_diffs = torch.abs(target_cutoffs.unsqueeze(1) - source_cutoffs.unsqueeze(0))
        gates = 1.0 / ((1.0 + cutoff_diffs) ** gamma)
        gates = torch.clamp(gates, min=1e-8)
        
        return gates

    def _batch_personalized_aggregate(self, client_ids: List[int]) -> Dict[int, Dict]:
        if not client_ids:
            return {}

        all_client_params = self._get_all_client_model_params()
        if not all_client_params:
            return {}
        
        available_clients = list(all_client_params.keys())
        available_indices = torch.tensor(available_clients, device=self.device)

        batch_aggregation_weights = []
        for client_id in client_ids:
            weights = self._get_aggregation_weights_cached(client_id)
            batch_aggregation_weights.append(weights)
        batch_aggregation_weights = torch.stack(batch_aggregation_weights, dim=0)  # [B, 2, C]

        freq_gates = {}
        for layer_idx in range(2):
            freq_gates[layer_idx] = self._batch_compute_freq_gates(
                client_ids, available_clients, layer_idx
            )
        
        param_tensors = {}
        param_names = list(all_client_params[available_clients[0]].keys())
        
        for param_name in param_names:
            if self._is_personalizable(param_name):
                param_list = []
                for client_id in available_clients:
                    param_list.append(all_client_params[client_id][param_name])
                param_tensors[param_name] = torch.stack(param_list, dim=0)  # [C, ...]
        
        results = {}
        for batch_idx, target_client_id in enumerate(client_ids):
            aggregated_params = {}
            
            client_weights = batch_aggregation_weights[batch_idx]  # [2, C]
            available_client_weights = client_weights[:, available_indices]  # [2, available_C]

            for layer_idx in range(2):
                layer_weights = available_client_weights[layer_idx]  # [available_C]

                client_freq_gates = freq_gates[layer_idx][batch_idx]  # [available_C]

                final_weights = layer_weights * client_freq_gates
                final_weights = final_weights / (final_weights.sum() + 1e-8)

                for param_name in param_names:
                    param_layer = self._param_layer_idx(param_name)
                    
                    if param_layer == layer_idx and param_name in param_tensors:
                        stacked_params = param_tensors[param_name]  # [C, ...]
                        weights_expanded = final_weights.view(-1, *([1] * (stacked_params.dim() - 1)))
                        aggregated_params[param_name] = torch.sum(stacked_params.to(self.device) * weights_expanded.to(self.device), dim=0)

            avg_layer_weights = client_weights.mean(dim=0)[available_indices]
            avg_freq_gates = (freq_gates[0][batch_idx] + freq_gates[1][batch_idx]) / 2.0
            final_avg_weights = avg_layer_weights * avg_freq_gates
            final_avg_weights = final_avg_weights / (final_avg_weights.sum() + 1e-8)
            
            for param_name in param_names:
                param_layer = self._param_layer_idx(param_name)
                
                if param_layer is None and self._is_personalizable(param_name) and param_name in param_tensors:
                    stacked_params = param_tensors[param_name]
                    weights_expanded = final_avg_weights.view(-1, *([1] * (stacked_params.dim() - 1)))
                    aggregated_params[param_name] = torch.sum(stacked_params.to(self.device) * weights_expanded.to(self.device), dim=0)
            
            results[target_client_id] = aggregated_params
        
        return results

    def _extract_filter_features(self, client_id: int, model_params: Optional[Dict] = None) -> torch.Tensor:
        if model_params is None:
            model_params = self._get_client_model_params(client_id)

        rows = []
        for layer_idx in [0, 1]:
            key = f'item_encoder.blocks.{layer_idx}.layer.complex_weight'
            if key in model_params:
                w = model_params[key].to(self.device)
            else:
                client = self.client_list[client_id]
                w = client.model_trainer.model.item_encoder.blocks[layer_idx].layer.complex_weight.to(self.device)
            w2d = w.squeeze(0).reshape(w.shape[1], -1)
            rows.append(w2d)
        W_i = torch.cat(rows, dim=0)  

        with torch.no_grad():
            centered = W_i - W_i.mean(dim=0, keepdim=True)
            # truncated SVD; singular values are the PCA component magnitudes
            try:
                _, S, _ = torch.linalg.svd(centered, full_matrices=False)
            except Exception:
                _, S, _ = torch.svd(centered)
            d_z = self.pca_dim
            if S.numel() >= d_z:
                z = S[:d_z]
            else:
                z = torch.cat([S, S.new_zeros(d_z - S.numel())])
        return z

    def _init_feature_projection(self):
        self.pca_dim = int(getattr(self.args, 'pca_dim', 16))
        with torch.no_grad():
            probe = self._extract_filter_features(0)
        assert probe.shape == (self.pca_dim,), \
            f"PCA feature shape mismatch: got {tuple(probe.shape)}, expected ({self.pca_dim},)"
        logging.info(f"PCA z_i dimension d_z = {self.pca_dim}")

        proj_dim = int(getattr(self.args, 'feature_proj_dim', 512))
        if proj_dim != self.pca_dim:
            self.feature_proj = nn.Sequential(
                nn.Linear(self.pca_dim, proj_dim),
                nn.LayerNorm(proj_dim),
                nn.ReLU(),
                nn.Dropout(0.1),
            ).to(self.device)
            nn.init.xavier_normal_(self.feature_proj[0].weight)
            nn.init.zeros_(self.feature_proj[0].bias)
        else:
            self.feature_proj = None
        logging.info(f"feature_proj: {self.pca_dim} -> {proj_dim}")
        return proj_dim

    def _get_client_features(self, client_id: int) -> torch.Tensor:
        z = self._extract_filter_features(client_id)
        if self.feature_proj is not None:
            z = self.feature_proj(z)
        return z


    def _read_client_cutoffs(self, client_id: int, model_params: Optional[Dict] = None) -> Tuple[int, int]:
        if model_params is None:
            model_params = self._get_client_model_params(client_id)
        client = self.client_list[client_id]
        cutoffs = []
        for layer_idx in [0, 1]:
            picked_c = client.model_trainer.model.item_encoder.blocks[layer_idx].layer.picked_c()
            if picked_c is not None:
                c = int(picked_c)
            elif f'item_encoder.blocks.{layer_idx}.layer.alpha' in model_params:
                alpha = model_params[f'item_encoder.blocks.{layer_idx}.layer.alpha']
                c = int(torch.argmax(alpha).item())
            else:
                c = 0
            cutoffs.append(c)
        return (cutoffs[0], cutoffs[1])

    def _snapshot_all_cutoffs(self):
        with torch.no_grad():
            for cid in range(self.args.client_num):
                c0, c1 = self._read_client_cutoffs(cid)
                self.cutoff_table[cid, 0] = c0
                self.cutoff_table[cid, 1] = c1

    def _freq_gate(self, target_id: int, source_id: int, layer_idx: int, gamma: float = 1.0) -> float:
        ct = int(self.cutoff_table[target_id, layer_idx].item())
        cs = int(self.cutoff_table[source_id, layer_idx].item())
        g = 1.0 / ((1.0 + abs(ct - cs)) ** gamma)
        return float(max(g, 1e-8))

    def _param_layer_idx(self, name: str) -> Optional[int]:
        if name.startswith('item_encoder.blocks.0.') and ('complex_weight' not in name) and ('.alpha' not in name):
            return 0
        if name.startswith('item_encoder.blocks.1.') and ('complex_weight' not in name) and ('.alpha' not in name):
            return 1
        return None

    def _is_local_only(self, name: str) -> bool:
        return ('complex_weight' in name) or ('.alpha' in name)

    def _is_global_item_embedding(self, name: str) -> bool:
        return name == 'item_embeddings.weight'

    def _is_personalizable(self, name: str) -> bool:
        return (not self._is_local_only(name)) and (not self._is_global_item_embedding(name))
    
      
    def _personalized_aggregate_with_grad(self, target_client_id: int) -> Tuple[Dict, torch.Tensor]:
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        client_features = self._get_client_features(target_client_id)
        layer_aggregation_weights = self.fusionnet(client_features)
        all_client_params = {}
        for cid in range(self.args.client_num):
            client_params = {}
            for name, param in self._get_client_model_params(cid).items():
                if isinstance(param, torch.Tensor):
                    if cid == target_client_id and param.requires_grad:
                        client_params[name] = param.to(self.device) 
                    else:
                        client_params[name] = param.detach().to(self.device) 
                else:
                    client_params[name] = param
            all_client_params[cid] = client_params
        
        if len(all_client_params) == 0:
            return None, None

        aggregated_params = {}
        available_clients = list(all_client_params.keys())
        available_indices = torch.tensor(available_clients, device=self.device)

        for layer_idx in range(2):
            layer_weights = layer_aggregation_weights[layer_idx]
            available_layer_weights = layer_weights[available_indices]

            freq_coeffs = torch.tensor([
                self._freq_gate(target_client_id, client_id, layer_idx) 
                for client_id in available_clients
            ], device=self.device, dtype=torch.float32)

            final_weights = available_layer_weights * freq_coeffs

            final_weights = final_weights / (final_weights.sum() + 1e-8)

            for param_name in all_client_params[available_clients[0]].keys():
                param_layer = self._param_layer_idx(param_name)
                
                if param_layer == layer_idx:
                    param_list = []
                    for client_id in available_clients:
                        param_list.append(all_client_params[client_id][param_name])
                    
                    stacked_params = torch.stack(param_list, dim=0)
                    weights_expanded = final_weights.view(-1, *([1] * (stacked_params.dim() - 1)))
                    aggregated_params[param_name] = torch.sum(stacked_params * weights_expanded, dim=0)

        avg_layer_weights = layer_aggregation_weights.mean(dim=0)
        available_avg_weights = avg_layer_weights[available_indices]
        
        avg_freq_coeffs = torch.tensor([
            (self._freq_gate(target_client_id, client_id, 0) + 
            self._freq_gate(target_client_id, client_id, 1)) / 2.0
            for client_id in available_clients
        ], device=self.device, dtype=torch.float32)
        
        final_avg_weights = available_avg_weights * avg_freq_coeffs
        final_avg_weights = final_avg_weights / (final_avg_weights.sum() + 1e-8)
        
        for param_name in all_client_params[available_clients[0]].keys():
            param_layer = self._param_layer_idx(param_name)
            
            if param_layer is None and self._is_personalizable(param_name):
                param_list = []
                for client_id in available_clients:
                    param_list.append(all_client_params[client_id][param_name])
                
                stacked_params = torch.stack(param_list, dim=0)
                weights_expanded = final_avg_weights.view(-1, *([1] * (stacked_params.dim() - 1)))
                aggregated_params[param_name] = torch.sum(stacked_params * weights_expanded, dim=0)

        del all_client_params
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        return aggregated_params

    def _update_fusionnet_single_client(self, client_id: int, personalized_model: Dict, updated_model: Dict):
        if hasattr(self, 'optimizer'):
            self.optimizer.zero_grad()

        outputs = []
        grad_outputs = []

        for param_name in personalized_model.keys():
            if param_name in updated_model and 'complex_weight' not in param_name and 'alpha' not in param_name:
                personalized_param = personalized_model[param_name]
                updated_param = updated_model[param_name]

                if isinstance(personalized_param, torch.Tensor) and personalized_param.requires_grad:
                    if isinstance(updated_param, torch.Tensor):
                        updated_param_tensor = updated_param.detach().to(self.device)
                    else:
                        updated_param_tensor = torch.as_tensor(updated_param, device=self.device, dtype=personalized_param.dtype)

                    personalized_param_on_device = personalized_param.to(self.device)
                    param_diff = (updated_param_tensor - personalized_param_on_device.detach()).detach()

                    outputs.append(personalized_param_on_device)
                    grad_outputs.append(param_diff)

        all_fusionnet_params = list(self.fusionnet.parameters())
        if self.feature_proj is not None:
            all_fusionnet_params.extend(list(self.feature_proj.parameters()))

        grads = torch.autograd.grad(
            outputs=outputs,
            inputs=all_fusionnet_params,
            grad_outputs=grad_outputs,
            allow_unused=True,
            retain_graph=False,
            create_graph=False
        )

        for p, g in zip(all_fusionnet_params, grads):
            if g is not None:
                p.grad = g.detach()
            else:
                p.grad = None
        self.optimizer.step()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def load_client_model(self, client_idx, model_path):
        model_params = torch.load(model_path)
        client = self.client_list[client_idx] 
        client.model_trainer.set_model_params(model_params)  


    def train(self):
        for round_idx in range(self.args.comm_round + self.search_rounds):
            w_global = self.model_trainer.get_model_params()
            
            logging.info("################Communication round : {}".format(round_idx))

            if round_idx < self.search_rounds:
                self._client_sampling(round_idx, self.args.client_num, self.args.client_num_per_round)#
                w_locals = []

                for idx in self.client_indexes:
                    client = [i for i in self.client_list if i.client_idx == idx][0]
                    
                    w_client_local = client.model_trainer.get_model_params()
                    w_client_temp = copy.deepcopy(w_global)
                    w_client_temp['item_encoder.blocks.0.layer.complex_weight'] = w_client_local['item_encoder.blocks.0.layer.complex_weight']
                    w_client_temp['item_encoder.blocks.1.layer.complex_weight'] = w_client_local['item_encoder.blocks.1.layer.complex_weight']
                    w_client_temp['item_encoder.blocks.0.layer.alpha'] = w_client_local['item_encoder.blocks.0.layer.alpha']
                    w_client_temp['item_encoder.blocks.1.layer.alpha'] = w_client_local['item_encoder.blocks.1.layer.alpha']
                    client.search_best_c(w_client_temp)
                    w_locals.append((client.local_sample_number, client.model_trainer.get_model_params()))
                w_global = self._aggregate(w_locals)

            elif round_idx == self.search_rounds:
                w_locals = []
                self._client_sampling(round_idx, self.args.client_num, self.args.client_num)
                
                for idx in self.client_indexes:
                    client = self.client_list[idx]

                    w_client_local = client.model_trainer.get_model_params()
                    w_client_temp = copy.deepcopy(w_global)
                    w_client_temp['item_encoder.blocks.0.layer.complex_weight'] = w_client_local['item_encoder.blocks.0.layer.complex_weight']
                    w_client_temp['item_encoder.blocks.1.layer.complex_weight'] = w_client_local['item_encoder.blocks.1.layer.complex_weight']
                    client.set_best_c(w_client_temp)
                    final_params = client.model_trainer.get_model_params()
                    w_locals.append((client.local_sample_number, final_params))

                w_global = self._aggregate(w_locals)
                self._snapshot_all_cutoffs()

            elif round_idx > self.search_rounds:     
                w_locals = []

                self._client_sampling(round_idx, self.args.client_num, self.args.client_num_per_round)

                for idx in self.client_indexes:
                    client = self.client_list[idx]
                    
                    personalized_model = self._personalized_aggregate_with_grad(idx)

                    training_model = {}
                    for param_name, param_value in personalized_model.items():
                        training_model[param_name] = param_value

                    w_client_local = client.model_trainer.get_model_params()
                    training_model['item_encoder.blocks.0.layer.complex_weight'] = w_client_local['item_encoder.blocks.0.layer.complex_weight'].requires_grad_(True)
                    training_model['item_encoder.blocks.1.layer.complex_weight'] = w_client_local['item_encoder.blocks.1.layer.complex_weight'].requires_grad_(True)
                    training_model['item_encoder.blocks.0.layer.alpha'] = w_client_local['item_encoder.blocks.0.layer.alpha'].requires_grad_(True)
                    training_model['item_encoder.blocks.1.layer.alpha'] = w_client_local['item_encoder.blocks.1.layer.alpha'].requires_grad_(True)
                    training_model['item_embeddings.weight'] = w_global['item_embeddings.weight'].requires_grad_(True)
                    training_model['position_embeddings.weight'] = w_global['position_embeddings.weight'].requires_grad_(True)

                    updated_model = client.train(training_model)

                    self._update_fusionnet_single_client(idx, personalized_model, updated_model)
                    
                    w_locals.append((client.local_sample_number, updated_model))

                w_global = self._aggregate(w_locals)

                if (round_idx + 1) % 2 == 0:
                    self._local_test_on_all_clients(round_idx, w_global)

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    
    def _client_sampling(self, round_idx, client_num_in_total, client_num_per_round):
        if client_num_in_total == client_num_per_round:
            self.client_indexes = [client_index for client_index in range(client_num_in_total)]
        else:
            num_clients = min(client_num_per_round, client_num_in_total)
            np.random.seed(round_idx)
            self.client_indexes = np.random.choice(range(client_num_in_total), num_clients, replace=False)

    def _aggregate(self, w_locals):
        training_num = 0
        for idx in range(len(w_locals)):
            (sample_num, averaged_params) = w_locals[idx]
            training_num = training_num + sample_num

        averaged_params = copy.deepcopy(w_locals[0][1])

        for k in averaged_params.keys():
            for i in range(0, len(w_locals)):
                local_sample_number, local_model_params = w_locals[i]
                w = local_sample_number / training_num
                if i == 0:
                    averaged_params[k] = local_model_params[k] * w
                else:
                    averaged_params[k] = averaged_params[k] + local_model_params[k] * w

        global_model_params = averaged_params
        self.model_trainer.set_model_params(global_model_params)

        return global_model_params

    def _local_test_on_all_clients(self, round_idx, w_global):
        logging.info("################local_test_on_all_clients : {}".format(round_idx))

        self._cache_valid = True
        
        test_metrics_frakp = {
            'num_samples': [],
            'recall5': [],
            'ndcg5': [],
            'recall10': [],
            'ndcg10': []
        }

        val_metrics_frakp = {
            'num_samples': [],
            'recall5': [],
            'ndcg5': [],
            'recall10': [],
            'ndcg10': []
        }

        client_ids = [client.client_idx for client in self.client_list]
        
        with torch.no_grad():
            batch_aggregated_params = self._batch_personalized_aggregate(client_ids)

            for client in self.client_list:
                client_id = client.client_idx
                
                test_model = batch_aggregated_params[client_id]

                w_client_local = client.model_trainer.get_model_params()
                test_model['item_encoder.blocks.0.layer.complex_weight'] = w_client_local['item_encoder.blocks.0.layer.complex_weight']
                test_model['item_encoder.blocks.1.layer.complex_weight'] = w_client_local['item_encoder.blocks.1.layer.complex_weight']
                test_model['item_encoder.blocks.0.layer.alpha'] = w_client_local['item_encoder.blocks.0.layer.alpha']
                test_model['item_encoder.blocks.1.layer.alpha'] = w_client_local['item_encoder.blocks.1.layer.alpha']
                test_model['item_embeddings.weight'] = w_global['item_embeddings.weight']
                test_model['position_embeddings.weight'] = w_global['position_embeddings.weight']
                
                val_local_metrics_frakp, test_local_metrics_frakp = client.local_test(True, test_model)

                test_metrics_frakp['num_samples'].append(test_local_metrics_frakp['test_total'])
                test_metrics_frakp['recall5'].append(test_local_metrics_frakp['test_recall5'])
                test_metrics_frakp['ndcg5'].append(test_local_metrics_frakp['test_ndcg5'])
                test_metrics_frakp['recall10'].append(test_local_metrics_frakp['test_recall10'])
                test_metrics_frakp['ndcg10'].append(test_local_metrics_frakp['test_ndcg10'])

                val_metrics_frakp['num_samples'].append(val_local_metrics_frakp['val_total'])
                val_metrics_frakp['recall5'].append(val_local_metrics_frakp['val_recall5'])
                val_metrics_frakp['ndcg5'].append(val_local_metrics_frakp['val_ndcg5'])
                val_metrics_frakp['recall10'].append(val_local_metrics_frakp['val_recall10'])
                val_metrics_frakp['ndcg10'].append(val_local_metrics_frakp['val_ndcg10'])

        test_recall5_frakp = sum(test_metrics_frakp['recall5']) / sum(test_metrics_frakp['num_samples'])
        test_ndcg5_frakp = sum(test_metrics_frakp['ndcg5']) / sum(test_metrics_frakp['num_samples'])
        test_recall10_frakp = sum(test_metrics_frakp['recall10']) / sum(test_metrics_frakp['num_samples'])
        test_ndcg10_frakp = sum(test_metrics_frakp['ndcg10']) / sum(test_metrics_frakp['num_samples'])

        val_recall5_frakp = sum(val_metrics_frakp['recall5']) / sum(val_metrics_frakp['num_samples'])
        val_ndcg5_frakp = sum(val_metrics_frakp['ndcg5']) / sum(val_metrics_frakp['num_samples'])
        val_recall10_frakp = sum(val_metrics_frakp['recall10']) / sum(val_metrics_frakp['num_samples'])
        val_ndcg10_frakp = sum(val_metrics_frakp['ndcg10']) / sum(val_metrics_frakp['num_samples'])

        
