import logging
import traceback
import copy
import torch
import os.path
import json
import time
import tqdm
import random
import math
from torch import nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from trainer.model_trainer import ModelTrainer
from torch.utils.data import DataLoader, TensorDataset
import traceback
from torch.nn.utils import stateless


class MyModelTrainer(ModelTrainer):
    def __init__(self, model, args, config):
        self.model = model
        self.id = 0
        self.args = args
        self.config = config
        self.epoch = config['epoch']
        self.lr = config['lr']
        self.wd = config['wd']
        self.padding_value = config['padding_value']

    def get_model_params(self):
        return {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}

    def set_model_params(self, model_parameters):
        self.model.load_state_dict(model_parameters)

    def _replace_model_weights(self, model, new_weights_dict, is_arch_param=False):
        for name, param in model.named_parameters():
            if (("alpha" in name) == is_arch_param) and param.requires_grad:
                if name in new_weights_dict:
                    param.data.copy_(new_weights_dict[name])

    def _restore_model_weights(self, model, original_weights_dict, is_arch_param=False):
        for name, param in model.named_parameters():
            if (("alpha" in name) == is_arch_param) and param.requires_grad:
                if name in original_weights_dict:
                    param.data.copy_(original_weights_dict[name])

    def _freeze_weights_grad(self, model, freeze=True):
        for name, param in model.named_parameters():
            if "alpha" not in name:
                param.requires_grad = not freeze
    
    def compute_regularization_loss(self, model, global_params, mu=0.01):
        prox_loss = 0.0
        
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue

            if name in global_params and "item_embeddings" in name:
                prox_loss += ((param - global_params[name]) ** 2).sum()

        total_reg = (mu/2) * prox_loss
        return total_reg

    def _split_arch_and_weight_params(self):
        arch_params = []
        weight_params = []
        for name, p in self.model.named_parameters():
            if "alpha" in name:
                arch_params.append(p)
            else:
                weight_params.append(p)
        return arch_params, weight_params

    def train(self, data_loader, device, args, global_model_params=None):
        try:
            model = self.model
            model.to(device)
            model.train()

            optimizer = torch.optim.Adam(model.parameters(), lr=self.lr, betas=(0.9, 0.999),
                                         eps=1e-8, weight_decay=self.wd, amsgrad=False)

            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,
                                                                   mode="min",
                                                                   factor=0.2,
                                                                   patience=2)

            epoch_loss = []

            if global_model_params is not None:
                global_params = {name: param.clone().detach().to(device) 
                                for name, param in global_model_params.items()}

            for epoch in range(getattr(args, "epoch", self.epoch)):
                batch_loss = []
                model.train()
                for batch_x, batch_y in data_loader:
                    attention_matrices = 1*(batch_x != self.padding_value)
                    input_sequences = batch_x.to(device)
                    attention_matrix = attention_matrices.to(device)
                    labels = batch_y.to(device)

                    optimizer.zero_grad()
                    loss = model(input_sequences, attention_matrix, labels)
                    reg_loss = self.compute_regularization_loss(model, global_params,
                                                        mu=0.01)

                    loss = loss + reg_loss

                    loss.backward()
                    batch_loss.append(loss.item())
                    optimizer.step()

                avg_loss = sum(batch_loss) / max(1, len(batch_loss))
                epoch_loss.append(avg_loss)
                scheduler.step(sum(epoch_loss) / len(epoch_loss))

                logging.info(f"[Train] epoch {epoch+1}/{getattr(args,'epoch',self.epoch)} loss={avg_loss:.6f}")

        except Exception as e:
            logging.error(traceback.format_exc())


    def train_search(self, train_loader, val_loader, device, args, global_model_params=None, 
                    arch_lr_ratio=0.1, xi=0.01, verbose=True):
        try:
            model = self.model.to(device)
            model.train()

            arch_params, weight_params = self._split_arch_and_weight_params()
            
            opt_w = torch.optim.Adam(weight_params, lr=self.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=self.wd)
            opt_a = torch.optim.Adam(arch_params, lr=self.lr * arch_lr_ratio, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)

            sched_w = torch.optim.lr_scheduler.ReduceLROnPlateau(opt_w, mode="min", factor=0.2, patience=2)
            train_iter = iter(train_loader)

            if global_model_params is not None:
                global_params = {name: param.clone().detach().to(device) 
                                for name, param in global_model_params.items()}

            for epoch in range(getattr(args, "epoch", self.epoch)):
                batch_losses = []
                try:
                    unrolled_train_x, unrolled_train_y = next(train_iter)
                except StopIteration:
                    train_iter = iter(train_loader)
                    unrolled_train_x, unrolled_train_y = next(train_iter)
                
                unrolled_train_x = unrolled_train_x.to(device)
                unrolled_train_attn = (1 * (unrolled_train_x != self.padding_value)).to(device)
                unrolled_train_y = unrolled_train_y.to(device)

                model.zero_grad()
                train_loss = model(unrolled_train_x, unrolled_train_attn, unrolled_train_y)
                train_loss.backward()

                train_gradients = {}
                for name, param in model.named_parameters():
                    if "alpha" not in name and param.requires_grad and param.grad is not None:
                        train_gradients[name] = param.grad.clone()

                effective_weights = {}
                for name, param in model.named_parameters():
                    if "alpha" not in name and param.requires_grad:
                        if name in train_gradients:
                            effective_weights[name] = param.data - xi * train_gradients[name]
                        else:
                            effective_weights[name] = param.data.clone()

                opt_a.zero_grad()
                total_val_loss = 0.0
                total_val_loss_with_grad = 0.0
                val_count = 0

                with torch.no_grad():
                    for name, param in model.named_parameters():
                        if "alpha" not in name:
                            param.requires_grad = False

                for val_x, val_y in val_loader:
                    val_x = val_x.to(device)
                    val_attention = (1 * (val_x != self.padding_value)).to(device)
                    val_y = val_y.to(device)

                    val_loss = torch.nn.utils.stateless.functional_call(
                        model,
                        effective_weights,
                        (val_x, val_attention, val_y)
                    )

                    total_val_loss += val_loss.item() * val_x.size(0)
                    total_val_loss_with_grad = total_val_loss_with_grad + val_loss * val_x.size(0)
                    val_count += val_x.size(0)

                avg_val_loss = total_val_loss / val_count
                avg_val_loss_with_grad = total_val_loss_with_grad / val_count

                arch_reg = 0.0
                for m in model.modules():
                    if hasattr(m, "_arch_reg"):
                        if isinstance(m._arch_reg, (int, float)):
                            arch_reg += m._arch_reg
                        else:
                            arch_reg += float(m._arch_reg.detach().item())

                loss_a = avg_val_loss_with_grad + arch_reg
                loss_a.backward()

                with torch.no_grad():
                    for name, param in model.named_parameters():
                        if "alpha" not in name:
                            param.requires_grad = True

                opt_a.step()

                model.zero_grad()
                num_batches = len(train_loader)
                sample_size = min(5, num_batches) 
                sample_indices = random.sample(range(num_batches), sample_size)

                for i, (train_x, train_y) in enumerate(train_loader):
                    if i not in sample_indices:
                        continue 
                    train_x = train_x.to(device)
                    train_attention = (1 * (train_x != self.padding_value)).to(device)
                    train_y = train_y.to(device)

                    opt_w.zero_grad()
                    loss_w = model(train_x, train_attention, train_y)
                    reg_loss = self.compute_regularization_loss(model, global_params,
                                                        mu=0.01,
                                                        lambda_smooth=0.01,
                                                        lambda_entropy=0.01)
                    loss_w = loss_w + reg_loss
                    loss_w.backward()
                    opt_w.step()
                    batch_losses.append(loss_w.item())

                mean_loss = sum(batch_losses) / len(batch_losses)
                sched_w.step(mean_loss)

        except Exception as e:
            logging.error(traceback.format_exc())


    def freeze_architecture(self):
        try:
            for m in self.model.modules():
                if hasattr(m, "picked_c") and hasattr(m, "freeze_with_picked_c"):
                    try:
                        picked = m.picked_c()
                        m.freeze_with_picked_c()
                        logging.info(f"Freeze layer {m.__class__.__name__} to c={picked}")
                    except Exception as e:
                        logging.warning(f"Failed to freeze layer {m}: {e}")
        except Exception as e:
            logging.error(traceback.format_exc())
    
    def set_c(self, c_value: int):
        try:
            for m in self.model.modules():
                if isinstance(m, torch.nn.Module) and hasattr(m, "candidate_cs"):
                    if hasattr(m, "fixed_c"):
                        m.fixed_c = int(c_value)
        except Exception:
            logging.error(traceback.format_exc())

    def calculate_recall_at_k(self, recommendations, ground_truth, k=5):
        recall = 0
        for rec, gt in zip(recommendations, ground_truth):
            hits = len(set(rec[:k]) & set(gt))
            recall += hits
        return recall

    def calculate_ndcg_at_k(self, recommendations, ground_truth, k=5):
        ndcg = 0
        for rec, gt in zip(recommendations, ground_truth):
            actual_relevance = [1 if item in gt else 0 for item in rec[:k]]
            dcg = sum(rel / np.log2(i + 2) for i, rel in enumerate(actual_relevance))
            ideal_relevance = [1] * min(len(gt), k)
            idcg = sum(rel / np.log2(i + 2) for i, rel in enumerate(ideal_relevance))
            ndcg += dcg / idcg if idcg > 0 else 0
        return ndcg

    def test(self, data_loader, device, args):
        model = self.model
        model.to(device)
        model.eval()
        metrics = {
            'test_recall5': 0,
            'test_ndcg5': 0,
            'test_recall10': 0,
            'test_ndcg10': 0,
            'test_total': 0,
        }

        with torch.no_grad():
            for batch_x, label in data_loader:
                batch_x = batch_x.to(device)
                attention_matrices = 1 * (batch_x != self.padding_value)
                label = label[:, -1].to(device)

                topk_preds = model.generate(batch_x, attention_matrices, top_k=100)
                metrics['test_recall5'] += self.calculate_recall_at_k(topk_preds.tolist(), label.unsqueeze(1).tolist())
                metrics['test_ndcg5'] += self.calculate_ndcg_at_k(topk_preds.tolist(), label.unsqueeze(1).tolist())
                metrics['test_recall10'] += self.calculate_recall_at_k(topk_preds.tolist(), label.unsqueeze(1).tolist(), 10)
                metrics['test_ndcg10'] += self.calculate_ndcg_at_k(topk_preds.tolist(), label.unsqueeze(1).tolist(), 10)
                metrics['test_total'] += 1
        
        torch.cuda.empty_cache()
        model.cpu() 
        return metrics
