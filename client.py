import logging
import numpy as np
from numpy import dot
from numpy.linalg import norm
import torch
import torch.nn.functional as F
import copy


class Client:
    def __init__(self, client_idx, local_training_data, local_test_data, local_val_data, local_sample_number, args, device,
                model_trainer):
        self.client_idx = client_idx
        self.local_training_data = local_training_data
        self.local_test_data = local_test_data
        self.local_val_data = local_val_data
        self.local_sample_number = local_sample_number
        self.args = args
        self.device = device
        self.model_trainer = model_trainer
        self.id = 0
        self.best_c = None  
    
    def search_best_c(self, w_global):
        logging.info(f"Client {self.client_idx}: searching best c ...")
        self.model_trainer.set_model_params(w_global)
        self.model_trainer.train_search(self.local_training_data, self.local_val_data, self.device, self.args, w_global)
    
    def set_best_c(self, w_global):
        picked = []
        for m in self.model_trainer.model.modules():
            if hasattr(m, "picked_c"):
                picked.append(m.picked_c())
        self.best_c = picked
        self.model_trainer.freeze_architecture()
        logging.info(f"Client {self.client_idx}: freeze architecture with c={picked}")


    def train(self, w_global):
        self.model_trainer.id = self.client_idx
        self.model_trainer.set_model_params(w_global)
        
        self.model_trainer.train(self.local_training_data, self.device, self.args, w_global)
        weights = self.model_trainer.get_model_params()
        return weights

    def local_test(self, b_use_test_dataset, w_global):
        if b_use_test_dataset:
            test_data = self.local_test_data
            val_data = self.local_val_data
        else:
            test_data = self.local_training_data
        self.model_trainer.set_model_params(w_global)
        metrics_val = self.model_trainer.val(val_data, self.device, self.args)
        metrics = self.model_trainer.test(test_data, self.device, self.args)
        return metrics_val, metrics