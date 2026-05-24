import torch
import torch.nn as nn
import logging
import copy
import json
import time
from model._abstract_model import SequentialRecModel
from model._modules import LayerNorm, FeedForward
from recbole.model.loss import BPRLoss

 
class FRAKP_Model(SequentialRecModel):
    def __init__(self, item_count, vocab_size, max_seq_length, pad_token,
                 candidate_cs=(), alpha_temp=1.0, alpha_reg=0.0):
        super(FRAKP_Model, self).__init__(item_count, vocab_size, max_seq_length, pad_token)
        
        self.n_layers = 2
        self.n_heads = 2
        self.hidden_size = 64 
        self.inner_size = self.hidden_size * 4 
        self.hidden_dropout_prob = 0.5
        self.attn_dropout_prob = 0.5
        self.hidden_act = 'gelu'
        self.layer_norm_eps = 1e-12

        self.initializer_range = 0.02
        self.loss_type = 'CE'
        self.max_seq_length = max_seq_length
        self.n_items = vocab_size
        self.item_count = item_count
        self.pad_token = pad_token

        self.LayerNorm = LayerNorm(self.hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(self.hidden_dropout_prob)

        self.item_encoder = FRAKPEncoder(
            self.max_seq_length, self.hidden_size, self.hidden_dropout_prob, self.n_layers,
            candidate_cs=candidate_cs, alpha_temp=alpha_temp, alpha_reg=alpha_reg
        )

        if self.loss_type == "BPR":
            self.loss_fct = BPRLoss()
        elif self.loss_type == "CE":
            self.loss_fct = nn.CrossEntropyLoss(ignore_index=pad_token)
        else:
            raise NotImplementedError("Make sure 'loss_type' in ['BPR', 'CE']!")
        
        self.apply(self.init_weights)

    def forward(self, item_seq, attention_mask=None, labels=None):
        sequence_emb = self.add_position_embedding(item_seq)
        item_encoded_layers = self.item_encoder(sequence_emb,
                                                output_all_encoded_layers=True,
                                                )

        output = item_encoded_layers[-1]
        output = output[:, -1, :]

        item_embeddings_for_output = self.item_embeddings.weight[0 : self.item_count] 
        logits = torch.matmul(output, item_embeddings_for_output.t())

        if labels is not None:
            loss = self.loss_fct(logits, labels[:, -1]) 
            return loss
        else:
            return logits 
    
    def predict(self, input_ids, attention_mask):
        logits = self.forward(input_ids, attention_mask) 
        return logits

    def generate(self, input_ids, attention_mask, top_k=100):
        with torch.no_grad():
            logits = self.predict(input_ids, attention_mask)
            _, topk_indices = torch.topk(logits, k=top_k, dim=-1)
            return topk_indices


class FRAKPEncoder(nn.Module):
    def __init__(self, max_seq_length, hidden_size, hidden_dropout_prob, num_hidden_layers,
                 candidate_cs=(), alpha_temp=1.0, alpha_reg=0.0):
        super(FRAKPEncoder, self).__init__()
        block = FRAKPBlock(max_seq_length, hidden_size, hidden_dropout_prob,
                             candidate_cs=candidate_cs, alpha_temp=alpha_temp, alpha_reg=alpha_reg)
        self.blocks = nn.ModuleList([copy.deepcopy(block) for _ in range(num_hidden_layers)])

    def forward(self, hidden_states, output_all_encoded_layers=False):
        all_encoder_layers = [hidden_states]
        for layer_module in self.blocks:
            hidden_states = layer_module(hidden_states)
            if output_all_encoded_layers:
                all_encoder_layers.append(hidden_states)
        if not output_all_encoded_layers:
            all_encoder_layers.append(hidden_states)
        return all_encoder_layers

class FRAKPBlock(nn.Module):
    def __init__(self, max_seq_length, hidden_size, hidden_dropout_prob,
                 candidate_cs=(), alpha_temp=1.0, alpha_reg=0.0):
        super(FRAKPBlock, self).__init__()
        self.layer = FRAKPLayer(max_seq_length, hidden_size, hidden_dropout_prob,
                                  candidate_cs=candidate_cs, alpha_temp=alpha_temp, alpha_reg=alpha_reg)
        self.feed_forward = FeedForward(hidden_size, hidden_dropout_prob)

    def forward(self, hidden_states):
        layer_output = self.layer(hidden_states)
        feedforward_output = self.feed_forward(layer_output)
        return feedforward_output

    @torch.no_grad()
    def picked_c(self):
        idx = torch.argmax(self.alpha).item()
        return self.candidate_cs[idx]

    @torch.no_grad()
    def freeze_with_picked_c(self):
        self.fixed_c = self.picked_c()

    


