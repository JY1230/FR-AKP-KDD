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
                 candidate_cs, alpha_temp=1.0, alpha_reg=0.0):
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
                 candidate_cs, alpha_temp=1.0, alpha_reg=0.0):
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
                 candidate_cs, alpha_temp=1.0, alpha_reg=0.0):
        super(FRAKPBlock, self).__init__()
        self.layer = FRAKPLayer(max_seq_length, hidden_size, hidden_dropout_prob,
                                  candidate_cs=candidate_cs, alpha_temp=alpha_temp, alpha_reg=alpha_reg)
        self.feed_forward = FeedForward(hidden_size, hidden_dropout_prob)

    def forward(self, hidden_states):
        layer_output = self.layer(hidden_states)
        feedforward_output = self.feed_forward(layer_output)
        return feedforward_output



class FRAKPLayer(nn.Module):
    def __init__(self, max_seq_length, hidden_size, hidden_dropout_prob,
                 candidate_cs, alpha_temp=1.0, alpha_reg=0.0):
        super(FRAKPLayer, self).__init__()
        self.complex_weight = nn.Parameter(
            torch.randn(1, max_seq_length//2 + 1, hidden_size, 2, dtype=torch.float32) * 0.02
        )
        self.out_dropout = nn.Dropout(hidden_dropout_prob)
        self.LayerNorm = LayerNorm(hidden_size, eps=1e-12)

        self.candidate_cs = tuple(int(c) for c in candidate_cs)
        self.M = len(self.candidate_cs)
        self.alpha = nn.Parameter(torch.zeros(self.M))  
        self.alpha_temp = alpha_temp               
        self.alpha_reg = alpha_reg                     
        self.fixed_c = None                         

    def _lowpass_mask(self, freq_len, c, device):
        mask = torch.zeros(freq_len, device=device)
        mask[:min(c, freq_len)] = 1.0
        return mask.view(1, freq_len, 1)

    def forward(self, input_tensor):
        batch, seq_len, hidden = input_tensor.shape
        device = input_tensor.device

        x_fft = torch.fft.rfft(input_tensor, dim=1, norm='ortho') 
        freq_len = x_fft.size(1)
        weight = torch.view_as_complex(self.complex_weight) 

        if self.fixed_c is not None:
            mask = self._lowpass_mask(freq_len, self.fixed_c, device)
            x_c = x_fft * mask * weight
            out = torch.fft.irfft(x_c, n=seq_len, dim=1, norm='ortho')
            hidden_states = self.out_dropout(out) + input_tensor
            return self.LayerNorm(hidden_states)

        candidate_outputs = []

        for c in self.candidate_cs:
            mask = self._lowpass_mask(freq_len, c, device)   
            x_c = x_fft * mask * weight
            y_c = torch.fft.irfft(x_c, n=seq_len, dim=1, norm='ortho') 
            candidate_outputs.append(y_c)


        Y = torch.stack(candidate_outputs, dim=0)                   
        probs = torch.softmax(self.alpha / max(self.alpha_temp, 1e-6), dim=0)  
        out = torch.sum(probs.view(self.M,1,1,1) * Y, dim=0)      

        hidden_states = self.out_dropout(out) + input_tensor
        hidden_states = self.LayerNorm(hidden_states)

        self._arch_reg = 0.0
        if self.alpha_reg > 0:
            self._arch_reg = self.alpha_reg * (-(probs * (probs.clamp_min(1e-8)).log()).sum())
        return hidden_states

    @torch.no_grad()
    def picked_c(self):
        idx = torch.argmax(self.alpha).item()
        return self.candidate_cs[idx]

    @torch.no_grad()
    def freeze_with_picked_c(self):
        self.fixed_c = self.picked_c()

    
