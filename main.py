import argparse
import logging
import os
import random
import sys
import datetime
import numpy as np
import torch
import json

sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "../../../")))

from data_loader import load_partition_data
from model.frakp_model import FRAKP_Model
from frakp_api import FRAKP
from trainer.my_model_trainer_frakp import MyModelTrainer as MyModelTrainerCLS


import warnings

warnings.filterwarnings('ignore')

def prepare():
    parser = argparse.ArgumentParser()

    parser.add_argument('--model', type=str, default='FRAKP', metavar='N',
                        help='neural network used in training')

    parser.add_argument('--dataset', type=str, default='movielens100k', metavar='N',
                        help='dataset used for training')

    parser.add_argument('--data_dir', type=str, default='',
                        help='data directory')

    parser.add_argument('--batch_size', type=int, default=256, metavar='N',
                        help='input batch size for training')

    parser.add_argument('--lr', type=float, default=0.001, metavar='LR',
                        help='learning rate')

    parser.add_argument('--wd', help='weight decay parameter;', type=float, default=0.0)

    parser.add_argument('--client_num', type=int, default=943, metavar='NN',
                        help='number of workers in a distributed cluster')
    
    parser.add_argument('--padding_value', type=float, default=1682, metavar='LR',
                        help='padding_value')
    
    parser.add_argument('--max_seq_length', type=float, default=50, metavar='LR',
                        help='max_seq_length')

    parser.add_argument('--client_num_per_round', type=int, default=100, metavar='NN',
                        help='number of workers')

    parser.add_argument('--hidden_dim', type=int, default=64, metavar='NN',
                        help='number of workers')

    parser.add_argument('--baseline', default="SASRec",
                        help='Training model')

    parser.add_argument('--comm_round', type=int, default=100,
                        help='how many round of communications we should use')

    parser.add_argument('--gpu', type=int, default=0,
                        help='gpu')

    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--epoch', type=int, default=5)

    parser.add_argument('--candidate_cs', type=str, default='2,4,8,12,16,20,24',
                        help='comma-separated cutoff candidates for adaptive frequency search')
    parser.add_argument('--pca_dim', type=int, default=16,
                        help='d_z in paper Eq.(13); dimensionality of PCA-reduced filter representation')
    parser.add_argument('--feature_proj_dim', type=int, default=512,
                        help='dim of MLP that lifts z_i to fusion input; set equal to --pca_dim to disable')
    parser.add_argument('--alpha_temp', type=float, default=1.0,
                        help='softmax temperature for architecture parameter alpha')
    parser.add_argument('--alpha_reg', type=float, default=0.0,
                        help='entropy regularization coefficient on alpha')
    args = parser.parse_args()

    args.candidate_cs = tuple(int(c.strip()) for c in args.candidate_cs.split(',') if c.strip())

    config = vars(args)
    return args, config


def load_data(args, dataset_name, device):
    logging.info("load_data. dataset_name = %s" % dataset_name)
    client_data_all, train_data_num, test_data_num, \
    train_data_local_num_dict, train_data_local_dict, test_data_local_dict\
    = load_partition_data(args.batch_size, args.client_num, args.data_dir, dataset_name, args.padding_value, args.max_seq_length, device)

    dataset = [client_data_all, train_data_num, test_data_num,
               train_data_local_num_dict, train_data_local_dict, test_data_local_dict]

    return dataset

def create_model(args, dataset_name, model_name, hidden_dim):
    logging.info("create_model. model_name = %s, hidden_dim = %s" % (model_name, hidden_dim))
    model = None
    if model_name == "FRAKP":
        model = FRAKP_Model(item_count=args.padding_value, vocab_size=args.padding_value+1,
                            max_seq_length=args.max_seq_length, pad_token=args.padding_value,
                            candidate_cs=args.candidate_cs,
                            alpha_temp=args.alpha_temp,
                            alpha_reg=args.alpha_reg)

    logging.info(model)
    return model


if __name__ == "__main__":
    logging.basicConfig()
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    args, config = prepare()

    logger.info(args)
    device = torch.device("cuda:" + str(args.gpu) if torch.cuda.is_available() else "cpu")
    logger.info(device)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True

    dataset = load_data(args, args.dataset, device)
    model = create_model(args, dataset_name=args.dataset, model_name=args.model, hidden_dim=args.hidden_dim)

    model_trainer = MyModelTrainerCLS(model, args, config)

    FRAKP_API = FRAKP(dataset, device, args, model_trainer)
    FRAKP_API.train()


