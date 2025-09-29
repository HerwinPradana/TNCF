import argparse
import numpy as np
import random
import torch

import datasets
import models

class Config():
    def __init__(self):
        parser = argparse.ArgumentParser(description="Train and test the NCF or TNCF model.")

        parser.add_argument("--model", type=str, default="ncf", help="ncf, tncf (default is ncf)")
        parser.add_argument("--dataset", type=str, default="movielens-100k", help="movielens-100k, movielens-1m, foursquare-tokyo (default is movielens-100k)")
        parser.add_argument("--k", type=int, default=10, help="@k for testing (default is 10)")
        parser.add_argument("--seed", type=int, help="seed override")
        parser.add_argument("--checkpoint", type=int, help="experiment number which checkpoint you want to load")

        self.args = parser.parse_args()

        model = self.args.model
        dataset = self.args.dataset
        self.model = None
        self.dataset = None
        if model == "mf" or model == "ncf":
            if model == "mf":
                self.model = models.MF
            else:
                self.model = models.NCF

            if (dataset == "movielens-1m"):
                self.dataset = datasets.MovieLens1M
            elif (dataset == "foursquare-tokyo"):
                self.dataset = datasets.FoursquareTokyo
            else:
                self.dataset = datasets.MovieLens100K
        else:
            if model == "tncf-hod":
                self.model = models.TNCFHOD
            elif model == "tncf-dow":
                self.model = models.TNCFDOW
            elif model == "tncf-dom":
                self.model = models.TNCFDOM
            else:
                self.model = models.TNCF

            if (dataset == "movielens-1m"):
                self.dataset = datasets.MovieLens1MTemporal
            elif (dataset == "foursquare-tokyo"):
                self.dataset = datasets.FoursquareTokyoTemporal
            else:
                self.dataset = datasets.MovieLens100KTemporal

        self.k = self.args.k
        self.seed = self.args.seed if self.args.seed is not None else random.randint(0, 2**32 - 1)

        self.checkpoint = f"runs/{self.dataset().name}_{model}_experiment_{self.args.checkpoint}/checkpoint.pth" if self.args.checkpoint is not None else None

        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
