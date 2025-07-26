import argparse

import datasets
import models

class Config():
    def __init__(self):
        parser = argparse.ArgumentParser(description="Train and test the NCF or TNCF model.")

        parser.add_argument("--model", type=str, default="ncf", help="ncf, tncf (default is ncf)")
        parser.add_argument("--dataset", type=str, default="movielens-100k", help="movielens-100k, movielens-1m (default is movielens-100k)")
        parser.add_argument("--k", type=int, default=10, help="@k for testing (default is 10)")
        parser.add_argument("--seed", type=int, help="seed override")

        args = parser.parse_args()

        self.args = args
        model = args.model
        dataset = args.dataset
        self.k = args.k
        self.seed = args.seed

        self.model = None
        self.dataset = None
        if model == "tncf":
            self.model = models.TNCF
            if (dataset == "movielens-1m"):
                self.dataset = datasets.MovieLens1MTemporal
            else:
                self.dataset = datasets.MovieLens100KTemporal
        else:
            self.model = models.NCF
            if (dataset == "movielens-1m"):
                self.dataset = datasets.MovieLens1M
            else:
                self.dataset = datasets.MovieLens100K
