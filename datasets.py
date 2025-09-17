import torch
from torch.utils.data import Dataset, DataLoader
from sklearn import preprocessing
from sklearn import model_selection
import pandas as pd
import numpy as np

class MovieLensDataset(Dataset):
    def __init__(self, users, movies, ratings):
        self.users = users
        self.movies = movies
        self.ratings = ratings

    def __len__(self):
        return len(self.users)

    def __getitem__(self, index):
        users = self.users[index]
        movies = self.movies[index]
        ratings = self.ratings[index]

        return {
            "users": torch.tensor(users, dtype=torch.long),
            "movies": torch.tensor(movies, dtype=torch.long),
            "ratings": torch.tensor(ratings, dtype=torch.float)
        }

class MovieLens100K():
    def __init__(self):
        self.name = "movielens-100k"
        self.df = pd.read_csv("data/movielens-100k/ratings.csv")

        self.user_encoder = preprocessing.LabelEncoder()
        self.movie_encoder = preprocessing.LabelEncoder()
        self.df.userId = self.user_encoder.fit_transform(self.df.userId.values)
        self.df.movieId = self.movie_encoder.fit_transform(self.df.movieId.values)

        train_df, val_df = model_selection.train_test_split(self.df, test_size=0.1, random_state=3, stratify=self.df.rating.values)

        self.train_set = MovieLensDataset(users=train_df.userId.values, movies=train_df.movieId.values, ratings=train_df.rating.values)
        self.train_loader = DataLoader(self.train_set, batch_size=32, shuffle=True, num_workers=8)

        self.val_set = MovieLensDataset(users=val_df.userId.values, movies=val_df.movieId.values, ratings=val_df.rating.values)
        self.val_loader = DataLoader(self.val_set, batch_size=32, shuffle=True, num_workers=8)

class MovieLens1M():
    def __init__(self):
        self.name = "movielens-1m"
        #self.df = pd.read_csv("data/movielens-1m/ratings.dat", delimiter="::", engine='python')
        # The original dataset is in a .dat format and doesn't have a header.
        # We converted it to a .csv file and added a header for consistency with the 100k version. No values were changed.
        self.df = pd.read_csv("data/movielens-1m/ratings.csv")

        self.user_encoder = preprocessing.LabelEncoder()
        self.movie_encoder = preprocessing.LabelEncoder()
        self.df.userId = self.user_encoder.fit_transform(self.df.userId.values)
        self.df.movieId = self.movie_encoder.fit_transform(self.df.movieId.values)

        train_df, val_df = model_selection.train_test_split(self.df, test_size=0.1, random_state=3, stratify=self.df.rating.values)

        self.train_set = MovieLensDataset(users=train_df.userId.values, movies=train_df.movieId.values, ratings=train_df.rating.values)
        self.train_loader = DataLoader(self.train_set, batch_size=32, shuffle=True, num_workers=8)

        self.val_set = MovieLensDataset(users=val_df.userId.values, movies=val_df.movieId.values, ratings=val_df.rating.values)
        self.val_loader = DataLoader(self.val_set, batch_size=32, shuffle=True, num_workers=8)

class MovieLensDatasetTemporal(Dataset):
    def __init__(self, users, movies, ratings, hods, dows, doms):
        self.users = users
        self.movies = movies
        self.ratings = ratings
        self.hods = hods
        self.dows = dows
        self.doms = doms

    def __len__(self):
        return len(self.users)

    def __getitem__(self, index):
        users = self.users[index]
        movies = self.movies[index]
        ratings = self.ratings[index]
        hods = self.hods[index]
        dows = self.dows[index]
        doms = self.doms[index]

        return {
            "users": torch.tensor(users, dtype=torch.long),
            "movies": torch.tensor(movies, dtype=torch.long),
            "ratings": torch.tensor(ratings, dtype=torch.float),
            "hods": torch.tensor(hods, dtype=torch.long),
            "dows": torch.tensor(dows, dtype=torch.long),
            "doms": torch.tensor(doms, dtype=torch.long)
        }

class MovieLens100KTemporal():
    def __init__(self):
        self.name = "movielens-100k-temporal"
        self.df = pd.read_csv("data/movielens-100k/ratings_temporal.csv")

        self.user_encoder = preprocessing.LabelEncoder()
        self.movie_encoder = preprocessing.LabelEncoder()
        self.df.userId = self.user_encoder.fit_transform(self.df.userId.values)
        self.df.movieId = self.movie_encoder.fit_transform(self.df.movieId.values)

        self.df.hod = self.df.hod.astype(int)
        self.df.dow = self.df.dow.astype(int)
        self.df.dom = self.df.dom.astype(int) - 1 # Shift to 0-based index

        train_df, val_df = model_selection.train_test_split(self.df, test_size=0.1, random_state=3, stratify=self.df.rating.values)

        self.train_set = MovieLensDatasetTemporal(users=train_df.userId.values, movies=train_df.movieId.values, ratings=train_df.rating.values, hods=train_df.hod.values, dows=train_df.dow.values, doms=train_df.dom.values)
        self.train_loader = DataLoader(self.train_set, batch_size=32, shuffle=True, num_workers=8)

        self.val_set = MovieLensDatasetTemporal(users=val_df.userId.values, movies=val_df.movieId.values, ratings=val_df.rating.values, hods=val_df.hod.values, dows=val_df.dow.values, doms=val_df.dom.values)
        self.val_loader = DataLoader(self.val_set, batch_size=32, shuffle=True, num_workers=8)

class MovieLens1MTemporal():
    def __init__(self):
        self.name = "movielens-1m-temporal"
        self.df = pd.read_csv("data/movielens-1m/ratings_temporal.csv")

        self.user_encoder = preprocessing.LabelEncoder()
        self.movie_encoder = preprocessing.LabelEncoder()
        self.df.userId = self.user_encoder.fit_transform(self.df.userId.values)
        self.df.movieId = self.movie_encoder.fit_transform(self.df.movieId.values)

        self.df.hod = self.df.hod.astype(int)
        self.df.dow = self.df.dow.astype(int)
        self.df.dom = self.df.dom.astype(int) - 1 # Shift to 0-based index

        train_df, val_df = model_selection.train_test_split(self.df, test_size=0.1, random_state=3, stratify=self.df.rating.values)

        self.train_set = MovieLensDatasetTemporal(users=train_df.userId.values, movies=train_df.movieId.values, ratings=train_df.rating.values, hods=train_df.hod.values, dows=train_df.dow.values, doms=train_df.dom.values)
        self.train_loader = DataLoader(self.train_set, batch_size=32, shuffle=True, num_workers=8)

        self.val_set = MovieLensDatasetTemporal(users=val_df.userId.values, movies=val_df.movieId.values, ratings=val_df.rating.values, hods=val_df.hod.values, dows=val_df.dow.values, doms=val_df.dom.values)
        self.val_loader = DataLoader(self.val_set, batch_size=32, shuffle=True, num_workers=8)

class FoursquareDataset(Dataset):
    def __init__(self, users, movies, ratings):
        self.users = users
        self.movies = movies
        self.ratings = ratings

    def __len__(self):
        return len(self.users)

    def __getitem__(self, index):
        users = self.users[index]
        movies = self.movies[index]
        ratings = self.ratings[index]

        return {
            "users": torch.tensor(users, dtype=torch.long),
            "movies": torch.tensor(movies, dtype=torch.long),
            "ratings": torch.tensor(ratings, dtype=torch.float)
        }

class FoursquareTokyo():
    def __init__(self):
        self.name = "foursquare-tokyo"
        self.df = pd.read_csv("data/foursquare_tsmc2014/dataset_TSMC2014_TKY.txt")

        self.user_encoder = preprocessing.LabelEncoder()
        self.venue_encoder = preprocessing.LabelEncoder()
        self.df.userId = self.user_encoder.fit_transform(self.df.userId.values)
        self.df.venueId = self.venue_encoder.fit_transform(self.df.venueId.values)

        train_df, val_df = model_selection.train_test_split(self.df, test_size=0.1, random_state=3, stratify=self.df.rating.values)

        self.train_set = FoursquareDataset(users=train_df.userId.values, movies=train_df.movieId.values, ratings=train_df.rating.values)
        self.train_loader = DataLoader(self.train_set, batch_size=32, shuffle=True, num_workers=8)

        self.val_set = FoursquareDataset(users=val_df.userId.values, movies=val_df.movieId.values, ratings=val_df.rating.values)
        self.val_loader = DataLoader(self.val_set, batch_size=32, shuffle=True, num_workers=8)

class FoursquareTokyoDatasetTemporal(Dataset):
    def __init__(self, users, movies, ratings, hods, dows, doms):
        self.users = users
        self.movies = movies
        self.ratings = ratings
        self.hods = hods
        self.dows = dows
        self.doms = doms

    def __len__(self):
        return len(self.users)

    def __getitem__(self, index):
        users = self.users[index]
        movies = self.movies[index]
        ratings = self.ratings[index]
        hods = self.hods[index]
        dows = self.dows[index]
        doms = self.doms[index]

        return {
            "users": torch.tensor(users, dtype=torch.long),
            "movies": torch.tensor(movies, dtype=torch.long),
            "ratings": torch.tensor(ratings, dtype=torch.float),
            "hods": torch.tensor(hods, dtype=torch.long),
            "dows": torch.tensor(dows, dtype=torch.long),
            "doms": torch.tensor(doms, dtype=torch.long)
        }

class FoursquareTokyoTemporal():
    def __init__(self):
        self.name = "foursquare-tokyo-temporal"
        self.df = pd.read_csv("data/foursquare_tsmc2014/tokyo_temporal.txt")

        self.user_encoder = preprocessing.LabelEncoder()
        self.venue_encoder = preprocessing.LabelEncoder()
        self.df.userId = self.user_encoder.fit_transform(self.df.userId.values)
        self.df.venueId = self.venue_encoder.fit_transform(self.df.venueId.values)

        self.df.hod = self.df.hod.astype(int)
        self.df.dow = self.df.dow.astype(int)
        self.df.dom = self.df.dom.astype(int) - 1 # Shift to 0-based index

        train_df, val_df = model_selection.train_test_split(self.df, test_size=0.1, random_state=3, stratify=self.df.rating.values)

        self.train_set = MovieLensDatasetTemporal(users=train_df.userId.values, movies=train_df.movieId.values, ratings=train_df.rating.values, hods=train_df.hod.values, dows=train_df.dow.values, doms=train_df.dom.values)
        self.train_loader = DataLoader(self.train_set, batch_size=32, shuffle=True, num_workers=8)

        self.val_set = MovieLensDatasetTemporal(users=val_df.userId.values, movies=val_df.movieId.values, ratings=val_df.rating.values, hods=val_df.hod.values, dows=val_df.dow.values, doms=val_df.dom.values)
        self.val_loader = DataLoader(self.val_set, batch_size=32, shuffle=True, num_workers=8)
