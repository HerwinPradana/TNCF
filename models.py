import torch
import torch.nn as nn
import torch.nn.functional as F

class MF(nn.Module):
    def __init__(self, num_users, num_movies, embedding_size=64):
        super(MF, self).__init__()
        self.name = "mf"
        self.user_embedding = nn.Embedding(num_users, embedding_size)
        self.movie_embedding = nn.Embedding(num_movies, embedding_size)

    def forward(self, users, movies):
        user_emb = self.user_embedding(users)
        movie_emb = self.movie_embedding(movies)
        return (user_emb * movie_emb).sum(dim=1, keepdim=True)

class NCF(nn.Module):
    def __init__(self, num_users, num_movies, embedding_size=64, hidden_dim=128, dropout_rate=0.1):
        super(NCF, self).__init__()
        self.name = "ncf"
        self.num_users = num_users
        self.num_movies = num_movies
        self.embedding_size = embedding_size
        self.hidden_dim = hidden_dim

        self.user_embedding = nn.Embedding(num_embeddings=self.num_users, embedding_dim=self.embedding_size)
        self.movie_embedding = nn.Embedding(num_embeddings=self.num_movies, embedding_dim=self.embedding_size)

        self.fc1 = nn.Linear(2 * self.embedding_size, self.hidden_dim)
        self.fc2 = nn.Linear(self.hidden_dim, 1)

        self.dropout = nn.Dropout(p=dropout_rate)

        self.relu = nn.ReLU()

    def forward(self, users, movies):
        # Embeddings
        user_embedded = self.user_embedding(users)
        movie_embedded = self.movie_embedding(movies)
        # Concat them
        combined = torch.cat([user_embedded, movie_embedded], dim=1)

        # Pass through FC and dropout layers
        x = self.fc1(combined)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)

        return x

class TNCF(nn.Module):
    def __init__(self, num_users, num_movies, embedding_size=64, time_emb_dim=8, hidden_dim=128, dropout_rate=0.1):
        super(TNCF, self).__init__()
        self.name = "tncf"
        self.num_users = num_users
        self.num_movies = num_movies
        self.embedding_size = embedding_size
        self.hidden_dim = hidden_dim

        self.user_embedding = nn.Embedding(num_embeddings=self.num_users, embedding_dim=self.embedding_size)
        self.movie_embedding = nn.Embedding(num_embeddings=self.num_movies, embedding_dim=self.embedding_size)

        self.hod_embedding = nn.Embedding(24, time_emb_dim)   # hour of day (0–23)
        self.dow_embedding = nn.Embedding(7, time_emb_dim)    # day of week (0–6)
        self.dom_embedding = nn.Embedding(31, time_emb_dim)   # day of month (1–31), input must be shifted -1

        total_input_dim = (2 * embedding_size) + (3 * time_emb_dim)
        self.fc1 = nn.Linear(total_input_dim, self.hidden_dim)
        self.fc2 = nn.Linear(self.hidden_dim, 1)

        self.dropout = nn.Dropout(p=dropout_rate)

        self.relu = nn.ReLU()

    def forward(self, users, movies, hods, dows, doms):
        # Embeddings
        user_emb = self.user_embedding(users)
        movie_emb = self.movie_embedding(movies)

        hod_emb = self.hod_embedding(hods)
        dow_emb = self.dow_embedding(dows)
        dom_emb = self.dom_embedding(doms)

        # Concat them
        combined = torch.cat([user_emb, movie_emb, hod_emb, dow_emb, dom_emb], dim=1)

        # Pass through FC and dropout layers
        x = self.fc1(combined)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)

        return x

class TNCFHOD(nn.Module):
    def __init__(self, num_users, num_movies, embedding_size=64, time_emb_dim=8, hidden_dim=128, dropout_rate=0.1):
        super(TNCFHOD, self).__init__()
        self.name = "tncf-hod"
        self.num_users = num_users
        self.num_movies = num_movies
        self.embedding_size = embedding_size
        self.hidden_dim = hidden_dim

        self.user_embedding = nn.Embedding(num_embeddings=self.num_users, embedding_dim=self.embedding_size)
        self.movie_embedding = nn.Embedding(num_embeddings=self.num_movies, embedding_dim=self.embedding_size)

        self.hod_embedding = nn.Embedding(24, time_emb_dim)   # hour of day (0–23)

        total_input_dim = (2 * embedding_size) + time_emb_dim
        self.fc1 = nn.Linear(total_input_dim, self.hidden_dim)
        self.fc2 = nn.Linear(self.hidden_dim, 1)

        self.dropout = nn.Dropout(p=dropout_rate)

        self.relu = nn.ReLU()

    def forward(self, users, movies, hods):
        # Embeddings
        user_emb = self.user_embedding(users)
        movie_emb = self.movie_embedding(movies)

        hod_emb = self.hod_embedding(hods)

        # Concat them
        combined = torch.cat([user_emb, movie_emb, hod_emb], dim=1)

        # Pass through FC and dropout layers
        x = self.fc1(combined)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)

        return x

class TNCFDOW(nn.Module):
    def __init__(self, num_users, num_movies, embedding_size=64, time_emb_dim=8, hidden_dim=128, dropout_rate=0.1):
        super(TNCFDOW, self).__init__()
        self.name = "tncf-dow"
        self.num_users = num_users
        self.num_movies = num_movies
        self.embedding_size = embedding_size
        self.hidden_dim = hidden_dim

        self.user_embedding = nn.Embedding(num_embeddings=self.num_users, embedding_dim=self.embedding_size)
        self.movie_embedding = nn.Embedding(num_embeddings=self.num_movies, embedding_dim=self.embedding_size)

        self.dow_embedding = nn.Embedding(7, time_emb_dim)    # day of week (0–6)

        total_input_dim = (2 * embedding_size) + time_emb_dim
        self.fc1 = nn.Linear(total_input_dim, self.hidden_dim)
        self.fc2 = nn.Linear(self.hidden_dim, 1)

        self.dropout = nn.Dropout(p=dropout_rate)

        self.relu = nn.ReLU()

    def forward(self, users, movies, dows):
        # Embeddings
        user_emb = self.user_embedding(users)
        movie_emb = self.movie_embedding(movies)

        dow_emb = self.dow_embedding(dows)

        # Concat them
        combined = torch.cat([user_emb, movie_emb, dow_emb], dim=1)

        # Pass through FC and dropout layers
        x = self.fc1(combined)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)

        return x

class TNCFDOM(nn.Module):
    def __init__(self, num_users, num_movies, embedding_size=64, time_emb_dim=8, hidden_dim=128, dropout_rate=0.1):
        super(TNCFDOM, self).__init__()
        self.name = "tncf-dom"
        self.num_users = num_users
        self.num_movies = num_movies
        self.embedding_size = embedding_size
        self.hidden_dim = hidden_dim

        self.user_embedding = nn.Embedding(num_embeddings=self.num_users, embedding_dim=self.embedding_size)
        self.movie_embedding = nn.Embedding(num_embeddings=self.num_movies, embedding_dim=self.embedding_size)

        self.dom_embedding = nn.Embedding(31, time_emb_dim)   # day of month (1–31), input must be shifted -1

        total_input_dim = (2 * embedding_size) + time_emb_dim
        self.fc1 = nn.Linear(total_input_dim, self.hidden_dim)
        self.fc2 = nn.Linear(self.hidden_dim, 1)

        self.dropout = nn.Dropout(p=dropout_rate)

        self.relu = nn.ReLU()

    def forward(self, users, movies, doms):
        # Embeddings
        user_emb = self.user_embedding(users)
        movie_emb = self.movie_embedding(movies)

        dom_emb = self.dom_embedding(doms)
        # For masking check
        #dom_emb = torch.zeros_like(self.dom_embedding(doms))

        # Concat them
        combined = torch.cat([user_emb, movie_emb, dom_emb], dim=1)

        # Pass through FC and dropout layers
        x = self.fc1(combined)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)

        return x

