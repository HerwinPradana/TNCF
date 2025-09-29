import torch
from sklearn.metrics import mean_squared_error
from collections import defaultdict
import math
from time import time

def calculate_precision_recall(user_ratings, k, threshold):
    user_ratings.sort(key=lambda x: x[0], reverse=True)
    n_rel = sum(true_r >= threshold for _, true_r in user_ratings)
    n_rec_k = sum(est >= threshold for est, _ in user_ratings[:k])
    n_rel_and_rec_k = sum(
        (true_r >= threshold) and (est >= threshold) for est, true_r in user_ratings[:k]
    )
    precision = n_rel_and_rec_k / n_rec_k if n_rec_k != 0 else 1
    recall = n_rel_and_rec_k / n_rel if n_rel != 0 else 1
    return precision, recall

def calculate_hit_rate(user_ratings, k, threshold):
    user_ratings.sort(key=lambda x: x[0], reverse=True)
    for est, true_r in user_ratings[:k]:
        if true_r >= threshold:
            return 1
    return 0

def calculate_ndcg(user_ratings, k, threshold):
    user_ratings.sort(key=lambda x: x[0], reverse=True)
    dcg = 0.0
    idcg = 0.0

    # Calculate DCG
    for i, (est, true_r) in enumerate(user_ratings[:k]):
        if true_r >= threshold:
            dcg += 1 / math.log2(i + 2)  # +2 because index starts from 0

    # Calculate IDCG (ideal DCG)
    sorted_true = sorted([true_r for _, true_r in user_ratings], reverse=True)
    ideal_hits = sum(1 for true_r in sorted_true if true_r >= threshold)

    for i in range(min(ideal_hits, k)):
        idcg += 1 / math.log2(i + 2)

    if idcg == 0:
        return 0.0
    return dcg / idcg

def test(model, val_loader, k):
    test_start_time = time()

    y_pred = []
    y_true = []
    user_ratings_comparison = defaultdict(list)
    model.eval()
    with torch.no_grad():
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        for i, val_data in enumerate(val_loader):
            users = val_data["users"].to(device)
            movies = val_data["movies"].to(device)
            ratings = val_data["ratings"].to(device)
            outputs = None
            if model.name == "mf" or model.name == "ncf":
                outputs = model(users, movies)
            elif model.name == "tncf-hod":
                hods = val_data["hods"].to(device)
                outputs = model(users, movies, hods)
            elif model.name == "tncf-dow":
                dows = val_data["dows"].to(device)
                outputs = model(users, movies, dows)
            elif model.name == "tncf-dom":
                doms = val_data["doms"].to(device)
                outputs = model(users, movies, doms)
            else:
                hods = val_data["hods"].to(device)
                dows = val_data["dows"].to(device)
                doms = val_data["doms"].to(device)
                outputs = model(users, movies, hods, dows, doms)

            y_pred.extend(outputs.cpu().numpy())
            y_true.extend(ratings.cpu().numpy())
            for user, pred, true in zip(users, outputs, ratings):
                user_ratings_comparison[user.item()].append((pred[0].item(), true.item()))

    rms = mean_squared_error(y_true, y_pred)
    print(f"RMSE: {rms:.4f}")

    user_precisions = dict()
    user_based_recalls = dict()
    user_hit_rates = dict()
    user_ndcgs = dict()

    threshold = 3

    for user_id, user_ratings in user_ratings_comparison.items():
        precision, recall = calculate_precision_recall(user_ratings, k, threshold)
        hit_rate = calculate_hit_rate(user_ratings, k, threshold)
        ndcg = calculate_ndcg(user_ratings, k, threshold)

        user_precisions[user_id] = precision
        user_based_recalls[user_id] = recall
        user_hit_rates[user_id] = hit_rate
        user_ndcgs[user_id] = ndcg

    average_precisions = sum(prec for prec in user_precisions.values()) / len(user_precisions)
    average_recall = sum(rec for rec in user_based_recalls.values()) / len(user_based_recalls)
    average_hit_rate = sum(user_hit_rates.values()) / len(user_hit_rates)
    average_ndcg = sum(user_ndcgs.values()) / len(user_ndcgs)

    print(f"precision @ {k}: {average_precisions:.4f}")
    print(f"recall @ {k}: {average_recall:.4f}")
    print(f"HR @ {k}: {average_hit_rate:.4f}")
    print(f"NDCG @ {k}: {average_ndcg:.4f}")

    test_end_time = time()
    test_duration = test_end_time - test_start_time
    print(f"Test duration: {test_duration}s")

