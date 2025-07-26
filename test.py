import torch
from sklearn.metrics import mean_squared_error
from collections import defaultdict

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

def test(model, val_loader):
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
            if model.name == "tncf":
                hods = val_data["hods"].to(device)
                dows = val_data["dows"].to(device)
                doms = val_data["doms"].to(device)
                outputs = model(users, movies, hods, dows, doms)
            else:
                outputs = model(users, movies)

            y_pred.extend(outputs.cpu().numpy())
            y_true.extend(ratings.cpu().numpy())
            for user, pred, true in zip(users, outputs, ratings):
                user_ratings_comparison[user.item()].append((pred[0].item(), true.item()))

    rms = mean_squared_error(y_true, y_pred)
    print(f"RMSE: {rms:.4f}")

    user_precisions = dict()
    user_based_recalls = dict()

    k = 10
    threshold = 3

    for user_id, user_ratings in user_ratings_comparison.items():
        precision, recall = calculate_precision_recall(user_ratings, k, threshold)
        user_precisions[user_id] = precision
        user_based_recalls[user_id] = recall

    average_precisions = sum(prec for prec in user_precisions.values()) / len(user_precisions)
    average_recall = sum(rec for rec in user_based_recalls.values()) / len(user_based_recalls)

    print(f"precision @ {k}: {average_precisions:.4f}")
    print(f"recall @ {k}: {average_recall:.4f}")

