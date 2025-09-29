import numpy as np
from scipy import stats
import pprint

ncf_k5_metrics = {
    'rmse':      [0.8008, 0.8055, 0.7953, 0.7957, 0.7928, 0.7943, 0.8069, 0.7901, 0.8039, 0.7892, 0.7944, 0.8031, 0.8003, 0.7905, 0.7971],
    'precision': [0.9416, 0.9402, 0.9384, 0.9403, 0.9380, 0.9391, 0.9386, 0.9413, 0.9376, 0.9401, 0.9417, 0.9399, 0.9405, 0.9412, 0.9413],
    'recall':    [0.5582, 0.5558, 0.5700, 0.5619, 0.5639, 0.5640, 0.5662, 0.5584, 0.5657, 0.5565, 0.5599, 0.5649, 0.5599, 0.5590, 0.5559],
    'hr':        [0.9909, 0.9911, 0.9909, 0.9908, 0.9909, 0.9909, 0.9909, 0.9909, 0.9909, 0.9909, 0.9908, 0.9909, 0.9909, 0.9909, 0.9908],
    'ndcg':      [0.9550, 0.9545, 0.9556, 0.9546, 0.9544, 0.9556, 0.9560, 0.9562, 0.9537, 0.9553, 0.9552, 0.9572, 0.9535, 0.9568, 0.9539],
}

ncf_k20_metrics = {
    'rmse':      [0.8008, 0.8055, 0.7953, 0.7957, 0.7928, 0.7943, 0.8069, 0.7901, 0.8039, 0.7892, 0.7944, 0.8031, 0.8003, 0.7905, 0.7971],
    'precision': [0.9219, 0.9213, 0.9171, 0.9201, 0.9171, 0.9176, 0.9174, 0.9219, 0.9164, 0.9210, 0.9230, 0.9177, 0.9209, 0.9225, 0.9237],
    'recall':    [0.8219, 0.8198, 0.8454, 0.8318, 0.8368, 0.8340, 0.8407, 0.8240, 0.8387, 0.8233, 0.8248, 0.8373, 0.8276, 0.8257, 0.8204],
    'hr':        [0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911],
    'ndcg':      [0.9620, 0.9620, 0.9630, 0.9622, 0.9622, 0.9624, 0.9631, 0.9632, 0.9613, 0.9629, 0.9625, 0.9635, 0.9614, 0.9642, 0.9622],
}

tncf_k5_metrics = {
    'rmse':      [0.7934, 0.7999, 0.7966, 0.7920, 0.7912, 0.8019, 0.7968, 0.8008, 0.8076, 0.7949, 0.8001, 0.7964, 0.7933, 0.8032, 0.7936],
    'precision': [0.9369, 0.9381, 0.9374, 0.9391, 0.9365, 0.9383, 0.9358, 0.9369, 0.9378, 0.9377, 0.9364, 0.9380, 0.9380, 0.9349, 0.9362],
    'recall':    [0.5670, 0.5648, 0.5645, 0.5657, 0.5632, 0.5680, 0.5700, 0.5643, 0.5608, 0.5637, 0.5618, 0.5643, 0.5643, 0.5651, 0.5646],
    'hr':        [0.9909, 0.9909, 0.9911, 0.9908, 0.9908, 0.9909, 0.9909, 0.9909, 0.9908, 0.9911, 0.9908, 0.9909, 0.9909, 0.9908, 0.9908],
    'ndcg':      [0.9541, 0.9543, 0.9541, 0.9543, 0.9522, 0.9542, 0.9535, 0.9540, 0.9534, 0.9544, 0.9519, 0.9533, 0.9535, 0.9525, 0.9528],
}

tncf_k20_metrics = {
    'rmse':      [0.7934, 0.7999, 0.7966, 0.7920, 0.7912, 0.8019, 0.7968, 0.8008, 0.8076, 0.7949, 0.8001, 0.7964, 0.7933, 0.8032, 0.7936],
    'precision': [0.9158, 0.9175, 0.9178, 0.9185, 0.9183, 0.9162, 0.9146, 0.9158, 0.9173, 0.9176, 0.9187, 0.9175, 0.9177, 0.9144, 0.9163],
    'recall':    [0.8428, 0.8380, 0.8383, 0.8395, 0.8356, 0.8450, 0.8492, 0.8352, 0.8308, 0.8348, 0.8326, 0.8377, 0.8364, 0.8414, 0.8402],
    'hr':        [0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911],
    'ndcg':      [0.9618, 0.9618, 0.9626, 0.9621, 0.9614, 0.9615, 0.9619, 0.9617, 0.9612, 0.9620, 0.9612, 0.9611, 0.9615, 0.9611, 0.9614],
}

def calculate_statistics(compare_metrics, base_metrics):
    # Perform independent t-test
    t_stat, p_value = stats.ttest_ind(compare_metrics, base_metrics, equal_var=False)

    compare_mean = np.mean(compare_metrics)
    base_mean = np.mean(base_metrics)

    # Calculate effect size (Cohen's d)
    mean_diff = compare_mean - base_mean
    pooled_std = np.sqrt((np.std(base_metrics, ddof=1) ** 2 + np.std(compare_metrics, ddof=1) ** 2) / 2)
    cohens_d = mean_diff / pooled_std

    # Calculate change
    mean_change = (compare_mean / base_mean) - 1

    # Output results
    return t_stat, p_value, cohens_d, base_mean, compare_mean, mean_diff, mean_change

metrics = ['rmse', 'precision', 'recall', 'hr', 'ndcg']
results = {}

for metric in metrics:
    t_stat, p_val, cohens_d, base_mean, compare_mean, mean_diff, mean_change = calculate_statistics(tncf_k20_metrics[metric], ncf_k20_metrics[metric])
    results[metric] = {'t_stat': t_stat, 'p_val': p_val, 'cohens_d': cohens_d, 'base_mean': base_mean, 'compare_mean': compare_mean, 'mean_diff': mean_diff, 'mean_change': mean_change}

pprint.pp(results)

'''
TNCF vs NCF k=5
{'rmse': {'t_stat': np.float64(0.06259132191465062),
          'p_val': np.float64(0.9505555578174416),
          'cohens_d': np.float64(0.022855119277814397),
          'base_mean': np.float64(0.7973266666666667),
          'compare_mean': np.float64(0.7974466666666667),
          'mean_diff': np.float64(0.00012000000000000899),
          'mean_change': np.float64(0.0001505029306265726)},
 'precision': {'t_stat': np.float64(-6.167097099506022),
               'p_val': np.float64(1.3836956265220086e-06),
               'cohens_d': np.float64(-2.2519054638160867),
               'base_mean': np.float64(0.9399866666666666),
               'compare_mean': np.float64(0.9372000000000001),
               'mean_diff': np.float64(-0.002786666666666493),
               'mean_change': np.float64(-0.0029645810578872167)},
 'recall': {'t_stat': np.float64(2.765381589256567),
            'p_val': np.float64(0.011481833456309777),
            'cohens_d': np.float64(1.0097745843635386),
            'base_mean': np.float64(0.5613466666666667),
            'compare_mean': np.float64(0.5648066666666668),
            'mean_diff': np.float64(0.0034600000000001296),
            'mean_change': np.float64(0.006163749079594494)},
 'hr': {'t_stat': np.float64(-0.21251185925657534),
        'p_val': np.float64(0.8334130107803914),
        'cohens_d': np.float64(-0.07759835936812623),
        'base_mean': np.float64(0.9908933333333334),
        'compare_mean': np.float64(0.9908866666666666),
        'mean_diff': np.float64(-6.666666666821364e-06),
        'mean_change': np.float64(-6.727935734862633e-06)},
 'ndcg': {'t_stat': np.float64(-4.717341010091201),
          'p_val': np.float64(7.172744234232921e-05),
          'cohens_d': np.float64(-1.7225293884474377),
          'base_mean': np.float64(0.9551666666666665),
          'compare_mean': np.float64(0.9535),
          'mean_diff': np.float64(-0.0016666666666664831),
          'mean_change': np.float64(-0.0017448961786771244)}}

TNCF vs NCF k=20
{'rmse': {'t_stat': np.float64(0.06259132191465062),
          'p_val': np.float64(0.9505555578174416),
          'cohens_d': np.float64(0.022855119277814397),
          'base_mean': np.float64(0.7973266666666667),
          'compare_mean': np.float64(0.7974466666666667),
          'mean_diff': np.float64(0.00012000000000000899),
          'mean_change': np.float64(0.0001505029306265726)},
 'precision': {'t_stat': np.float64(-4.151168171663738),
               'p_val': np.float64(0.000433948442093258),
               'cohens_d': np.float64(-1.5157922984118042),
               'base_mean': np.float64(0.9199733333333332),
               'compare_mean': np.float64(0.9169333333333333),
               'mean_diff': np.float64(-0.0030399999999999316),
               'mean_change': np.float64(-0.0033044436070609473)},
 'recall': {'t_stat': np.float64(3.4105895668518382),
            'p_val': np.float64(0.0024453654215300805),
            'cohens_d': np.float64(1.245371226771017),
            'base_mean': np.float64(0.8301466666666666),
            'compare_mean': np.float64(0.8384999999999999),
            'mean_diff': np.float64(0.008353333333333324),
            'mean_change': np.float64(0.010062478919387718)},
 'hr': {'t_stat': np.float64(0.0),
        'p_val': np.float64(1.0),
        'cohens_d': np.float64(0.0),
        'base_mean': np.float64(0.9910999999999998),
        'compare_mean': np.float64(0.9910999999999998),
        'mean_diff': np.float64(0.0),
        'mean_change': np.float64(0.0)},
 'ndcg': {'t_stat': np.float64(-4.008850967041729),
          'p_val': np.float64(0.0006101967061832208),
          'cohens_d': np.float64(-1.4638254028834365),
          'base_mean': np.float64(0.96254),
          'compare_mean': np.float64(0.9616199999999999),
          'mean_diff': np.float64(-0.0009200000000000319),
          'mean_change': np.float64(-0.0009558044341014815)}}
'''
