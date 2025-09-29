import numpy as np
from scipy import stats
import pprint

tncf_dom_metrics = {
    'rmse':      [0.7899, 0.7938, 0.8017, 0.7927, 0.7908, 0.7988, 0.7984, 0.8106, 0.7969, 0.7954, 0.7948, 0.8085, 0.8056, 0.7964, 0.7971],
    'precision': [0.9281, 0.9287, 0.9269, 0.9276, 0.9273, 0.9292, 0.9268, 0.9252, 0.9263, 0.9300, 0.9256, 0.9266, 0.9259, 0.9296, 0.9273],
    'recall':    [0.7224, 0.7181, 0.7236, 0.7228, 0.7273, 0.7173, 0.7283, 0.7270, 0.7286, 0.7174, 0.7277, 0.7272, 0.7287, 0.7208, 0.7259],
    'hr':        [0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911],
    'ndcg':      [0.9587, 0.9584, 0.9572, 0.9573, 0.9579, 0.9590, 0.9572, 0.9579, 0.9577, 0.9581, 0.9575, 0.9577, 0.9571, 0.9579, 0.9583],
}

tncf_dom_masked_metrics = {
    'rmse':      [4.7829, 1.9401, 2.7145, 3.5262, 1.2195, 2.7835, 2.5479, 2.1917, 3.4842, 1.5550, 2.9260, 4.1698, 5.5033, 1.7210, 2.2084],
    'precision': [0.8876, 0.9044, 0.8984, 0.8981, 0.9089, 0.9030, 0.8988, 0.9057, 0.8958, 0.8999, 0.9256, 0.8965, 0.8877, 0.9065, 0.9029],
    'recall':    [0.7649, 0.7673, 0.7669, 0.7677, 0.7620, 0.7683, 0.7677, 0.7668, 0.7687, 0.7671, 0.7277, 0.7687, 0.7654, 0.7651, 0.7678],
    'hr':        [0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911],
    'ndcg':      [0.9320, 0.9538, 0.9460, 0.9468, 0.9542, 0.9516, 0.9466, 0.9532, 0.9465, 0.9485, 0.9575, 0.9470, 0.9353, 0.9535, 0.9524],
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
    t_stat, p_val, cohens_d, base_mean, compare_mean, mean_diff, mean_change = calculate_statistics(tncf_dom_masked_metrics[metric], tncf_dom_metrics[metric])
    results[metric] = {'t_stat': t_stat, 'p_val': p_val, 'cohens_d': cohens_d, 'base_mean': base_mean, 'compare_mean': compare_mean, 'mean_diff': mean_diff, 'mean_change': mean_change}

pprint.pp(results)

'''
TNCF-DOM masked vs TNCF-DOM unmasked k=10
{'rmse': {'t_stat': np.float64(6.6367879712730415),
          'p_val': np.float64(1.1197145474835975e-05),
          'cohens_d': np.float64(2.423412320830129),
          'base_mean': np.float64(0.7980933333333334),
          'compare_mean': np.float64(2.8849333333333336),
          'mean_diff': np.float64(2.08684),
          'mean_change': np.float64(2.614781896854169)},
 'precision': {'t_stat': np.float64(-10.947680360809876),
               'p_val': np.float64(1.818213588201251e-08),
               'cohens_d': np.float64(-3.997527657314577),
               'base_mean': np.float64(0.9274066666666667),
               'compare_mean': np.float64(0.90132),
               'mean_diff': np.float64(-0.026086666666666702),
               'mean_change': np.float64(-0.028128616716147525)},
 'recall': {'t_stat': np.float64(13.98270539210351),
            'p_val': np.float64(2.6324326557533338e-11),
            'cohens_d': np.float64(5.105762105469474),
            'base_mean': np.float64(0.7242066666666667),
            'compare_mean': np.float64(0.76414),
            'mean_diff': np.float64(0.039933333333333376),
            'mean_change': np.float64(0.055140797746499715)},
 'hr': {'t_stat': np.float64(0.0),
        'p_val': np.float64(1.0),
        'cohens_d': np.float64(0.0),
        'base_mean': np.float64(0.9910999999999998),
        'compare_mean': np.float64(0.9910999999999998),
        'mean_diff': np.float64(0.0),
        'mean_change': np.float64(0.0)},
 'ndcg': {'t_stat': np.float64(-5.286107852737187),
          'p_val': np.float64(0.00011009495669811096),
          'cohens_d': np.float64(-1.9302136748995693),
          'base_mean': np.float64(0.9578599999999999),
          'compare_mean': np.float64(0.9483266666666665),
          'mean_diff': np.float64(-0.009533333333333394),
          'mean_change': np.float64(-0.009952741875987492)}}

'''
