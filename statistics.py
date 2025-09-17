import numpy as np
from scipy import stats
import pprint

mf_metrics = {
    'rmse':      [1.5678, 1.6052, 1.5878, 1.6060, 1.5902, 1.5947, 1.6097, 1.5971, 1.5986, 1.5977, 1.5772, 1.5906, 1.5928, 1.5810, 1.6029],
    'precision': [0.9161, 0.9196, 0.9203, 0.9174, 0.9186, 0.9200, 0.9170, 0.9180, 0.9179, 0.9186, 0.9193, 0.9174, 0.9168, 0.9185, 0.9184],
    'recall':    [0.6243, 0.6218, 0.6223, 0.6277, 0.6185, 0.6235, 0.6246, 0.6251, 0.6212, 0.6242, 0.6224, 0.6258, 0.6194, 0.6230, 0.6275],
    'hr':        [0.9911, 0.9911, 0.9909, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911],
    'ndcg':      [0.9411, 0.9398, 0.9400, 0.9579, 0.9397, 0.9403, 0.9395, 0.9391, 0.9408, 0.9398, 0.9405, 0.9404, 0.9408, 0.9405, 0.9408],
    'time':      [3211.9148647785187, 3406.1960315704346, 3428.7534816265106, 2861.969621181488, 3369.530208826065, 3002.15900850296, 2822.349521636963, 3126.171875, 3266.477157831192, 3000.2218255996704, 2723.3155415058136, 3365.2117323875427, 2972.2192475795746, 2908.5799429416656, 3153.900750875473],
    'epoch':     [31, 33, 34, 28, 33, 29, 27, 30, 33, 30, 29, 34, 29, 29, 32],
}

ncf_metrics = {
    'rmse':      [0.8008, 0.8055, 0.7953, 0.7957, 0.7928, 0.7943, 0.8069, 0.7901, 0.8039, 0.7892, 0.7944, 0.8031, 0.8003, 0.7905, 0.7971],
    'precision': [0.9302, 0.9292, 0.9270, 0.9291, 0.9266, 0.9266, 0.9266, 0.9308, 0.9256, 0.9293, 0.9313, 0.9264, 0.9297, 0.9315, 0.9315],
    'recall':    [0.7143, 0.7117, 0.7316, 0.7209, 0.7245, 0.7225, 0.7278, 0.7157, 0.7259, 0.7139, 0.7168, 0.7249, 0.7183, 0.7170, 0.7124],
    'hr':        [0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911],
    'ndcg':      [0.9576, 0.9575, 0.9589, 0.9579, 0.9579, 0.9579, 0.9588, 0.9594, 0.9566, 0.9584, 0.9582, 0.9592, 0.9570, 0.9602, 0.9573],
    'time':      [1495.671321630478, 2070.625771045685, 1824.46151471138, 1490.5082371234894, 1498.289300918579, 1336.8049273490906, 1486.582240819931, 1528.0876569747925, 1371.2260401248932, 1927.6486990451813, 1517.5148656368256, 1804.9889795780182, 1226.9014270305634, 1802.8291997909546, 1392.924388885498],
    'epoch':     [12, 18, 16, 13, 13, 12, 13, 14, 12, 16, 14, 17, 11, 16, 13],
}

tncf_metrics = {
    'rmse':      [0.7934, 0.7999, 0.7966, 0.7920, 0.7912, 0.8019, 0.7968, 0.8008, 0.8076, 0.7949, 0.8001, 0.7964, 0.7933, 0.8032, 0.7936],
    'precision': [0.9251, 0.9266, 0.9268, 0.9284, 0.9268, 0.9257, 0.9247, 0.9249, 0.9260, 0.9263, 0.9269, 0.9262, 0.9270, 0.9233, 0.9252],
    'recall':    [0.7287, 0.7254, 0.7257, 0.7268, 0.7242, 0.7304, 0.7337, 0.7237, 0.7191, 0.7233, 0.7213, 0.7245, 0.7244, 0.7274, 0.7268],
    'hr':        [0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911],
    'ndcg':      [0.9572, 0.9575, 0.9579, 0.9580, 0.9566, 0.9569, 0.9574, 0.9571, 0.9564, 0.9573, 0.9563, 0.9562, 0.9571, 0.9561, 0.9564],
    'time':      [1987.7166180610657, 2464.3016633987427, 1768.0610463619232, 2120.31552195549, 1888.2893733978271, 1844.4505732059479, 1727.3349132537842, 2081.3429584503174, 2591.544769525528, 1849.4762732982635, 2225.9746062755585, 2074.264447927475, 1912.501098871231, 2115.898218154907, 1880.502581357956],
    'epoch':     [11, 14, 10, 12, 11, 11, 10, 12, 15, 11, 13, 11, 11, 12, 11],
}

tncf_hod_metrics = {
    'rmse':      [0.8190, 0.7978, 0.7932, 0.7965, 0.7946, 0.8037, 0.8098, 0.7972, 0.8047, 0.8013, 0.7914, 0.7961, 0.7906, 0.8029, 0.7848],
    'precision': [0.9246, 0.9273, 0.9266, 0.9255, 0.9289, 0.9254, 0.9272, 0.9263, 0.9278, 0.9273, 0.9258, 0.9285, 0.9277, 0.9272, 0.9285],
    'recall':    [0.7313, 0.7289, 0.7255, 0.7227, 0.7216, 0.7252, 0.7234, 0.7223, 0.7175, 0.7202, 0.7256, 0.7217, 0.7221, 0.7218, 0.7253],
    'hr':        [0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911],
    'ndcg':      [0.9576, 0.9582, 0.9570, 0.9562, 0.9584, 0.9573, 0.9575, 0.9565, 0.9571, 0.9569, 0.9568, 0.9580, 0.9589, 0.9575, 0.9583],
    'time':      [2120.394919872284, 1988.2134840488434, 1993.7378652095795, 2030.8670597076416, 2207.639808177948, 2205.677280187607, 2038.0882573127747, 1824.9091877937317, 2596.4446971416473, 2117.7703833580017, 1710.1757967472076, 1698.0114784240723, 1986.5609929561615, 2225.7921438217163, 2070.837517261505],
    'epoch':     [13, 12, 12, 12, 13, 13, 12, 11, 16, 13, 11, 11, 12, 13, 12],
}

tncf_dow_metrics = {
    'rmse':      [0.7957, 0.7995, 0.8108, 0.7999, 0.7930, 0.7978, 0.7909, 0.8017, 0.7986, 0.7975, 0.8017, 0.7999, 0.7941, 0.8021, 0.7962],
    'precision': [0.9270, 0.9287, 0.9246, 0.9270, 0.9267, 0.9267, 0.9283, 0.9281, 0.9277, 0.9266, 0.9261, 0.9256, 0.9271, 0.9280, 0.9257],
    'recall':    [0.7257, 0.7228, 0.7337, 0.7208, 0.7240, 0.7214, 0.7195, 0.7216, 0.7207, 0.7210, 0.7216, 0.7313, 0.7200, 0.7161, 0.7257],
    'hr':        [0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911],
    'ndcg':      [0.9577, 0.9565, 0.9580, 0.9561, 0.9572, 0.9574, 0.9572, 0.9570, 0.9564, 0.9577, 0.9568, 0.9569, 0.9571, 0.9569, 0.9572],
    'time':      [2526.689554452896, 2282.3646697998047, 2034.3402042388916, 2055.3881344795227, 1691.0386791229248, 1695.634833574295, 1844.7666535377502, 1850.0254123210907, 1845.3524537086487, 1850.181163072586, 1996.318864107132, 1706.3132350444794, 1700.2544043064117, 1856.218980550766, 2022.201779127121],
    'epoch':     [13, 13, 12, 13, 11, 11, 12, 12, 12, 12, 13, 11, 11, 12, 13],
}

tncf_dom_metrics = {
    'rmse':      [0.7899, 0.7938, 0.8017, 0.7927, 0.7908, 0.7988, 0.7984, 0.8106, 0.7969, 0.7954, 0.7948, 0.8085, 0.8056, 0.7964, 0.7971],
    'precision': [0.9281, 0.9287, 0.9269, 0.9276, 0.9273, 0.9292, 0.9268, 0.9252, 0.9263, 0.9300, 0.9256, 0.9266, 0.9259, 0.9296, 0.9273],
    'recall':    [0.7224, 0.7181, 0.7236, 0.7228, 0.7273, 0.7173, 0.7283, 0.7270, 0.7286, 0.7174, 0.7277, 0.7272, 0.7287, 0.7208, 0.7259],
    'hr':        [0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911, 0.9911],
    'ndcg':      [0.9587, 0.9584, 0.9572, 0.9573, 0.9579, 0.9590, 0.9572, 0.9579, 0.9577, 0.9581, 0.9575, 0.9577, 0.9571, 0.9579, 0.9583],
    'time':      [1999.396832704544, 2150.3503160476685, 1996.2909154891968, 1999.5173120498657, 1838.5701749324799, 2458.962069749832, 1838.5825309753418, 1848.5500316619873, 1997.0607726573944, 1986.9336504936218, 1687.6200957298279, 2161.2492299079895, 2189.050932407379, 2892.260935306549, 2402.120272397995],
    'epoch':     [13, 14, 13, 13, 12, 16, 12, 12, 13, 13, 11, 14, 14, 14, 12],
}

compare_metrics = tncf_dom_metrics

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
    t_stat, p_val, cohens_d, base_mean, compare_mean, mean_diff, mean_change = calculate_statistics(compare_metrics[metric], ncf_metrics[metric])
    results[metric] = {'t_stat': t_stat, 'p_val': p_val, 'cohens_d': cohens_d, 'base_mean': base_mean, 'compare_mean': compare_mean, 'mean_diff': mean_diff, 'mean_change': mean_change}

pprint.pp(results)

ncf_times = []
compare_times = []
for i, item in enumerate(ncf_metrics['epoch']):
    ncf_time = ncf_metrics['time'][i]
    ncf_epoch = ncf_metrics['epoch'][i]
    ncf_times.insert(i, ncf_time / ncf_epoch)

    compare_time = compare_metrics['time'][i]
    compare_epoch = compare_metrics['epoch'][i]
    compare_times.insert(i, compare_time / compare_epoch)

ncf_epoch_mean = np.mean(ncf_metrics['epoch'])
ncf_time_mean = np.mean(ncf_times)
print(f"NCF Mean Epoch: {ncf_epoch_mean}")
print(f"NCF Mean Time per Epoch: {ncf_time_mean}")

compare_epoch_mean = np.mean(compare_metrics['epoch'])
compare_time_mean = np.mean(compare_times)
print(f"TNCF-DOM Mean Epoch: {compare_epoch_mean}")
print(f"TNCF-DOM Mean Time per Epoch: {compare_time_mean}")

epoch_diff = compare_epoch_mean - ncf_epoch_mean
time_diff = compare_time_mean - ncf_time_mean
print(f"Epoch Difference: {epoch_diff}")
print(f"Time Difference: {time_diff}")

ncf_total_time = ncf_epoch_mean * ncf_time_mean
compare_total_time = compare_epoch_mean * compare_time_mean
total_time_diff = compare_total_time - ncf_total_time
total_time_diff_percent = (total_time_diff / ncf_total_time) * 100
print(f"{total_time_diff:.2f} seconds difference on average ({total_time_diff_percent:.2f}% difference)")

'''
TNCF vs NCF
{'rmse': {'t_stat': np.float64(0.06259132191465062),
          'p_val': np.float64(0.9505555578174416),
          'cohens_d': np.float64(0.022855119277814397),
          'base_mean': np.float64(0.7973266666666667),
          'compare_mean': np.float64(0.7974466666666667),
          'mean_diff': np.float64(0.00012000000000000899),
          'mean_change': np.float64(0.0001505029306265726)},
 'precision': {'t_stat': np.float64(-4.4032693283600794),
               'p_val': np.float64(0.00021438295214055227),
               'cohens_d': np.float64(-1.6078466252756247),
               'base_mean': np.float64(0.9287599999999999),
               'compare_mean': np.float64(0.9259933333333332),
               'mean_diff': np.float64(-0.002766666666666695),
               'mean_change': np.float64(-0.0029788822372482926)},
 'recall': {'t_stat': np.float64(3.19132044613303),
            'p_val': np.float64(0.004118691291587618),
            'cohens_d': np.float64(1.165305464383007),
            'base_mean': np.float64(0.7198800000000001),
            'compare_mean': np.float64(0.7256933333333334),
            'mean_diff': np.float64(0.005813333333333337),
            'mean_change': np.float64(0.008075419977403575)},
 'hr': {'t_stat': np.float64(0.0),
        'p_val': np.float64(1.0),
        'cohens_d': np.float64(0.0),
        'base_mean': np.float64(0.9910999999999998),
        'compare_mean': np.float64(0.9910999999999998),
        'mean_diff': np.float64(0.0),
        'mean_change': np.float64(0.0)},
 'ndcg': {'t_stat': np.float64(-4.140323475407513),
          'p_val': np.float64(0.00038304638977368827),
          'cohens_d': np.float64(-1.5118323752325873),
          'base_mean': np.float64(0.9581866666666667),
          'compare_mean': np.float64(0.9569600000000001),
          'mean_diff': np.float64(-0.0012266666666665982),
          'mean_change': np.float64(-0.0012801959256372175)}}
NCF Mean Epoch: 14.0
NCF Mean Time per Epoch: 113.27935789496269
TNCF Mean Epoch: 11.666666666666666
TNCF Mean Time per Epoch: 174.50575952815646
Epoch Difference: -2.333333333333334
Time Difference: 61.226401633193774
449.99 seconds difference on average (28.37% difference)

MF vs NCF
{'rmse': {'t_stat': np.float64(240.41771707891772),
          'p_val': np.float64(4.083113333400537e-37),
          'cohens_d': np.float64(87.78813791201217),
          'base_mean': np.float64(0.7973266666666667),
          'compare_mean': np.float64(1.5932866666666665),
          'mean_diff': np.float64(0.7959599999999998),
          'mean_change': np.float64(0.9982859388456422)},
 'precision': {'t_stat': np.float64(-16.775401331959397),
               'p_val': np.float64(3.769534615782789e-14),
               'cohens_d': np.float64(-6.12551048047758),
               'base_mean': np.float64(0.9287599999999999),
               'compare_mean': np.float64(0.91826),
               'mean_diff': np.float64(-0.010499999999999954),
               'mean_change': np.float64(-0.01130539644256856)},
 'recall': {'t_stat': np.float64(-56.370493033674414),
            'p_val': np.float64(1.1776019503260203e-22),
            'cohens_d': np.float64(-20.583593741487533),
            'base_mean': np.float64(0.7198800000000001),
            'compare_mean': np.float64(0.6234199999999999),
            'mean_diff': np.float64(-0.09646000000000021),
            'mean_change': np.float64(-0.13399455464799714)},
 'hr': {'t_stat': np.float64(-1.0000000000066616),
        'p_val': np.float64(0.33428194339154527),
        'cohens_d': np.float64(-0.36514837167254316),
        'base_mean': np.float64(0.9910999999999998),
        'compare_mean': np.float64(0.9910866666666663),
        'mean_diff': np.float64(-1.3333333333420683e-05),
        'mean_change': np.float64(-1.3453065617397009e-05)},
 'ndcg': {'t_stat': np.float64(-13.830244827729404),
          'p_val': np.float64(4.877723942517915e-10),
          'cohens_d': np.float64(-5.050091378644362),
          'base_mean': np.float64(0.9581866666666667),
          'compare_mean': np.float64(0.9413999999999999),
          'mean_diff': np.float64(-0.01678666666666684),
          'mean_change': np.float64(-0.01751920293888476)}}
NCF Mean Epoch: 14.0
NCF Mean Time per Epoch: 113.27935789496269
MF Mean Epoch: 30.733333333333334
MF Mean Time per Epoch: 101.16502528852651
Epoch Difference: 16.733333333333334
Time Difference: -12.114332606436179
1523.23 seconds difference on average (96.05% difference)

TNCF-HOD vs NCF
{'rmse': {'t_stat': np.float64(0.5992914806144914),
          'p_val': np.float64(0.554423316206294),
          'cohens_d': np.float64(0.21883030830215128),
          'base_mean': np.float64(0.7973266666666667),
          'compare_mean': np.float64(0.7989066666666667),
          'mean_diff': np.float64(0.0015799999999999148),
          'mean_change': np.float64(0.001981621919915577)},
 'precision': {'t_stat': np.float64(-2.8252146995787886),
               'p_val': np.float64(0.009624109485719328),
               'cohens_d': np.float64(-1.0316225471696556),
               'base_mean': np.float64(0.9287599999999999),
               'compare_mean': np.float64(0.9269733333333332),
               'mean_diff': np.float64(-0.0017866666666667141),
               'mean_change': np.float64(-0.001923711902608538)},
 'recall': {'t_stat': np.float64(2.1033102931400114),
            'p_val': np.float64(0.04705350709490476),
            'cohens_d': np.float64(0.7680203286570584),
            'base_mean': np.float64(0.7198800000000001),
            'compare_mean': np.float64(0.7236733333333334),
            'mean_diff': np.float64(0.0037933333333333152),
            'mean_change': np.float64(0.00526939675131044)},
 'hr': {'t_stat': np.float64(0.0),
        'p_val': np.float64(1.0),
        'cohens_d': np.float64(0.0),
        'base_mean': np.float64(0.9910999999999998),
        'compare_mean': np.float64(0.9910999999999998),
        'mean_diff': np.float64(0.0),
        'mean_change': np.float64(0.0)},
 'ndcg': {'t_stat': np.float64(-2.213623914076741),
          'p_val': np.float64(0.0356626134341049),
          'cohens_d': np.float64(-0.8083011677151392),
          'base_mean': np.float64(0.9581866666666667),
          'compare_mean': np.float64(0.9574799999999999),
          'mean_diff': np.float64(-0.0007066666666668553),
          'mean_change': np.float64(-0.0007375041745520949)}}
NCF Mean Epoch: 14.0
NCF Mean Time per Epoch: 113.27935789496269
TNCF-HOD Mean Epoch: 12.4
TNCF-HOD Mean Time per Epoch: 165.58351285567602
Epoch Difference: -1.5999999999999996
Time Difference: 52.30415496071333
467.32 seconds difference on average (29.47% difference)

TNCF-DOW vs NCF
{'rmse': {'t_stat': np.float64(0.6757514344031684),
          'p_val': np.float64(0.5049589818176632),
          'cohens_d': np.float64(0.24674953592605858),
          'base_mean': np.float64(0.7973266666666667),
          'compare_mean': np.float64(0.7986266666666667),
          'mean_diff': np.float64(0.0012999999999999678),
          'mean_change': np.float64(0.001630448415120389)},
 'precision': {'t_stat': np.float64(-2.977693545401768),
               'p_val': np.float64(0.007073891110228473),
               'cohens_d': np.float64(-1.0872999494360545),
               'base_mean': np.float64(0.9287599999999999),
               'compare_mean': np.float64(0.9269266666666667),
               'mean_diff': np.float64(-0.0018333333333332424),
               'mean_change': np.float64(-0.001973958109019791)},
 'recall': {'t_stat': np.float64(1.6224851810989724),
            'p_val': np.float64(0.11681206408843271),
            'cohens_d': np.float64(0.5924478219371745),
            'base_mean': np.float64(0.7198800000000001),
            'compare_mean': np.float64(0.72306),
            'mean_diff': np.float64(0.0031799999999999606),
            'mean_change': np.float64(0.004417402900483314)},
 'hr': {'t_stat': np.float64(0.0),
        'p_val': np.float64(1.0),
        'cohens_d': np.float64(0.0),
        'base_mean': np.float64(0.9910999999999998),
        'compare_mean': np.float64(0.9910999999999998),
        'mean_diff': np.float64(0.0),
        'mean_change': np.float64(0.0)},
 'ndcg': {'t_stat': np.float64(-3.921472181779596),
          'p_val': np.float64(0.0007725296186946102),
          'cohens_d': np.float64(-1.4319191817264563),
          'base_mean': np.float64(0.9581866666666667),
          'compare_mean': np.float64(0.9570733333333333),
          'mean_diff': np.float64(-0.0011133333333334106),
          'mean_change': np.float64(-0.0011619169542469443)}}
NCF Mean Epoch: 14.0
NCF Mean Time per Epoch: 113.27935789496269
TNCF-DOW Mean Epoch: 12.066666666666666
TNCF-DOW Mean Time per Epoch: 159.6528077708443
Epoch Difference: -1.9333333333333336
Time Difference: 46.37344987588162
340.57 seconds difference on average (21.47% difference)

TNCF-DOM vs NCF
{'rmse': {'t_stat': np.float64(0.35280176027737464),
          'p_val': np.float64(0.7268888102913487),
          'cohens_d': np.float64(0.12882498828763214),
          'base_mean': np.float64(0.7973266666666667),
          'compare_mean': np.float64(0.7980933333333334),
          'mean_diff': np.float64(0.0007666666666666933),
          'mean_change': np.float64(0.0009615465012249302)},
 'precision': {'t_stat': np.float64(-2.0479395316588436),
               'p_val': np.float64(0.05122189765459945),
               'cohens_d': np.float64(-0.7478017852640759),
               'base_mean': np.float64(0.9287599999999999),
               'compare_mean': np.float64(0.9274066666666667),
               'mean_diff': np.float64(-0.0013533333333332065),
               'mean_change': np.float64(-0.0014571399859308887)},
 'recall': {'t_stat': np.float64(2.2676807568217643),
            'p_val': np.float64(0.03230284860175695),
            'cohens_d': np.float64(0.8280399358211116),
            'base_mean': np.float64(0.7198800000000001),
            'compare_mean': np.float64(0.7242066666666667),
            'mean_diff': np.float64(0.00432666666666659),
            'mean_change': np.float64(0.006010260969420811)},
 'hr': {'t_stat': np.float64(0.0),
        'p_val': np.float64(1.0),
        'cohens_d': np.float64(0.0),
        'base_mean': np.float64(0.9910999999999998),
        'compare_mean': np.float64(0.9910999999999998),
        'mean_diff': np.float64(0.0),
        'mean_change': np.float64(0.0)},
 'ndcg': {'t_stat': np.float64(-1.1235037197702298),
          'p_val': np.float64(0.27306015945899664),
          'cohens_d': np.float64(-0.4102455538394118),
          'base_mean': np.float64(0.9581866666666667),
          'compare_mean': np.float64(0.9578599999999999),
          'mean_diff': np.float64(-0.0003266666666668083),
          'mean_change': np.float64(-0.000340921741066591)}}
NCF Mean Epoch: 14.0
NCF Mean Time per Epoch: 113.27935789496269
TNCF-DOM Mean Epoch: 13.066666666666666
TNCF-DOM Mean Time per Epoch: 160.42066859232193
Epoch Difference: -0.9333333333333336
Time Difference: 47.141310697359245
510.25 seconds difference on average (32.17% difference)
'''
