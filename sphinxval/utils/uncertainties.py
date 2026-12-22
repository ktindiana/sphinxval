import functools
import numpy as np
import pandas as pd
import statistics
import time
from datetime import datetime
from scipy import stats
import sklearn.metrics as skl
from . import metrics
from . import metrics_dicts
from . import config
import logging


"""
Independent module intended to determine metric uncertainties within
SPHINX with extensions for VIVID. 

Plan/Outline:
    For SPHINX - 
        After calculating metrics and putting them into dictionaries 
            validation -> calculate_intuitive_metrics -> after fill_*_dict
        Grab df (equivalent to _selections files) for each
            model/predicted quantity subset and dictionary containing metrics
        Use Scipy.stats bootstrap to resample and calculate the standard error
        Add row to metric dictionaries containing metric uncertainties

    VIVID -
        Feature of this code is all uncertainty routines calc_x_uncertainties have only
            an (obs, pred) input which helps VIVID since Phil will be able to use the same
            functions after filtering with VIVID and passing the obs/pred arrays to 
            the uncertainty workflows
        Do the same bootstrapping
        Give out metric uncertainties dictionaries
        THIS IS NO LONGER TRUE AFTER OPTIMIZATION
"""
#Create logger
logger = logging.getLogger(__name__)
mpl_logger = logging.getLogger("matplotlib")
mpl_logger.setLevel(logging.WARNING)


# NEW: ONE RANDOM NUMBER GENERATOR FOR ALL RESAMPLING, SEEDED FROM config.uncert_seed (OR THE CLOCK).
# THE SEED IS LOGGED SO A RUN CAN BE REPEATED.
@functools.lru_cache(maxsize=None)
def get_rng():
    seed = config.uncert_seed if config.uncert_seed is not None else time.time_ns()
    logger.info("Uncertainty random seed: %d (set uncert_seed = %d in config.py to repeat)" % (seed, seed))
    return np.random.default_rng(seed)


def feeder_from_sphinx(df, dict, label, uncert_boolean):
    # take the dataframe passed from sphinx and insert into uncertainty workflow
    # needs to be a feeder function to make sure that the actual workflow is 
    # independent and modular
   
    uncertainty_workflow(df, dict, label, uncert_boolean)
    
    return


def feeder_from_vivid():



    # uncertainty_workflow(df, label, dict)

    return




def uncertainty_workflow(df, dict, label, uncert_boolean):
    if uncert_boolean:
        
        # Splitting function that will correctly funnel to the correct uncertainty calculation
        flux_filter = ['point_intensity', 'peak_intensity', 'peak_intensity_max', 'max_flux_in_pred_win', 'fluence']
        time_filter = ['start_time', 'end_time', 'peak_intensity_time', 'peak_intensity_max_time', 'threshold_crossing', 'duration', 'last_data_to_issue_time']
        if label in time_filter:
            time_uncert_feeder(df, label, dict)
        elif label in flux_filter:
            flux_uncert_feeder(df, label, dict)
        else:
            if label == 'probability':
                probability_uncert_feeder(df, label, dict)
            elif label == 'all_clear':
                all_clear_uncert_feeder(df, label, dict)
    else:
        headers = dict.keys()
        for he in headers:
            if 'Uncertainty' in he:
                dict[he].append(np.nan)




    return 


def flux_uncert_feeder(df, label, dict):
    
    
    


    mapped_label = flux_label_mapping(label)

 
    if 'Max Flux in Prediction Window' in mapped_label:
        pred_label = 'Predicted SEP Peak Intensity Max (Max Flux)'
        obs_label = 'Observed Max Flux in Prediction Window'
    else:
        pred_label = 'Predicted ' + mapped_label
        obs_label = 'Observed ' + mapped_label


    # The SEPSTER special case. Both flavors of SEPSTER
    # only fill out the Onset Peak field (peak_intensity) of the JSON 
    # but for validation, we still compare them to the max peak. 
    # However, in the sphinx dataframe we don't populate the Max Peak
    # field for the SEPSTERs, so if we were just to call Max Peak it 
    # would not return anything and there would be no uncertainties
    # despite there being metrics. So I had to create a work-around
    # specifically for SEPSTER. The try/except is a back-up catch-all
    # for models other than SEPSTER, if there is a new model that 
    # has a similar issue. 
    if 'SEPSTER' in df['Model'].iloc[0] and label != 'fluence':
        pred_label = 'Predicted SEP Peak Intensity (Onset Peak)'
    try:
        obs = df[obs_label].to_list()
        pred = df[pred_label].to_list()
    except:
        pred_label = 'Predicted SEP Peak Intensity (Onset Peak)'
        obs = df[obs_label].to_list()
        pred = df[pred_label].to_list()


    # if for whatever reason the length of pred is not >2 then 
    # uncertainty is nan. The bootstrapper throws an error out
    # if either of the arrays used (obs,pred) are length 0 or 1
    # hence this block here
    if len(pred) < 2:
        headers = dict.keys()
        for he in headers:
            if 'Uncertainty' in he:
                dict[he].append(np.nan)
        return
    

    uncert_dict = calc_flux_uncertainties(obs, pred)
    headers = dict.keys()
    for he in headers:
        if 'Uncertainty' in he:
            # CHANGED: THE NUMBER, NOT A ONE-ITEM LIST (report.py FORMATS NUMBERS)
            dict[he].append(uncert_dict[he][0])

    return

def calc_flux_uncertainties(obs, pred):
    metrics_func = {
        'E': metrics.calc_E,                        # Error
        'Ratio': metrics.calc_ratio,                # Ratio
        'AE': metrics.calc_AE,                      # Absolute Error
        'LE': metrics.calc_LE,                      # Log Error
        'ALE': metrics.calc_ALE,                    # Absolute Log Error
        'SE': metrics.calc_SE,                      # Squared Error
        'SLE': metrics.calc_SLE,                    # Squared Log Error
        'RMSE': metrics.calc_RMSE,                  # Root Mean Squared Error
        'RMSLE': metrics.calc_RMSLE,                # Root Mean Squared Log Error
        'PE': metrics.calc_PE,                      # Percent Error
        'APE': metrics.calc_APE,                    # Absolute Percent Error, absolute percentage deviation
        'SPE': metrics.calc_SPE,                    # Symmetric Percent Error
        'SAPE': metrics.calc_SAPE,                  # Symmetric Absolute Percent Error
        'MAR': metrics.calc_MAR,                    # Mean Accuracy Ratio
        'MdSA': metrics.calc_MdSA,                  # Median Symmetric  Accuracy
        'spearman': metrics.calc_spearman,          # Spearman, rank order correlation coefficient
        }
    flux_dict = metrics_dicts.initialize_flux_dict()
    # NEW: EACH METRIC'S PER-PAIR VALUES ARE CALCULATED ONCE, AND ALL METRICS SHARE ONE SET OF
    # RESAMPLES (SEE SharedResamples)
    resamples = SharedResamples(len(pred))
    mean_metrics_list = ['E', 'Ratio', 'AE', 'LE', 'ALE', 'PE', 'APE', 'SPE', 'SAPE']
    for met in mean_metrics_list:
        func = metrics_func[met]
        resamples.add_mean(flux_metric_mapping(met), func(obs, pred))

    median_metrics_list = ['E', 'Ratio', 'AE', 'LE', 'ALE']
    for met in median_metrics_list:
        func = metrics_func[met]
        metric_label = "Med" + met
        resamples.add_median(flux_metric_mapping(metric_label), func(obs, pred))

    #other metrics 
    other = ['MAR', 'RMSE', 'RMSLE', 'MdSA', 'spearman', 'r']
    for met in other:

        if met != 'r':
            func = metrics_func[met]
            # CHANGED: WAS stats.bootstrap ON func WITH scipy's DEFAULT 9,999 RESAMPLES
            add_other_metric(resamples, obs, pred, func, met)
        else:
            pearson_array = ['r_lin', 'r_log']
            for rs in pearson_array:
                # r_log IS THE CORRELATION OF THE LOGS, AS IN calc_pearson
                if rs == 'r_log':
                    resamples.add_pearson(flux_metric_mapping(rs), np.log10(obs), np.log10(pred))
                else:
                    resamples.add_pearson(flux_metric_mapping(rs), obs, pred)

    factors = ['fac10', 'fac2']
    for fac in factors:
        if fac == 'fac10':
            thresh = 1
        else:
            thresh = np.log10(2)
        temp = metrics.switch_error_func('LE', obs, pred)
        # 1 FOR PAIRS WITHIN THE FACTOR, 0 OTHERWISE: THE MEAN IS THE ORIGINAL count / len(temp)
        within = ((temp <= thresh) & (temp >= -thresh)).astype(float)
        resamples.add_mean(flux_metric_mapping(fac), within)

    # CHANGED: linear_fit IS np.polyfit(obs, pred, 1) FOR MANY RESAMPLES AT ONCE
    resamples.add_linear_fit((flux_metric_mapping('slope'), flux_metric_mapping('yint')),
        np.log10(obs), np.log10(pred))

    for key, error in resamples.standard_errors().items():
        flux_dict[key + ' Uncertainty'].append(error)
    return flux_dict


# NEW: MAR, RMSE, RMSLE, MdSA AND SPEARMAN (SEE calc_flux_uncertainties)
def add_other_metric(resamples, obs, pred, func, label):
    # CALLED ONCE SO BAD INPUT RAISES THE SAME ERRORS AS BEFORE
    func(obs, pred)
    key = flux_metric_mapping(label)
    obs = np.asarray(obs, dtype=float)
    pred = np.asarray(pred, dtype=float)
    if label == 'MAR':
        resamples.add_mean(key, pred / obs, statistic=np.mean)
    elif label == 'RMSE':
        resamples.add_mean(key, (pred - obs)**2, statistic=root_mean, transform=np.sqrt)
    elif label == 'RMSLE':
        resamples.add_mean(key, (np.log10(pred) - np.log10(obs))**2, statistic=root_mean, transform=np.sqrt)
    elif label == 'MdSA':
        resamples.add_median(key, np.abs(np.log(obs / pred)), statistic=exp_median_minus_one,
            transform=lambda m: np.exp(m) - 1.0)
    elif label == 'spearman':
        resamples.add_spearman(key, obs, pred)


# NEW: STATISTICS OF MANY RESAMPLES AT ONCE (ONE PER ROW), EACH EQUAL TO THE ORIGINAL ONE-RESAMPLE-AT-
# A-TIME CALCULATION. USED ON THE DRAWN PAIRS THEMSELVES WHEN A SHORTCUT DOES NOT APPLY (SEE SharedResamples)
def mean(values, axis=-1):
    # np.nanmean (np.mean IS FASTER AND THE SAME WHEN THERE ARE NO NaNs)
    if np.isnan(values).any():
        return np.nanmean(values, axis=axis)
    return np.mean(values, axis=axis)

def median(values, axis=-1):
    # statistics.median (np.median IS FASTER AND THE SAME WHEN THERE ARE NO NaNs)
    if np.isnan(values).any():
        return np.apply_along_axis(statistics.median, axis, values)
    return np.median(values, axis=axis)

def root_mean(values, axis=-1):
    # sqrt(sum / n), AS IN calc_RMSE AND calc_RMSLE
    return np.sqrt(np.sum(values, axis=axis) / values.shape[axis])

def exp_median_minus_one(values, axis=-1):
    # AS IN calc_MdSA
    return np.exp(np.median(values, axis=axis)) - 1.0

def pearson(x, y, axis=-1):
    # scipy.stats.pearsonr: NaN IF EITHER INPUT IS CONSTANT, THE PRODUCT OF THE SIGNS FOR TWO PAIRS
    constant = (x == x[..., :1]).all(axis=-1) | (y == y[..., :1]).all(axis=-1)
    if x.shape[-1] == 2:
        r = np.sign(x[..., 1] - x[..., 0]) * np.sign(y[..., 1] - y[..., 0])
    else:
        x = x - x.mean(axis=-1, keepdims=True)
        y = y - y.mean(axis=-1, keepdims=True)
        with np.errstate(divide='ignore', invalid='ignore'):
            r = np.sum(x * y, axis=-1) / np.sqrt(np.sum(x * x, axis=-1) * np.sum(y * y, axis=-1))
        r = np.clip(r, -1.0, 1.0)
    return np.where(constant, np.nan, r)

def linear_fit(x, y):
    # np.polyfit(x, y, 1) FOR EACH ROW; ROWS WITH ALL x EQUAL OR A NON-FINITE VALUE USE np.polyfit ITSELF
    x2, y2 = np.atleast_2d(x), np.atleast_2d(y)
    xm = x2 - x2.mean(axis=1, keepdims=True)
    ym = y2 - y2.mean(axis=1, keepdims=True)
    with np.errstate(divide='ignore', invalid='ignore'):
        slope = np.sum(xm * ym, axis=1) / np.sum(xm * xm, axis=1)
        yint = y2.mean(axis=1) - slope * x2.mean(axis=1)
    special = (x2 == x2[:, :1]).all(axis=1) | ~np.isfinite(x2).all(axis=1) | ~np.isfinite(y2).all(axis=1)
    for i in np.flatnonzero(special):
        slope[i], yint[i] = np.polyfit(x2[i], y2[i], 1)
    if np.ndim(x) == 1:
        return slope[0], yint[0]
    return slope, yint


# NEW: STANDARD ERRORS OF MANY STATISTICS OF THE SAME n PAIRS, ALL FROM ONE SET OF
# config.uncert_n_resamples RESAMPLES. EACH RESAMPLE DRAWS n PAIRS WITH REPLACEMENT, AS stats.bootstrap
# DID, AND A STANDARD ERROR IS THE STANDARD DEVIATION (ddof=1) OF A STATISTIC OVER THE RESAMPLES, AS IN
# stats.bootstrap. SHARING RESAMPLES DOES NOT CHANGE ANY ONE STATISTIC'S RESULT: EACH STILL COMES FROM
# config.uncert_n_resamples INDEPENDENT RESAMPLES OF THE n PAIRS.
#   AVERAGES, AND PEARSON AND LINEAR FITS (WHICH FOLLOW FROM AVERAGES), USE HOW MANY TIMES EACH PAIR WAS
#     DRAWN: ONE MATRIX PRODUCT GIVES EVERY AVERAGE OF A BATCH OF RESAMPLES, WITHOUT RESAMPLED COPIES
#   MEDIANS ARE DRAWN DIRECTLY, WITHOUT RESAMPLES (SEE resampled_medians)
#   SPEARMAN ALSO USES HOW MANY TIMES EACH PAIR WAS DRAWN (SEE spearman_from_counts)
#   VALUES THAT ARE NOT ALL FINITE USE THE DRAWN PAIRS THEMSELVES
class SharedResamples:

    def __init__(self, n):
        self.n = n
        self.columns = []           # PER-PAIR VALUES WHOSE AVERAGE OVER EACH RESAMPLE IS NEEDED
        self.batch_statistics = {}  # KEY(S): FUNCTION OF (index, counts, averages) FOR ONE BATCH OF RESAMPLES
        self.results = {}           # KEY: THE STATISTIC OF EVERY RESAMPLE, ALREADY DRAWN

    def add_column(self, values):
        # THE SAME VALUES ARE AVERAGED ONCE (E.G. log10(obs) AND log10(pred) FOR r_log AND THE LINEAR FIT)
        for i, column in enumerate(self.columns):
            if np.array_equal(column, values):
                return i
        self.columns.append(values)
        return len(self.columns) - 1

    def add_moments(self, x, y):
        # COLUMNS FOR THE AVERAGES OF x, y, x^2, y^2 AND xy, CENTERED ON THE AVERAGES OF ALL PAIRS
        x, y = x - x.mean(), y - y.mean()
        return [self.add_column(v) for v in (x, y, x * x, y * y, x * y)]

    def add_mean(self, key, values, statistic=mean, transform=None):
        # statistic IS AN AVERAGE (transform OF AN AVERAGE)
        values = np.asarray(values, dtype=float)
        if np.isfinite(values).all():
            column = self.add_column(values)
            if transform is None:
                self.batch_statistics[key] = lambda index, counts, averages: averages[:, column]
            else:
                self.batch_statistics[key] = lambda index, counts, averages: transform(averages[:, column])
        else:
            self.batch_statistics[key] = lambda index, counts, averages: statistic(values[index], axis=-1)

    def add_median(self, key, values, statistic=median, transform=None):
        # statistic IS A MEDIAN (transform OF A MEDIAN)
        values = np.asarray(values, dtype=float)
        if not np.isnan(values).any():
            medians = resampled_medians(values)
            self.results[key] = medians if transform is None else transform(medians)
        else:
            self.batch_statistics[key] = lambda index, counts, averages: statistic(values[index], axis=-1)

    def add_pearson(self, key, x, y):
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        if np.isfinite(x).all() and np.isfinite(y).all():
            columns = self.add_moments(x, y)
            self.batch_statistics[key] = lambda index, counts, averages: pearson_from_moments(
                averages[:, columns], x, y, index)
        else:
            self.batch_statistics[key] = lambda index, counts, averages: pearson(x[index], y[index])

    def add_linear_fit(self, keys, x, y):
        # keys = (SLOPE KEY, INTERCEPT KEY)
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        if np.isfinite(x).all() and np.isfinite(y).all():
            columns = self.add_moments(x, y)
            self.batch_statistics[keys] = lambda index, counts, averages: linear_fit_from_moments(
                averages[:, columns], x, y, index)
        else:
            self.batch_statistics[keys] = lambda index, counts, averages: linear_fit(x[index], y[index])

    def add_spearman(self, key, x, y):
        x_groups, y_groups = rank_groups(np.asarray(x, dtype=float)), rank_groups(np.asarray(y, dtype=float))
        self.batch_statistics[key] = lambda index, counts, averages: spearman_from_counts(
            counts, x_groups, y_groups)

    def standard_errors(self):
        n, n_resamples = self.n, config.uncert_n_resamples
        values = {key: [] for key in self.batch_statistics}
        if self.batch_statistics:
            # ABOUT 10 ARRAYS OF batch x n 8-BYTE NUMBERS FIT IN config.uncert_batch_mb (MOST ARE 4-BYTE)
            batch = int(np.clip(config.uncert_batch_mb * 2**20 // (80 * n), 1, n_resamples))
            columns = np.column_stack(self.columns) if self.columns else None
            for start in range(0, n_resamples, batch):
                size = min(batch, n_resamples - start)
                index = get_rng().integers(0, n, (size, n), dtype=np.int32)
                # HOW MANY TIMES EACH PAIR WAS DRAWN IN EACH RESAMPLE
                # (ONE RESAMPLE AT A TIME WHEN n IS LARGE: ITS COUNTS STAY IN THE PROCESSOR'S CACHE)
                if n >= 1000:
                    counts = np.empty((size, n), dtype=np.int32)
                    for row in range(size):
                        counts[row] = np.bincount(index[row], minlength=n)
                else:
                    flat = index + n * np.arange(size, dtype=np.int32)[:, None]
                    counts = np.bincount(flat.ravel(), minlength=size * n).reshape(size, n).astype(np.int32)
                # EVERY AVERAGE OF EVERY RESAMPLE AT ONCE
                averages = (counts.astype(float) @ columns) / n if columns is not None else None
                for key, statistic in self.batch_statistics.items():
                    values[key].append(statistic(index, counts, averages))
        results = dict(self.results)
        for key, batches in values.items():
            if isinstance(key, tuple):
                for i, k in enumerate(key):
                    results[k] = np.concatenate([b[i] for b in batches])
            else:
                results[key] = np.concatenate(batches)
        return {key: np.std(v, ddof=1) for key, v in results.items()}


# NEW: THE MEDIAN OF EACH OF config.uncert_n_resamples RESAMPLES OF values, DRAWN WITHOUT RESAMPLING.
# DRAWING n POSITIONS FROM 1..n WITH REPLACEMENT IS THE SAME AS ceil(n U) FOR n UNIFORM U ON (0, 1),
# AND ceil(n U) KEEPS THE ORDER OF THE U, SO THE k-TH SMALLEST DRAWN POSITION IS ceil(n U_(k)). U_(k),
# THE k-TH SMALLEST OF n UNIFORMS, IS Beta(k, n - k + 1); THE NEXT ONE IS U_(k) + (1 - U_(k)) W, WHERE
# W = 1 - V^(1 / (n - k)) FOR A NEW UNIFORM V IS THE SMALLEST OF n - k UNIFORMS. THE MEDIAN IS THE
# SORTED VALUE AT THE MIDDLE POSITION (n ODD) OR THE AVERAGE OF THE TWO MIDDLE ONES (n EVEN), AS
# np.median GIVES FOR A RESAMPLE
def resampled_medians(values):
    s = np.sort(values)
    n = len(s)
    n_resamples = config.uncert_n_resamples
    k = (n + 1) // 2
    u = get_rng().beta(k, n - k + 1, size=n_resamples)
    lower = s[np.clip(np.ceil(n * u).astype(int), 1, n) - 1]
    if n % 2 == 1:
        return lower
    w = -np.expm1(np.log(get_rng().random(n_resamples)) / (n - k))
    upper = s[np.clip(np.ceil(n * (u + (1 - u) * w)).astype(int), 1, n) - 1]
    return (lower + upper) / 2


# NEW: SPEARMAN OF EACH RESAMPLE FROM HOW MANY TIMES EACH PAIR WAS DRAWN (counts), WITHOUT RESAMPLED
# COPIES. A VALUE DRAWN a TIMES, WITH t DRAWS AT OR BELOW IT, HAS AVERAGE RANK t - (a - 1) / 2, AS IN
# scipy.stats.rankdata. SPEARMAN IS THE PEARSON CORRELATION OF THE n DRAWN PAIRS' RANKS, WHOSE AVERAGE IS
# (n + 1) / 2. EVERYTHING IS DONE WITH 2 x RANK, AN INTEGER, IN THE ORDER OF x, SO THE SUMS ARE EXACT. A
# CONSTANT x OR y GIVES NaN, AS IN scipy.stats.spearmanr
def spearman_from_counts(counts, x_groups, y_groups):
    n = counts.shape[1]
    x_order, x_group = x_groups[0], x_groups[2]
    x_counts = np.take(counts, x_order, axis=1)
    x_ranks, x_sum = doubled_ranks(x_counts, *x_groups[1:])
    y_ranks, y_sum = doubled_ranks(np.take(counts, y_groups[0], axis=1), *y_groups[1:])
    # x's AND y's RANKS OF THE PAIRS, IN THE ORDER OF x
    if x_ranks.shape[1] < n:
        x_ranks = np.take(x_ranks, x_group[x_order], axis=1)
    y_ranks = np.take(y_ranks, y_groups[2][x_order], axis=1)
    cross = np.einsum('ij,ij,ij->i', x_counts, x_ranks, y_ranks, dtype=np.int64)
    x_variance, y_variance = x_sum / n - (n + 1)**2, y_sum / n - (n + 1)**2
    with np.errstate(divide='ignore', invalid='ignore'):
        r = (cross / n - (n + 1)**2) / np.sqrt(x_variance * y_variance)
    # ALL DRAWN x (OR y) EQUAL: THE VARIANCE IS 0 (OTHERWISE IT IS AT LEAST n - 1)
    r[(x_variance < 0.5) | (y_variance < 0.5)] = np.nan
    return r

# NEW: THE ORDER OF THE PAIRS BY VALUE, WHERE EACH RUN OF EQUAL VALUES STARTS IN THAT ORDER, AND THE RUN
# EACH PAIR'S VALUE IS IN
def rank_groups(values):
    order = np.argsort(values, kind='stable')
    is_start = np.r_[True, values[order][1:] != values[order][:-1]]
    group = np.empty(len(values), dtype=int)
    group[order] = np.cumsum(is_start) - 1
    return order, np.flatnonzero(is_start), group

# NEW: 2 x AVERAGE RANK OF EACH DISTINCT VALUE (t AND a AS IN spearman_from_counts), GIVEN HOW MANY TIMES
# EACH PAIR WAS DRAWN IN VALUE ORDER, AND THE SUM OVER THE DRAWS OF (2 x RANK)^2
def doubled_ranks(sorted_counts, starts, group):
    drawn = sorted_counts
    if len(starts) < sorted_counts.shape[1]:
        drawn = np.add.reduceat(sorted_counts, starts, axis=1)
    ranks = np.cumsum(drawn, axis=1, dtype=np.int32)
    ranks *= 2
    ranks -= drawn
    ranks += 1
    return ranks, np.einsum('ij,ij,ij->i', drawn, ranks, ranks, dtype=np.int64)


# NEW: PEARSON AND LINEAR FIT OF EACH RESAMPLE FROM ITS AVERAGES OF x, y, x^2, y^2 AND xy (add_moments).
# WHERE A RESAMPLE'S x OR y IS CONSTANT OR NEARLY SO, THESE AVERAGES CANCEL AND LOSE PRECISION, SO
# THOSE RESAMPLES ARE CALCULATED FROM THEIR DRAWN PAIRS
def pearson_from_moments(averages, x, y, index):
    mx, my, mxx, myy, mxy = averages.T
    vx, vy = mxx - mx**2, myy - my**2
    with np.errstate(divide='ignore', invalid='ignore'):
        r = np.clip((mxy - mx * my) / np.sqrt(vx * vy), -1.0, 1.0)
    for row in np.flatnonzero((vx <= 1e-6 * mxx) | (vy <= 1e-6 * myy)):
        r[row] = pearson(x[index[row]], y[index[row]])
    return r

def linear_fit_from_moments(averages, x, y, index):
    mx, my, mxx, myy, mxy = averages.T
    vx = mxx - mx**2
    with np.errstate(divide='ignore', invalid='ignore'):
        slope = (mxy - mx * my) / vx
    yint = (my + y.mean()) - slope * (mx + x.mean())
    for row in np.flatnonzero(vx <= 1e-6 * mxx):
        slope[row], yint[row] = linear_fit(x[index[row]], y[index[row]])
    return slope, yint


def flux_label_mapping(label):
    map_dict = {
        'point_intensity': 'SEP Point Intensity',
        'peak_intensity_max': 'SEP Peak Intensity Max (Max Flux)',
        'peak_intensity': 'SEP Peak Intensity (Onset Peak)',
        'max_flux_in_pred_win': 'Max Flux in Prediction Window',
        'fluence': 'SEP Fluence'
    }

    mapped_label = map_dict[label]
    return mapped_label


def time_label_mapping(label):
    map_dict = {
        'peak_intensity_max_time': 'SEP Peak Intensity Max (Max Flux) Time',
        'peak_intensity_time': 'SEP Peak Intensity (Onset Peak) Time',
        'start_time': 'SEP Start Time',
        'threshold_crossing': 'SEP Threshold Crossing Time',
        'end_time': 'SEP End Time',
        'duration': 'SEP Duration',
        'last_data_to_issue_time': "Last Data Time to Issue Time"
    }
    mapped_label = map_dict[label]
    return mapped_label


def time_uncert_feeder(df, label, dict):

    mapped_label = time_label_mapping(label)
    pred_label = 'Predicted ' + mapped_label
    obs_label = 'Observed ' + mapped_label
    
    obs = df[obs_label]
    pred = df[pred_label]
    

    if type(obs.iloc[0]) == str:
        obs = [datetime.strptime(x, "%Y-%m-%d %H:%M:%S") for x in obs]
    if type(pred.iloc[0]) == str:
        pred = [datetime.strptime(x, "%Y-%m-%d %H:%M:%S") for x in pred]

    if len(pred) < 2:
        mean_metrics_list = ['E', 'AE']
        for met in mean_metrics_list:
            dict[time_metric_mapping(met) + ' Uncertainty'].append(np.nan)

        for met in mean_metrics_list:
            metric_label = met
            metric_label = "Med" + metric_label
            dict[time_metric_mapping(metric_label) + ' Uncertainty'].append(np.nan)
        return

    uncert_dict = calc_time_uncertainties(obs, pred)
    headers = dict.keys()
    for he in headers:
        if 'Uncertainty' in he:
            # CHANGED: THE NUMBER, NOT A ONE-ITEM LIST (report.py FORMATS NUMBERS)
            dict[he].append(uncert_dict[he][0])
    return

def calc_time_uncertainties(obs, pred):
    time_dict = metrics_dicts.initialize_time_dict()
    # NEW: pred - obs IN HOURS, CALCULATED ONCE, AND ONE SET OF RESAMPLES FOR ALL FOUR (SEE SharedResamples)
    td = time_differences(obs, pred)
    resamples = SharedResamples(len(td))
    mean_metrics_list = ['E', 'AE']
    for met in mean_metrics_list:
        values = np.abs(td) if met == 'AE' else td
        resamples.add_mean(time_metric_mapping(met), values)

    for met in mean_metrics_list:
        # CHANGED: THE ORIGINAL CHECKED FOR 'medAE', WHICH NEVER MATCHED ('AE' IS PASSED), SO THE MEDIAN
        # ABSOLUTE ERROR UNCERTAINTY USED SIGNED DIFFERENCES (validation.py USES ABSOLUTE ONES)
        values = np.abs(td) if met == 'AE' else td
        metric_label = "Med" + met
        resamples.add_median(time_metric_mapping(metric_label), values)

    for key, error in resamples.standard_errors().items():
        time_dict[key + ' Uncertainty'].append(error)
    return time_dict


# NEW: pred - obs IN HOURS
def time_differences(obs, pred):
    td = (np.atleast_1d(pred) - np.atleast_1d(obs))
    # CHANGED: DURATIONS ARE ALREADY HOURS; pd.Timedelta READ THEM AS NANOSECONDS
    if td.dtype.kind in 'iuf':
        return td.astype(float)
    try:
        td = [x.total_seconds()/(60*60) for x in td]
    except:
        td = [pd.Timedelta(x).total_seconds()/(60*60) for x in td]
    return np.asarray(td, dtype=float)


def flux_metric_mapping(metric_label):
    metrics = {
        'E': 'Mean Error (ME)',     
        'MedE': 'Median Error (MedE)',
        'Ratio': 'Mean Ratio',             
        'MedRatio': 'Median Ratio',
        'AE': 'Mean Absolute Error (MAE)',
        'MedAE': 'Median Absolute Error (MedAE)',     
        'LE': 'Mean Log Error (MLE)',
        'MedLE': 'Median Log Error (MedLE)',
        'ALE': 'Mean Absolute Log Error (MALE)',
        'MedALE': 'Median Absolute Log Error (MedALE)',
        'RMSE': 'Root Mean Square Error (RMSE)',
        'RMSLE': 'Root Mean Square Log Error (RMSLE)',  
        'PE': 'Mean Percent Error (MPE)',     
        'APE': 'Mean Absolute Percent Error (MAPE)',
        'SPE': 'Mean Symmetric Percent Error (MSPE)',                  
        'SAPE': 'Mean Symmetric Absolute Percent Error (SMAPE)',                
        'r_lin':  "Pearson Correlation Coefficient (Linear)",
        'r_log': "Pearson Correlation Coefficient (Log)",
        'MAR': 'Mean Accuracy Ratio (MAR)',
        'MdSA': "Median Symmetric Accuracy (MdSA)",
        'spearman': 'Spearman Correlation Coefficient (Linear)',
        'fac2': 'Percentage within a factor of 2 (%)',
        'fac10': 'Percentage within an Order of Magnitude (%)',
        'slope': 'Linear Regression Slope',
        'yint': 'Linear Regression y-intercept'
    }
    return metrics[metric_label]


def time_metric_mapping(metric_label):
    metrics = {
        'E': 'Mean Error (pred - obs)',
        'MedE': 'Median Error (pred - obs)',
        'AE': 'Mean Absolute Error (|pred - obs|)',
        'MedAE': 'Median Absolute Error (|pred - obs|)'
    }

    return metrics[metric_label]



def probability_uncert_feeder(df, label, dict):
    
    mapped_label = 'SEP Probability'
    pred_label = 'Predicted ' + mapped_label
    obs_label = 'Observed ' + mapped_label
    all_clear_true =  df[df['Observed SEP Probability'] == 0.0]
    all_clear_false = df[df['Observed SEP Probability'] == 1.0]


    
    # CHANGED: EVERY RESAMPLE'S SCORES ARE KEPT. prob_dict WAS REPLACED ON EACH PASS OF THE LOOP, SO
    # ONLY THE LAST RESAMPLE WAS KEPT AND EVERY UNCERTAINTY WAS 0.0 (OR NaN). THE SCORES COME FROM
    # resampled_probability_scores INSTEAD OF A LOOP OVER RESAMPLES
    pred_0 = all_clear_true[pred_label].to_numpy(dtype=float)
    pred_1 = all_clear_false[pred_label].to_numpy(dtype=float)
    obs_all = np.concatenate([all_clear_true[obs_label].to_numpy(dtype=float),
                              all_clear_false[obs_label].to_numpy(dtype=float)])
    pred_all = np.concatenate([pred_0, pred_1])
    # CALLED ONCE SO BAD INPUT RAISES THE SAME ERRORS AS BEFORE
    for func in [metrics.calc_brier, metrics.calc_brier_skill, metrics.calc_spearman]:
        func(obs_all, pred_all)
    prob_dict = resampled_probability_scores(pred_0, pred_1)

    for met in prob_dict.keys():
        dict[prob_metric_mapping(met)+ ' Uncertainty'].append(np.nanstd(prob_dict[met]))


    


    return


# NEW: BRIER SCORE, BRIER SKILL SCORE, SPEARMAN, AND AREA UNDER THE ROC CURVE FOR EACH RESAMPLE OF
# round(config.uncert_fraction x n) ROWS OF EACH OBSERVED GROUP (AS pandas sample DRAWS THEM). EACH
# SCORE ONLY DEPENDS ON HOW MANY RESAMPLED ROWS OF EACH GROUP HAVE EACH DISTINCT PROBABILITY:
#   BRIER: AVERAGE OF (PROBABILITY - OBSERVED)^2 (metrics.calc_brier)
#   BRIER SKILL: 1 - BRIER / BRIER OF ALWAYS PREDICTING 0.033 (metrics.calc_brier_skill)
#   SPEARMAN: CORRELATION OF THE AVERAGE RANKS OF THE OBSERVED (0s THEN 1s) AND PREDICTED VALUES
#   AREA UNDER THE ROC CURVE: CHANCE AN EVENT'S PROBABILITY IS ABOVE A NON-EVENT'S, TIES COUNTING HALF
#     (THE SAME AS THE AREA FROM skl.roc_curve AND skl.auc)
def resampled_probability_scores(pred_0, pred_1):
    values, positions = np.unique(np.concatenate([pred_0, pred_1]), return_inverse=True)
    positions = positions.reshape(-1)
    positions_0, positions_1 = positions[:len(pred_0)], positions[len(pred_0):]
    m_0 = round(config.uncert_fraction * len(pred_0))
    m_1 = round(config.uncert_fraction * len(pred_1))
    m, g = m_0 + m_1, len(values)
    n_resamples = config.uncert_n_resamples
    scores = {'brier_score': [], 'brier_skill': [], 'spearman': [], 'roc_auc': []}
    if m == 0:
        return {met: np.full(n_resamples, np.nan) for met in scores}
    # BRIER SCORE OF ALWAYS PREDICTING 0.033, AS IN metrics.calc_brier_skill
    climatology = (m_0 * 0.033**2 + m_1 * (1 - 0.033)**2) / m
    mean_rank = (m + 1) / 2
    # ONE GENERATOR PER GROUP, SEEDED FROM get_rng(), SO THE RESULTS DO NOT DEPEND ON THE BATCH SIZE
    rng_0, rng_1 = [np.random.default_rng(seed) for seed in get_rng().integers(2**63, size=2)]
    batch = int(np.clip(config.uncert_batch_mb * 2**20 // (80 * max(m, g)), 1, n_resamples))
    for start in range(0, n_resamples, batch):
        size = min(batch, n_resamples - start)
        a_0 = drawn_counts(rng_0, positions_0, m_0, size, g)
        a_1 = drawn_counts(rng_1, positions_1, m_1, size, g)
        brier = (a_0 @ values**2 + a_1 @ (1 - values)**2) / m
        scores['brier_score'].append(brier)
        scores['brier_skill'].append(1 - brier / climatology)
        # SPEARMAN: THE OBSERVED RANKS ARE (m_0 + 1) / 2 FOR THE 0s AND m_0 + (m_1 + 1) / 2 FOR THE 1s, SO
        # THEIR COVARIANCE WITH THE PREDICTED RANKS IS (SUM OF THE 1s' RANKS - m_1 x MEAN RANK) / 2, AND
        # THEIR VARIANCE IS m_0 m_1 / 4. AUC: FOR EACH EVENT, THE NON-EVENTS BELOW IT PLUS HALF OF THOSE
        # TIED WITH IT, DIVIDED BY m_0 m_1
        a = a_0 + a_1
        ranks = np.cumsum(a, axis=1) - (a - 1) / 2
        with np.errstate(divide='ignore', invalid='ignore'):
            covariance = (np.sum(a_1 * ranks, axis=1) - m_1 * mean_rank) / 2
            variance = np.sum(a * ranks**2, axis=1) / m - mean_rank**2
            r = covariance / np.sqrt(m_0 * m_1 / 4 * variance)
            r[(a > 0).sum(axis=1) == 1] = np.nan
            scores['spearman'].append(r)
            below_0 = np.cumsum(a_0, axis=1) - a_0
            scores['roc_auc'].append(np.sum(a_1 * (below_0 + a_0 / 2), axis=1) / (m_0 * m_1))
    return {met: np.concatenate(v) for met, v in scores.items()}


# NEW: FOR size RESAMPLES OF m ROWS (WITH REPLACEMENT), HOW MANY ROWS HAVE EACH OF g POSITIONS
def drawn_counts(rng, positions, m, size, g):
    if m == 0:
        return np.zeros((size, g))
    index = rng.integers(0, len(positions), (size, m))
    flat = positions[index] + g * np.arange(size)[:, None]
    return np.bincount(flat.ravel(), minlength=size * g).reshape(size, g).astype(float)


def roc_call_bootstrapper(obs, pred):
    # I dont want to create the plots for ROC so not doing the call to the metrics.py instead I am 
    # creating the metric here
    def wrapper(obs, pred):
        fpr, tpr, thresholds = skl.roc_curve(obs, pred)
        roc_auc = skl.auc(fpr, tpr)
        return roc_auc
    
    return stats.bootstrap((obs, pred), statistic=wrapper, method='basic', vectorized = False, paired = True, n_resamples = config.uncert_n_resamples)


def prob_metric_mapping(metric_label):
    metrics = {
        'brier_score': 'Brier Score',
        'brier_skill': 'Brier Skill Score',
        'spearman': 'Spearman Correlation Coefficient',
        'roc_auc': 'Area Under ROC Curve'
    }

    return metrics[metric_label]



def all_clear_uncert_feeder(df, label, dict):
    """ 
    This is the most different from the rest of the uncertainies
    as it won't use the scipy library for its bootstrapping. 
    I manually resample by splitting the Observed All-Clear False
    and True into seperate arrays, then take 80% of each array for
    the resampling. This preserves the biased dataset and ensures
    any all clear metric that is influenced by dataset bias will retain 
    that bias (looking at you HSS). After resampling, I calculate the 
    metrics, then the standard devaition will be found for each metric
    which will be the uncertainty.

    """
    pred_label = 'Predicted SEP All Clear'
    obs_label = 'Observed SEP All Clear'
    df = df.loc[(df['All Clear Match Status'] != 'Ongoing SEP Event')]
    df = df.dropna(subset='All Clear Match Status')
    all_clear_true =  df[df['Observed SEP All Clear'] == True]
    all_clear_false = df[df['Observed SEP All Clear'] == False]
    if len(all_clear_false) < 2 or len(all_clear_true) < 2:
        headers = dict.keys()
        for he in headers:
            if 'Uncertainty' in he:
                dict[he].append(np.nan)
        return
    n_resamples = config.uncert_n_resamples
    scores = scores_dict()
    # CHANGED: THE SCORES ONLY DEPEND ON HOW MANY RESAMPLED ROWS OF EACH GROUP WERE PREDICTED True,
    # False, OR NEITHER, SO THOSE COUNTS ARE DRAWN DIRECTLY (SAME DISTRIBUTION AS DRAWING THE ROWS),
    # AND EACH DISTINCT TABLE IS SCORED ONCE
    true_counts = resample_counts(all_clear_true[pred_label], n_resamples)
    false_counts = resample_counts(all_clear_false[pred_label], n_resamples)
    tables = {}
    for n in range(n_resamples):
        # (HITS, MISSES, FALSE ALARMS, CORRECT NEGATIVES)
        table = (false_counts[n, 1], false_counts[n, 0], true_counts[n, 1], true_counts[n, 0])
        if table not in tables:
            tables[table] = contingency_scores_from_counts(*table)
        trials_scores = tables[table]
        for met in trials_scores:
            scores[met].append(trials_scores[met])

    std_mapping = [("All Clear 'True Positives' (Hits) Uncertainty", "TP"),
                    ("All Clear 'False Positives' (False Alarms) Uncertainty", "FP"),
                    ("All Clear 'True Negatives' (Correct Negatives) Uncertainty", "TN"),
                    ("All Clear 'False Negatives' (Misses) Uncertainty", "FN"),
                    ("Percent Correct Uncertainty", "PC"), ("Bias Uncertainty", "B"),
                    ("Hit Rate Uncertainty", "H"), ("False Alarm Rate Uncertainty", "F"),
                    ("False Negative Rate Uncertainty", "FNR"), ("Frequency of Misses Uncertainty", "FOM"),
                    ("Frequency of Hits Uncertainty", "FOH"), ("Probability of Correct Negatives Uncertainty", "POCN"),
                    ("Frequency of Correct Negatives Uncertainty", "FOCN"), ("False Alarm Ratio Uncertainty", "FAR"),
                    ("False Alarm Event Ratio Uncertainty", 'FAER'), ("Tau Uncertainty", "Tau"),
                    ("Detection Failure Ratio Uncertainty", "DFR"), ("Threat Score Uncertainty", "TS"),
                    ("Odds Ratio Uncertainty", "OR"), ("Gilbert Skill Score Uncertainty", "GSS"),
                    ("True Skill Statistic Uncertainty", "TSS"), ("Heidke Skill Score Uncertainty", "HSS"),
                    ("Odds Ratio Skill Score Uncertainty", 'ORSS'), ("Symmetric Extreme Dependency Score Uncertainty", "SEDS"),
                    ("F1 Score Uncertainty", "FONE"), ("F2 Score Uncertainty", "FTWO"), ("Fhalf Score Uncertainty", "FHALF"),
                    ('Prevalence Uncertainty', "PREV"), ("Matthew Correlation Coefficient Uncertainty", "MCC"),
                    ("Informedness Uncertainty", "INFORM"), ("Markedness Uncertainty", "MARK"),
                    ("Prevalence Threshold Uncertainty", "PT"), ("Balanced Accuracy Uncertainty", "BA"),
                    ("Fowlkes-Mallows Index Uncertainty", "FM")
                    
                    ]

    for label_key, metric_key in std_mapping:
        dict[label_key].append(np.nanstd(scores[metric_key]))

    return


# NEW: FOR EACH RESAMPLE OF round(0.75 x len(pred)) ROWS, HOW MANY WERE PREDICTED True, False, OR NEITHER
def resample_counts(pred, n_resamples):
    n_true = int((pred == True).sum())
    n_false = int((pred == False).sum())
    shares = [n_true / len(pred), n_false / len(pred), (len(pred) - n_true - n_false) / len(pred)]
    return get_rng().multinomial(round(0.75 * len(pred)), shares, size=n_resamples)


def build_contingency_table(obs, pred):
    """
    HITS:  obs = False, pred = False
    MISSES: obs = False, pred = True
    FALSE ALARMS: obs = True, pred = False
    CORRECT NEGATIVES: obs = True, pred = True
    """
    result = (obs == False) & (pred == False)
    h = result.sum(axis=0)
    
    #MISSES: obs = False, pred = True
    result = (obs == False) & (pred == True)
    m = result.sum(axis=0)
    
    #FALSE POSITIVE: obs = True, pred = False
    result = (obs == True) & (pred == False)
    f = result.sum(axis=0)

    #TRUE NEGATIVES: obs = True, pred = True
    result = (obs == True) & (pred == True)
    c = result.sum(axis=0)



    return h, m, f, c


def contingency_uncertainty(obs, pred):
    h, m, f, c = build_contingency_table(obs, pred)
    return contingency_scores_from_counts(h, m, f, c)


# NEW: SPLIT OUT OF contingency_uncertainty SO THE ALL CLEAR LOOP CAN SCORE COUNTS
def contingency_scores_from_counts(h, m, f, c):
    scores = metrics.contingency_scores(h,m,f,c)

    tau = 1 - (np.sqrt((f/(c + f))**2 + (m/(h + m))**2)/np.sqrt(2))
    scores['Tau'] = tau
    return scores


def scores_dict():
    scores = {
        'TP': [],
        'FN': [],
        'FP': [],
        'TN': [],
        'PC': [],                           # Accuracy, Percent Correct
        'B': [],                          # Bias, Precision
        'H': [],                            # Hit Rate, Probability of Detection, Recall, Sensitivity
        'FAR': [],                          # False Alarm Ratio
        'F': [],                            # False Alarm Rate
        'FNR': [],                           # False Negative Rate, Miss Rate
        'FOH': [],                          # Frequency of Hits
        'FOM': [],                          # Frequency of Misses
        'POCN': [],                         # Probability of Correct Negatives, Specificity, Selectivity
        'FAER': [],
        'Tau': [],
        'DFR': [],                          # Detection Failure Ratio
        'FOCN': [],                         # Frequency of Correct Negatives
        'TS': [],                         # Threat Score, Critical success index
        'OR': [],                         # Odds Ratio
        'GSS': [],                      # Gilbert Skill score
        'TSS': [],      # True Skill Score
        'HSS': [], # Heidke Skill Score
        'ORSS': [],       # Odds Ratio Skill Score
        'SEDS': [],                    # Symmetric Extreme Dependency Score
        'FONE': [],                    # F_beta (1)
        'FTWO': [],                    # F_beta (2)
        'FHALF': [],                 # F_beta (0.5)
        'PREV': [],                         # Prevalence 
        'MCC': [],                       # Matthew Correlation Coefficient, Phi Coefficient
        'INFORM': [], # Informedness
        'MARK': [],  # Markedness
        'PT': [],                         # Prevalence Threshold
        'BA': [], # Balanced Accuracy
        'FM': [],  # Fowlkes-Mallows Index (Geometric mean of precision and recall)
    }
    return scores



def time_profile_uncertainties(error_dict, dict):

    n_resamples = config.uncert_n_resamples
    for key in error_dict.keys():    
        # CHANGED: THE SPREAD OF ALL VALUES DRAWN IN n_resamples SAMPLES OF 75% ONLY DEPENDS ON HOW
        # OFTEN EACH VALUE IS DRAWN, SO THOSE COUNTS ARE DRAWN DIRECTLY (SAME DISTRIBUTION)
        values = pd.Series(error_dict[key]).to_numpy(dtype=float)
        if len(values) == 0:
            dict[key + ' Uncertainty'].append(np.nan)
            continue
        counts = get_rng().multinomial(n_resamples * round(0.75 * len(values)), np.full(len(values), 1 / len(values)))
        drawn = (counts > 0) & ~np.isnan(values)
        w, v = counts[drawn], values[drawn]
        average = np.sum(w * v) / np.sum(w)
        dict[key + ' Uncertainty'].append(np.sqrt(np.sum(w * (v - average)**2) / np.sum(w)))


    return
