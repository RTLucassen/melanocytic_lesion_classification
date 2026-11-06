"""
Worklist prioritisation simulation.

Simulates a pathologist's worklist by repeatedly drawing a random set of
specimens (with replacement) from the test set, and compares how early the
malignant and intermediate specimens are reached when the worklist is
reviewed in:
- random order (baseline, i.e., order of arrival),
- AI-prioritised order (sorted by predicted severity),
- oracle order (sorted by true severity, i.e., the best possible ordering).

It is also compared how early the specimens that require IHC staining are
reached, for worklists with only the specimens from the years for which it is
known whether IHC staining was performed.
Optionally (simulate_ihc_requests), it is also simulated for every specimen in
a worklist whether IHC staining would be requested, based on the observed
probability for its subtype.
The confidence bands of the cumulative curves (malignant and intermediate
specimens, and observed IHC requests) are calculated by repeating the
simulation for bootstrap resamples of the specimens in the test set.
"""

import argparse
import ast
import datetime
import json
from pathlib import Path

import matplotlib as mpl
# make text remain as editable text objects (not outlined paths) when the
# saved .eps is opened in Illustrator, Inkscape, etc.
mpl.rcParams['pdf.fonttype'] = 42
mpl.rcParams['ps.fonttype'] = 42

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

path = r'/Volumes/Extreme SSD/melanocytic_lesion_subtyping/experiments/diagnostic_category_prediction/100_diagnostic_category_prediction_H-optimus-1_nevus_balanced__clinical_feat_0_ensemble/test_log_reg/predictions.xlsx'

# categories from least to most severe, used to select a single ground truth
# label for specimens with multiple true labels, and to order the worklist
# (most severe first)
severity_order = ['benign', 'intermediate', 'malignant']
# true labels of these classes are disregarded
disregarded_classes = ['non-melanocytic_lesions']
# number of specimens in each simulated worklist: either a fixed number, or a
# distribution that the number is sampled from for every worklist, specified
# as the name of a method of the numpy random generator and its arguments,
# e.g. ('poisson', {'lam': 25}), ('integers', {'low': 10, 'high': 40, 'endpoint': True}),
# or ('choice', {'a': [15, 20, 30, 45]}) for an observed set of worklist sizes;
# 'cases_per_day' samples from the observed numbers of cases accessioned per
# day (days without cases excluded), as shown in cases_per_day_histogram.py
worklist_size = 'cases_per_day'
# accession date of every case, used for the 'cases_per_day' distribution
accession_dates_path = r''
# sampled numbers of specimens are rounded and limited to this minimum
min_worklist_size = 1
n_simulations = 10000
# number of random orderings of the test set to calculate the AUC for
n_random_orderings = 10000
# number of bootstrap resamples of the test set to calculate the confidence
# intervals of the AUC and C-index for (percentile method)
n_bootstraps = 10000
confidence_level = 0.95
# number of bootstrap resamples of the test set to calculate the confidence
# bands of the cumulative curves for (pointwise percentile method), and
# the number of worklists that is simulated for every resample; the specimens
# are resampled, as for the confidence intervals of the AUC and C-index
# (the number of worklists is high, because the variation between the
# simulated worklists otherwise makes the confidence bands wider)
n_curve_bootstraps = 10000
n_simulation_iterations_per_bootstrap = 50000

# fractions of the worklist for which the fraction of the target specimens
# that has been reached is calculated (cumulative figure)
worklist_fractions = np.linspace(0, 1, 101)
# fractions of the worklist for which the cumulative results are printed
reported_fractions = [0.1, 0.2, 0.3, 0.5]

# whether the IHC requests are also simulated based on the observed probability
# for the subtype of each specimen; if False, only the experiment with the
# observed IHC requests is performed
simulate_ihc_requests = False
# subtypes of every specimen (list of subtypes in the 'categories' column),
# used to simulate whether IHC staining would be requested
dataset_path = r''
# for every subtype and every frequent combination of subtypes: the rank from
# most common (1) to rarest, and the probability that IHC staining is requested
# (observed fraction of the cases from 2021-2023 with non-H&E slides);
# calculated using create_IHC_probabilities.py
combination_separator = ' + '
ihc_probabilities = {
    'compound nevus': {'rank': 1, 'probability': 0.4097},
    'dermal nevus': {'rank': 2, 'probability': 0.0908},
    'superficial spreading melanoma': {'rank': 3, 'probability': 0.86},
    'junctional nevus': {'rank': 4, 'probability': 0.7143},
    'Spitz lesion': {'rank': 5, 'probability': 1.0},
    'melanoma in situ': {'rank': 6, 'probability': 0.9805},
    'dermal nevus + superficial spreading melanoma': {'rank': 7, 'probability': 0.8757},
    'blue nevus': {'rank': 8, 'probability': 0.4353},
    'WNT-activated deep penetrating / plexiform lesion': {'rank': 9, 'probability': 0.9796},
    'lentigo maligna': {'rank': 10, 'probability': 0.9683},
    'nodular melanoma': {'rank': 11, 'probability': 0.8226},
    'cutaneous metastasis': {'rank': 12, 'probability': 0.4762},
    'lentigo maligna melanoma': {'rank': 13, 'probability': 0.9398},
    'compound acral nevus': {'rank': 14, 'probability': 0.5581},
    'compound nevus + WNT-activated deep penetrating / plexiform lesion': {'rank': 15, 'probability': 0.9667},
    'nodular melanoma + cutaneous metastasis': {'rank': 16, 'probability': 0.7308},
    'recurrent nevus': {'rank': 17, 'probability': 0.5128},
    '(partial) desmoplastic / spindle cell melanoma': {'rank': 18, 'probability': 0.9744},
    'regressed melanoma': {'rank': 19, 'probability': 1.0},
    'dermal nevus + WNT-activated deep penetrating / plexiform lesion': {'rank': 20, 'probability': 0.9688},
    'dermal nevus + melanoma in situ': {'rank': 21, 'probability': 1.0},
    'acral lentiginous melanoma': {'rank': 22, 'probability': 0.875},
    'halo nevus': {'rank': 23, 'probability': 1.0},
    'compound nevus + superficial spreading melanoma': {'rank': 24, 'probability': 0.8696},
    'BAP1-inactivated lesion': {'rank': 25, 'probability': 1.0},
    'blue lesion': {'rank': 26, 'probability': 0.9474},
    'junctional acral nevus': {'rank': 27, 'probability': 0.6923},
    'acral lentiginous melanoma in situ': {'rank': 28, 'probability': 1.0},
    'pigmented epithelioid melanocytoma': {'rank': 29, 'probability': 1.0},
    'dermal acral nevus': {'rank': 30, 'probability': 0.3333},
}
# spreadsheet with for every specimen from 2021-2023 whether non-H&E slides
# are available (1) or not (0) in the 'non_HE_stain' column, used for the
# additional experiment with the observed instead of the simulated IHC requests
observed_ihc_path = r''
# only specimens of which the pa number starts with one of these prefixes are
# included in the experiment with the observed IHC requests
observed_ihc_prefixes = ('T21', 'T22', 'T23')

seed = 2
# number of repetitions of the sampling that are shown in an example figure
n_examples = 5

OUTPUT_NAME = 'worklist_simulation'

# the results of every run are saved in a separate folder next to the
# predictions, named after the time at which the run started, such that the
# results of earlier runs are not overwritten
run_start = datetime.datetime.now()
# settings of this run, saved with the results
settings = {
    'run_start': run_start.strftime('%Y-%m-%d %H:%M:%S'),
    'path': path,
    'severity_order': severity_order,
    'disregarded_classes': disregarded_classes,
    'worklist_size': worklist_size,
    'accession_dates_path': accession_dates_path,
    'min_worklist_size': min_worklist_size,
    'n_simulations': n_simulations,
    'n_random_orderings': n_random_orderings,
    'n_bootstraps': n_bootstraps,
    'confidence_level': confidence_level,
    'n_curve_bootstraps': n_curve_bootstraps,
    'n_simulation_iterations_per_bootstrap': n_simulation_iterations_per_bootstrap,
    'reported_fractions': reported_fractions,
    'simulate_ihc_requests': simulate_ihc_requests,
    'dataset_path': dataset_path,
    'observed_ihc_path': observed_ihc_path,
    'observed_ihc_prefixes': observed_ihc_prefixes,
    'seed': seed,
    'n_examples': n_examples,
}

parser = argparse.ArgumentParser(description="Run worklist prioritisation simulation")
parser.add_argument("--save_plots", action=argparse.BooleanOptionalAction, default=True)
parser.add_argument("--show_plots", action=argparse.BooleanOptionalAction, default=True)
args = parser.parse_args()

# --- Colors ---------------------------------------------------------------
ai_color = "#2a78d6"
random_color = "#6b6b6b"
oracle_color = "#1f1f1f"
category_colors = {'malignant': "#d9413f", 'intermediate': "#f2c230", 'benign': "#3f9e5a"}


def lighten(color, amount=0.75):
    """
    Blend a color with white. Used for the confidence bands instead of
    transparency, because the .eps format does not support transparency.

    Args:
        color:  Matplotlib color.
        amount:  Fraction with which the color is blended with white.

    Returns:
        color:  Blended color as an RGB tuple.
    """
    rgb = np.array(mpl.colors.to_rgb(color))
    return tuple(rgb + amount*(1 - rgb))


predictions_path = Path(path)
experiment_directory = predictions_path.parent.parent

with open(experiment_directory/'config.json', 'r') as f:
    config = json.loads(f.read())
labels = config['task_labels'][config['prediction_task']]

df = pd.read_excel(path)
y_true = np.array([ast.literal_eval(y) for y in df['y_true'].tolist()])
y_pred = np.array([ast.literal_eval(y) for y in df['y_pred'].tolist()])

# specimens can have multiple true labels, in which case the most severe
# category is selected as the single ground truth label
# (true labels of the disregarded classes are not taken into account)
severity_rank = np.array([-1 if label in disregarded_classes else severity_order.index(label) for label in labels])
y_true[:, severity_rank == -1] = 0
# specimens without any remaining true label are excluded
has_label = y_true.any(axis=1)
df, y_true, y_pred = df[has_label], y_true[has_label], y_pred[has_label]
most_severe_index = np.where(y_true == 1, severity_rank, -1).argmax(axis=1)
y_true_label = np.array(labels)[most_severe_index]
print(pd.Series(y_true_label).value_counts().to_string())

true_severity = severity_rank[most_severe_index]
# predicted severity: the predicted probabilities weighted by the severity
# of the category (benign = 0, intermediate = 1, malignant = 2), such that
# malignant specimens are ordered before intermediate specimens, and
# intermediate specimens before benign specimens
score = y_pred[:, severity_rank >= 0] @ severity_rank[severity_rank >= 0]
n_specimens = len(df)
# categories for which the position in the worklist is evaluated
target_classes = severity_order[:0:-1]


def select_ihc_group(subtypes):
    """
    Select the subtype or combination of subtypes that determines the probability
    that IHC staining is requested: the combination of subtypes if it is one of
    the frequent combinations, otherwise the rarest of the subtypes.

    Args:
        subtypes:  Subtypes of the specimen.

    Returns:
        group:  Name of the subtype or combination of subtypes.
    """
    for name in ihc_probabilities:
        if set(name.split(combination_separator)) == set(subtypes):
            return name
    return max(subtypes, key=lambda subtype: ihc_probabilities[subtype]['rank'])


# --- IHC probability ------------------------------------------------------
# probability that IHC staining is requested for each specimen
dataset = pd.read_excel(dataset_path, usecols=['pa_number_specimen', 'categories'])
dataset = dataset.set_index('pa_number_specimen')
subtypes = dataset['categories'].map(ast.literal_eval)
if simulate_ihc_requests:
    ihc_group = df['specimen_indices'].map(subtypes).map(select_ihc_group)
    ihc_probability = ihc_group.map(lambda group: ihc_probabilities[group]['probability']).to_numpy()
    print(f'Expected percentage of specimens for which IHC staining is requested: {100*ihc_probability.mean():.1f}%')

# --- Observed IHC ---------------------------------------------------------
# whether IHC staining was performed for each specimen from the selected years
observed_ihc = pd.read_excel(observed_ihc_path, usecols=['pa_number_specimen', 'non_HE_stain'])
observed_ihc = df['specimen_indices'].map(observed_ihc.set_index('pa_number_specimen')['non_HE_stain'])
is_selected_year = df['specimen_indices'].str.startswith(observed_ihc_prefixes)
# specimens for which it is unknown whether IHC staining was performed are excluded
observed_ihc_specimens = np.flatnonzero(is_selected_year & observed_ihc.notna())
observed_ihc = (observed_ihc == 1).to_numpy()
print(f'Specimens with observed IHC information: {len(observed_ihc_specimens)} of {is_selected_year.sum()} from '
      f"{', '.join(observed_ihc_prefixes)} (IHC staining performed: {100*observed_ihc[observed_ihc_specimens].mean():.1f}%)")


# --- Area under the ROC curve ---------------------------------------------
# for each severity cutoff, the categories at or above the cutoff are the
# positives (e.g., malignant vs intermediate + benign)
# separate random generator, so the simulated worklists are not affected
auc_rng = np.random.default_rng(seed)
random_scores = auc_rng.random((n_random_orderings, n_specimens))
# bootstrap resamples of the test set (specimens sampled with replacement),
# shared between the AUC and C-index
bootstrap_samples = []
while len(bootstrap_samples) < n_bootstraps:
    sample = auc_rng.choice(n_specimens, size=n_specimens, replace=True)
    # the AUC is undefined if a category is missing, in which case the
    # resample is redrawn
    if len(np.unique(true_severity[sample])) == len(np.unique(true_severity)):
        bootstrap_samples.append(sample)


def percentile_interval(values):
    """
    Compute the percentile confidence interval.

    Args:
        values:  Values of the bootstrap samples.

    Returns:
        interval:  Lower and upper bound of the confidence interval.
    """
    alpha = 1 - confidence_level
    return np.quantile(values, [alpha/2, 1 - alpha/2])


auc_records = []
for cutoff in range(len(severity_order)-1, 0, -1):
    is_positive = true_severity >= cutoff
    auc_ci_lower, auc_ci_upper = percentile_interval(
        [roc_auc_score(is_positive[sample], score[sample])
         for sample in tqdm(bootstrap_samples, desc=f'AUC bootstraps (cutoff {cutoff})')]
    )
    auc_records.append({
        'positive': ' + '.join(severity_order[:cutoff-1:-1]),
        'negative': ' + '.join(severity_order[cutoff-1::-1]),
        'n_positive': int(is_positive.sum()),
        'n_negative': int((~is_positive).sum()),
        # mean over random orderings of the test set
        'AUC_random': np.mean([roc_auc_score(is_positive, s)
                               for s in tqdm(random_scores, desc=f'AUC random orderings (cutoff {cutoff})')]),
        'AUC_AI': roc_auc_score(is_positive, score),
        'AUC_AI_CI_lower': auc_ci_lower,
        'AUC_AI_CI_upper': auc_ci_upper,
        # ordered by true severity
        'AUC_oracle': roc_auc_score(is_positive, true_severity),
    })
df_auc = pd.DataFrame(auc_records)
print(df_auc.round(4).to_string(index=False))


def c_index(true_severity, score):
    """
    Compute the concordance index: the probability that, of two specimens with a
    different true severity, the more severe specimen has the higher score (ties
    count as a half). Calculated as the mean of the pairwise AUCs weighted by the
    number of specimen pairs.

    Args:
        true_severity:  True severity per specimen.
        score:  Predicted score per specimen.

    Returns:
        c_index:  Concordance index.
    """
    n_concordant = 0
    n_pairs = 0
    severities = np.unique(true_severity)
    for i, lower in enumerate(severities):
        for higher in severities[i+1:]:
            is_included = (true_severity == lower) | (true_severity == higher)
            n = int((true_severity == lower).sum()) * int((true_severity == higher).sum())
            n_concordant += n * roc_auc_score(true_severity[is_included] == higher, score[is_included])
            n_pairs += n
    return n_concordant / n_pairs


# --- Concordance index ----------------------------------------------------
c_index_ci_lower, c_index_ci_upper = percentile_interval(
    [c_index(true_severity[sample], score[sample]) for sample in tqdm(bootstrap_samples, desc='C-index bootstraps')]
)
df_c_index = pd.DataFrame([{
    # mean over random orderings of the test set
    'C-index_random': np.mean([c_index(true_severity, s)
                               for s in tqdm(random_scores, desc='C-index random orderings')]),
    'C-index_AI': c_index(true_severity, score),
    'C-index_AI_CI_lower': c_index_ci_lower,
    'C-index_AI_CI_upper': c_index_ci_upper,
    # ordered by true severity
    'C-index_oracle': c_index(true_severity, true_severity),
}])
print(df_c_index.round(4).to_string(index=False))


def summarize_positions(is_target_ordered):
    """
    Summarize the positions (1-based) of the target specimens in a worklist.

    Args:
        is_target_ordered:  Indicates for every specimen in the ordered worklist
            whether it is a target specimen.

    Returns:
        summary:  Dictionary with the number of target specimens, and their mean,
            first, and last position.
    """
    positions = np.flatnonzero(is_target_ordered) + 1
    return {
        'n_targets': len(positions),
        'mean_position': positions.mean(),
        'first_position': positions.min(),
        'last_position': positions.max(),
    }


def load_cases_per_day(path):
    """
    Count the number of cases accessioned on each day with at least one case.

    Args:
        path:  Path to the spreadsheet with the accession date of every case.

    Returns:
        counts:  Number of cases for every day with at least one case.
    """
    dates = pd.read_excel(path)['accession_date']
    # the column mixes text dates (day-month-year, e.g. "18-2-2016") with real
    # Excel dates, so the two kinds are parsed separately
    is_datetime = dates.map(lambda value: isinstance(value, datetime.datetime))
    parsed = pd.to_datetime(dates.where(~is_datetime), format='%d-%m-%Y').fillna(
        pd.to_datetime(dates.where(is_datetime))
    )
    assert parsed.notna().all(), 'some dates could not be parsed'
    # days without cases do not occur in the counts
    return parsed.dt.normalize().value_counts().to_numpy()


def sample_worklist_size(rng):
    """
    Get the number of specimens in a worklist, which is either fixed or sampled
    from the specified distribution.

    Args:
        rng:  Numpy random number generator.

    Returns:
        size:  Number of specimens in the worklist.
    """
    if has_fixed_worklist_size:
        return worklist_size
    distribution, distribution_arguments = worklist_size
    sampled_size = getattr(rng, distribution)(**distribution_arguments)
    return max(min_worklist_size, int(round(sampled_size)))


# --- Simulation -----------------------------------------------------------
has_fixed_worklist_size = isinstance(worklist_size, int)
if worklist_size == 'cases_per_day':
    worklist_size = ('choice', {'a': load_cases_per_day(accession_dates_path)})
rng = np.random.default_rng(seed)
# separate random generator, so the simulated worklists are not affected
ihc_rng = np.random.default_rng(seed)
records = []
examples = []
worklist_sizes = []
# number of target specimens reached after reviewing each fraction of the
# worklist, summed over the simulated worklists
n_reached = {target_class: {ordering: np.zeros(len(worklist_fractions)) for ordering in ['random', 'AI', 'oracle']}
             for target_class in target_classes}
# number of specimens for which IHC staining is requested that has been
# reached after reviewing each fraction of the worklist, summed over the
# simulated worklists
# (the IHC oracle is sorted by the IHC requests themselves, i.e., the best
# possible ordering for reaching these specimens)
ihc_orderings = ['random', 'AI', 'oracle', 'IHC oracle']
n_ihc_reached = {ordering: np.zeros(len(worklist_fractions)) for ordering in ihc_orderings}
for simulation in tqdm(range(n_simulations), desc='Simulated worklists'):
    worklist_sizes.append(sample_worklist_size(rng))
    # sampled with replacement, so a specimen can occur more than once in a
    # worklist; the sampled order is random, so it doubles as the order of arrival
    worklist = rng.choice(n_specimens, size=worklist_sizes[-1], replace=True)
    worklist_severity = true_severity[worklist]
    # simulate for every specimen whether IHC staining is requested, based on
    # the probability for its subtype
    if simulate_ihc_requests:
        ihc_requested = ihc_rng.random(worklist_sizes[-1]) < ihc_probability[worklist]

    # stable sort, so specimens with equal scores stay in order of arrival
    ordered_indices = {
        'random': np.arange(worklist_sizes[-1]),
        'AI': np.argsort(-score[worklist], kind='stable'),
        'oracle': np.argsort(-worklist_severity, kind='stable'),
    }
    orderings = {ordering: worklist_severity[indices] for ordering, indices in ordered_indices.items()}
    if simulation < n_examples:
        examples.append(orderings)
    # fraction of the worklist that has been reviewed after each specimen
    fraction_reviewed = np.arange(worklist_sizes[-1] + 1)/worklist_sizes[-1]
    if simulate_ihc_requests:
        ihc_ordered_indices = {**ordered_indices, 'IHC oracle': np.argsort(~ihc_requested, kind='stable')}
        for ordering, indices in ihc_ordered_indices.items():
            n_ihc_reached[ordering] += np.interp(
                worklist_fractions, fraction_reviewed, np.concatenate(([0], np.cumsum(ihc_requested[indices]))),
            )
    for target_class in target_classes:
        # the position of the target specimens is undefined if there are none
        if not (worklist_severity == severity_order.index(target_class)).any():
            continue
        for ordering, severity_ordered in orderings.items():
            is_target_ordered = severity_ordered == severity_order.index(target_class)
            # linearly interpolated between specimens (as in a ROC curve), such
            # that worklists with a different number of specimens can be combined
            n_reached[target_class][ordering] += np.interp(
                worklist_fractions, fraction_reviewed, np.concatenate(([0], np.cumsum(is_target_ordered))),
            )
            records.append({
                'simulation': simulation,
                'worklist_size': worklist_sizes[-1],
                'target_class': target_class,
                'ordering': ordering,
                **summarize_positions(severity_ordered == severity_order.index(target_class)),
            })

# additional experiment with the observed IHC requests: the worklists are
# sampled from the specimens of the selected years only
# separate random generator, so the simulated worklists above are not affected
observed_ihc_rng = np.random.default_rng(seed)
observed_ihc_worklist_sizes = []
n_observed_ihc_reached = {ordering: np.zeros(len(worklist_fractions)) for ordering in ihc_orderings}
for simulation in tqdm(range(n_simulations), desc='Simulated worklists (observed IHC)'):
    observed_ihc_worklist_sizes.append(sample_worklist_size(observed_ihc_rng))
    worklist = observed_ihc_rng.choice(observed_ihc_specimens, size=observed_ihc_worklist_sizes[-1], replace=True)
    ihc_requested = observed_ihc[worklist]
    # stable sort, so specimens with equal scores stay in order of arrival
    ordered_indices = {
        'random': np.arange(observed_ihc_worklist_sizes[-1]),
        'AI': np.argsort(-score[worklist], kind='stable'),
        'oracle': np.argsort(-true_severity[worklist], kind='stable'),
        'IHC oracle': np.argsort(~ihc_requested, kind='stable'),
    }
    fraction_reviewed = np.arange(observed_ihc_worklist_sizes[-1] + 1)/observed_ihc_worklist_sizes[-1]
    for ordering, indices in ordered_indices.items():
        n_observed_ihc_reached[ordering] += np.interp(
            worklist_fractions, fraction_reviewed, np.concatenate(([0], np.cumsum(ihc_requested[indices]))),
        )

# --- Confidence bands of the cumulative curves ----------------------------
# the simulation is repeated for bootstrap resamples of the test set, to
# capture the uncertainty due to the limited number of specimens in the test
# set (instead of the variation between the simulated worklists)
# separate random generator, so the simulated worklists above are not affected
bootstrap_rng = np.random.default_rng(seed)
# the same worklist sizes are used for every resample, because these do not
# depend on the test set
bootstrap_worklist_sizes = np.array([sample_worklist_size(bootstrap_rng) for _ in range(n_simulation_iterations_per_bootstrap)])


def simulate_cumulative(specimens, is_target, orderings, rng):
    """
    Simulate the fraction of the target specimens that has been reached after
    reviewing each fraction of the worklist, for every group of target specimens
    and every ordering, for worklists sampled from the given specimens. Equivalent
    to the simulations above, but all worklists are simulated at once: the
    worklists are the rows of an array, padded to the largest size.

    Args:
        specimens:  Indices of the specimens to sample the worklists from.
        is_target:  Dictionary with for every group of target specimens whether
            each specimen of the test set is a target.
        orderings:  Names of the orderings of the worklist.
        rng:  Numpy random number generator.

    Returns:
        fractions_reached:  Dictionary with for every group of target specimens
            and every ordering the fraction of the target specimens that has been
            reached after reviewing each fraction of the worklist.
    """
    sizes = bootstrap_worklist_sizes
    is_specimen = np.arange(sizes.max()) < sizes[:, None]
    worklists = specimens[rng.integers(len(specimens), size=is_specimen.shape)]
    # the padding is sorted to the end of every worklist
    # (stable sort, so specimens with equal scores stay in order of arrival)
    ordered_indices = {
        'AI': np.argsort(np.where(is_specimen, -score[worklists], np.inf), axis=1, kind='stable'),
        'oracle': np.argsort(np.where(is_specimen, -true_severity[worklists], 1), axis=1, kind='stable'),
    }
    # number of specimens that has been reviewed at each fraction of the worklist
    n_reviewed = worklist_fractions*sizes[:, None]
    lower = np.minimum(np.floor(n_reviewed).astype(int), sizes[:, None] - 1)
    fractions_reached = {}
    for target, is_target_specimen in is_target.items():
        is_target_worklist = is_target_specimen[worklists] & is_specimen
        fractions_reached[target] = {}
        for ordering in orderings:
            if ordering == 'random':
                is_target_ordered = is_target_worklist
            elif ordering == 'IHC oracle':
                # sorted by the targets themselves
                is_target_ordered = np.sort(is_target_worklist, axis=1)[:, ::-1]
            else:
                is_target_ordered = np.take_along_axis(is_target_worklist, ordered_indices[ordering], axis=1)
            n_reached = np.concatenate((np.zeros((len(sizes), 1)), np.cumsum(is_target_ordered, axis=1)), axis=1)
            # linearly interpolated between specimens, as in the simulations above
            n_reached_lower = np.take_along_axis(n_reached, lower, axis=1)
            n_reached_upper = np.take_along_axis(n_reached, lower + 1, axis=1)
            n_reached = (n_reached_lower + (n_reviewed - lower)*(n_reached_upper - n_reached_lower)).sum(axis=0)
            fractions_reached[target][ordering] = n_reached/n_reached[-1]
    return fractions_reached


def bootstrap_cumulative(specimens, is_target, orderings, description):
    """
    Compute the pointwise confidence band of the cumulative curve for every group
    of target specimens and every ordering, based on bootstrap resamples of the
    given specimens.

    Args:
        specimens:  Indices of the specimens to resample.
        is_target:  Dictionary with for every group of target specimens whether
            each specimen of the test set is a target.
        orderings:  Names of the orderings of the worklist.
        description:  Description shown in the progress bar.

    Returns:
        intervals:  Dictionary with for every group of target specimens and every
            ordering the lower and upper bound of the confidence band.
    """
    fractions_reached = {target: {ordering: [] for ordering in orderings} for target in is_target}
    for _ in tqdm(range(n_curve_bootstraps), desc=description):
        resample = bootstrap_rng.choice(specimens, size=len(specimens), replace=True)
        resample_fractions = simulate_cumulative(resample, is_target, orderings, bootstrap_rng)
        for target in is_target:
            for ordering in orderings:
                fractions_reached[target][ordering].append(resample_fractions[target][ordering])
    alpha = 1 - confidence_level
    return {target: {ordering: np.quantile(fractions_reached[target][ordering], [alpha/2, 1 - alpha/2], axis=0)
                     for ordering in orderings}
            for target in is_target}


# malignant and intermediate specimens
cumulative_intervals = bootstrap_cumulative(
    np.arange(n_specimens),
    {target_class: true_severity == severity_order.index(target_class) for target_class in target_classes},
    ['random', 'AI', 'oracle'], 'Cumulative bootstraps (categories)',
)
# observed IHC requests (specimens from the selected years only); the
# confidence bands are not calculated for the simulated IHC requests
observed_ihc_intervals = bootstrap_cumulative(
    observed_ihc_specimens, {'IHC': observed_ihc}, ihc_orderings, 'Cumulative bootstraps (observed IHC)',
)['IHC']

df_simulations = pd.DataFrame(records)
if has_fixed_worklist_size:
    worklist_description = f'worklist of {worklist_size} specimens'
    print(f'Simulated worklists: {n_simulations} of {worklist_size} specimens')
else:
    worklist_description = 'worklist'
    print(f'Simulated worklists: {n_simulations} of {min(worklist_sizes)}-{max(worklist_sizes)} specimens '
          f'(mean: {np.mean(worklist_sizes):.1f}, median: {np.median(worklist_sizes):.0f})')

metrics = ['mean_position', 'first_position', 'last_position']
summary_records = []
for target_class in target_classes:
    df_target = df_simulations[df_simulations['target_class'] == target_class]
    for metric in metrics:
        df_metric = df_target.pivot(index='simulation', columns='ordering', values=metric)
        # paired difference: number of positions the target specimens move forward
        df_metric['random - AI'] = df_metric['random'] - df_metric['AI']
        for column in ['random', 'AI', 'oracle', 'random - AI']:
            values = df_metric[column]
            summary_records.append({
                'target_class': target_class,
                'metric': metric,
                'ordering': column,
                # worklists without specimens of the target class are not included
                'n_worklists': len(values),
                'mean': values.mean(),
                'median': values.median(),
                'p2.5': values.quantile(0.025),
                'p97.5': values.quantile(0.975),
            })
df_summary = pd.DataFrame(summary_records)
print(df_summary.round(2).to_string(index=False))

# share of the achievable gain: the number of positions that the target
# specimens move forward with the AI ordering, as a fraction of the number of
# positions that they move forward with the oracle ordering (the best possible
# ordering); calculated from the means over the worklists, because the gain of
# the oracle ordering is zero for some of the individual worklists
df_gain = df_summary.pivot(index=['target_class', 'metric'], columns='ordering', values='mean')
df_gain = df_gain.loc[[(target_class, metric) for target_class in target_classes for metric in metrics]]
df_gain = pd.DataFrame({
    'gain_AI': df_gain['random'] - df_gain['AI'],
    'gain_oracle': df_gain['random'] - df_gain['oracle'],
}).reset_index()
df_gain['share_of_achievable_gain'] = df_gain['gain_AI']/df_gain['gain_oracle']
print(df_gain.round(3).to_string(index=False))

# fraction of all target specimens in the simulated worklists that has been
# reached after reviewing each fraction of the worklist
cumulative_records = []
for target_class in target_classes:
    for ordering, n_reached_ordering in n_reached[target_class].items():
        # all target specimens have been reached at the end of the worklist
        for worklist_fraction, fraction_reached, ci_lower, ci_upper in zip(
            worklist_fractions, n_reached_ordering/n_reached_ordering[-1], *cumulative_intervals[target_class][ordering],
        ):
            cumulative_records.append({
                'target_class': target_class,
                'ordering': ordering,
                'worklist_fraction': worklist_fraction,
                'fraction_reached': fraction_reached,
                'CI_lower': ci_lower,
                'CI_upper': ci_upper,
            })
df_cumulative = pd.DataFrame(cumulative_records)
df_reported = df_cumulative[np.isclose(df_cumulative['worklist_fraction'].to_numpy()[:, None], reported_fractions).any(axis=1)]
print(df_reported.pivot(index=['target_class', 'worklist_fraction'], columns='ordering', values='fraction_reached')
      [['random', 'AI', 'oracle']].round(3).to_string())
print(f'{100*confidence_level:.0f}% confidence interval for the AI ordering')
print(df_reported[df_reported['ordering'] == 'AI'][['target_class', 'worklist_fraction', 'CI_lower', 'CI_upper']]
      .round(3).to_string(index=False))


def summarize_cumulative_ihc(n_reached, n_worklist_specimens, intervals=None):
    """
    Compute the fraction of all specimens for which IHC staining is requested in
    the simulated worklists that has been reached after reviewing each fraction of
    the worklist, and print the results for the reported fractions.

    Args:
        n_reached:  Dictionary with for every ordering the number of specimens
            with an IHC request that has been reached after reviewing each
            fraction of the worklist.
        n_worklist_specimens:  Total number of specimens in the worklists.
        intervals:  Optional dictionary with for every ordering the lower and
            upper bound of the confidence band.

    Returns:
        df_cumulative_ihc:  Dataframe with the fraction reached for every ordering
            and fraction of the worklist (and the bounds of the confidence band if
            intervals were provided).
    """
    df_cumulative_ihc = pd.DataFrame([
        {'ordering': ordering, 'worklist_fraction': worklist_fraction, 'fraction_reached': fraction_reached}
        for ordering, n_reached_ordering in n_reached.items()
        for worklist_fraction, fraction_reached in zip(worklist_fractions, n_reached_ordering/n_reached_ordering[-1])
    ])
    if intervals is not None:
        df_cumulative_ihc['CI_lower'] = np.concatenate([intervals[ordering][0] for ordering in n_reached])
        df_cumulative_ihc['CI_upper'] = np.concatenate([intervals[ordering][1] for ordering in n_reached])
    print(f'Percentage of specimens in the worklists for which IHC staining is requested: '
          f"{100*n_reached['random'][-1]/n_worklist_specimens:.1f}%")
    df_reported = df_cumulative_ihc[
        np.isclose(df_cumulative_ihc['worklist_fraction'].to_numpy()[:, None], reported_fractions).any(axis=1)
    ]
    print(df_reported.pivot(index='worklist_fraction', columns='ordering', values='fraction_reached')
          [ihc_orderings].round(3).to_string())
    if intervals is not None:
        print(f'{100*confidence_level:.0f}% confidence interval for the AI ordering')
        print(df_reported[df_reported['ordering'] == 'AI'][['worklist_fraction', 'CI_lower', 'CI_upper']]
              .round(3).to_string(index=False))
    return df_cumulative_ihc


if simulate_ihc_requests:
    print('IHC requests simulated based on the probability for the subtype')
    df_cumulative_ihc = summarize_cumulative_ihc(n_ihc_reached, sum(worklist_sizes))
print(f"Observed IHC requests (specimens from {', '.join(observed_ihc_prefixes)} only)")
df_cumulative_observed_ihc = summarize_cumulative_ihc(
    n_observed_ihc_reached, sum(observed_ihc_worklist_sizes), observed_ihc_intervals,
)

# --- Save results ---------------------------------------------------------
output_directory = predictions_path.parent/f"{OUTPUT_NAME}_{run_start.strftime('%Y%m%d_%H%M%S')}"
output_directory.mkdir()
output_path_xlsx = output_directory/f'{OUTPUT_NAME}_results.xlsx'
df_settings = pd.DataFrame({'setting': list(settings), 'value': [str(value) for value in settings.values()]})
with pd.ExcelWriter(output_path_xlsx) as writer:
    df_settings.to_excel(writer, sheet_name='settings', index=False)
    df_summary.to_excel(writer, sheet_name='summary', index=False)
    df_auc.to_excel(writer, sheet_name='AUC', index=False)
    df_c_index.to_excel(writer, sheet_name='C-index', index=False)
    df_gain.to_excel(writer, sheet_name='achievable_gain', index=False)
    df_cumulative.to_excel(writer, sheet_name='cumulative', index=False)
    if simulate_ihc_requests:
        df_cumulative_ihc.to_excel(writer, sheet_name='cumulative_IHC', index=False)
    df_cumulative_observed_ihc.to_excel(writer, sheet_name='cumulative_IHC_observed', index=False)
    df_simulations.to_excel(writer, sheet_name='simulations', index=False)

# --- Figure ---------------------------------------------------------------
fig, axes = plt.subplots(1, len(target_classes), figsize=(5.5*len(target_classes), 4.5), sharey=True)

for ax, target_class in zip(axes, target_classes):
    df_target = df_simulations[df_simulations['target_class'] == target_class]
    df_mean_position = df_target.pivot(index='simulation', columns='ordering', values='mean_position')
    boxplot = ax.boxplot(
        [df_mean_position['random'], df_mean_position['AI'], df_mean_position['oracle']],
        tick_labels=['Random', 'AI-prioritised', 'Oracle'], showfliers=False, patch_artist=True,
        medianprops={'color': 'white'},
    )
    for patch, color in zip(boxplot['boxes'], [random_color, ai_color, oracle_color]):
        patch.set_facecolor(color)
        patch.set_edgecolor(color)
    ax.set_ylim(0, max(worklist_sizes))
    ax.set_title(f'{target_class.capitalize()} specimens')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
axes[0].set_ylabel(f'Mean position in {worklist_description}')

fig.tight_layout()

# --- Cumulative figure ----------------------------------------------------
# fraction of the target specimens that has been reached against the fraction
# of the worklist that has been reviewed; the color indicates the category of
# the target specimens and the line style indicates the ordering
line_styles = {'AI': '-', 'oracle': (0, (4, 2))}
cumulative_fig, cumulative_ax = plt.subplots(figsize=(5.5, 4.5))
for target_class in target_classes:
    df_target = df_cumulative[df_cumulative['target_class'] == target_class]
    # the random ordering follows the diagonal for every category, so it is
    # shown in a single neutral color
    df_ordering = df_target[df_target['ordering'] == 'random']
    cumulative_ax.plot(
        100*df_ordering['worklist_fraction'], 100*df_ordering['fraction_reached'],
        linewidth=2, color=random_color, linestyle=':',
    )
    for ordering, line_style in line_styles.items():
        df_ordering = df_target[df_target['ordering'] == ordering]
        # confidence band, drawn below all lines
        cumulative_ax.fill_between(
            100*df_ordering['worklist_fraction'], 100*df_ordering['CI_lower'], 100*df_ordering['CI_upper'],
            color=lighten(category_colors[target_class]), linewidth=0,
        )
        cumulative_ax.plot(
            100*df_ordering['worklist_fraction'], 100*df_ordering['fraction_reached'],
            linewidth=2, color=category_colors[target_class], linestyle=line_style,
        )
cumulative_ax.set_xlim(0, 100)
cumulative_ax.set_ylim(0, 101)
cumulative_ax.set_aspect('equal')
cumulative_ax.set_xlabel('Worklist reviewed (%)')
cumulative_ax.set_ylabel('Specimens reached (%)')
cumulative_ax.grid(color='#e1e0d9', linewidth=1)
cumulative_ax.set_axisbelow(True)
cumulative_ax.spines['top'].set_visible(False)
cumulative_ax.spines['right'].set_visible(False)
cumulative_ax.legend(
    handles=[
        *[mpl.lines.Line2D([], [], linewidth=2, color=category_colors[target_class], label=target_class.capitalize())
          for target_class in target_classes],
        mpl.lines.Line2D([], [], linewidth=2, color=oracle_color, linestyle=line_styles['AI'], label='AI-prioritised'),
        mpl.lines.Line2D([], [], linewidth=2, color=oracle_color, linestyle=line_styles['oracle'], label='Oracle'),
        mpl.lines.Line2D([], [], linewidth=2, color=random_color, linestyle=':', label='Random'),
        mpl.patches.Patch(color=lighten(random_color), label=f'{100*confidence_level:.0f}% CI'),
    ],
    frameon=False, loc='lower right',
)

cumulative_fig.tight_layout()

# --- Cumulative IHC figure ------------------------------------------------
# fraction of the specimens for which IHC staining is requested that has been
# reached against the fraction of the worklist that has been reviewed
ihc_lines = {
    'AI': {'color': ai_color, 'linestyle': line_styles['AI'], 'label': 'AI-prioritised'},
    'IHC oracle': {'color': oracle_color, 'linestyle': line_styles['oracle'], 'label': 'Oracle (IHC)'},
    'oracle': {'color': oracle_color, 'linestyle': (0, (4, 2, 1, 2)), 'label': 'Oracle (severity)'},
    'random': {'color': random_color, 'linestyle': ':', 'label': 'Random'},
}


def plot_cumulative_ihc(df_cumulative_ihc, title):
    """
    Plot the cumulative curves for the specimens with an IHC request.

    Args:
        df_cumulative_ihc:  Dataframe with the fraction reached for every ordering
            and fraction of the worklist (see summarize_cumulative_ihc).
        title:  Title of the figure, indicating where the IHC requests come from.

    Returns:
        figure:  Figure with the cumulative curves.
    """
    cumulative_ihc_fig, cumulative_ihc_ax = plt.subplots(figsize=(5.5, 4.5))
    has_intervals = 'CI_lower' in df_cumulative_ihc
    # confidence bands, drawn below all lines; the random ordering follows the
    # diagonal by construction, so it is shown without confidence band
    for ordering in ['oracle', 'IHC oracle', 'AI'] if has_intervals else []:
        df_ordering = df_cumulative_ihc[df_cumulative_ihc['ordering'] == ordering]
        cumulative_ihc_ax.fill_between(
            100*df_ordering['worklist_fraction'], 100*df_ordering['CI_lower'], 100*df_ordering['CI_upper'],
            color=lighten(ihc_lines[ordering]['color']), linewidth=0,
        )
    for ordering in ['random', 'oracle', 'IHC oracle', 'AI']:
        df_ordering = df_cumulative_ihc[df_cumulative_ihc['ordering'] == ordering]
        cumulative_ihc_ax.plot(
            100*df_ordering['worklist_fraction'], 100*df_ordering['fraction_reached'],
            linewidth=2, **ihc_lines[ordering],
        )
    cumulative_ihc_ax.set_xlim(0, 100)
    cumulative_ihc_ax.set_ylim(0, 101)
    cumulative_ihc_ax.set_aspect('equal')
    cumulative_ihc_ax.set_xlabel('Worklist reviewed (%)')
    cumulative_ihc_ax.set_ylabel('Specimens with IHC request reached (%)')
    cumulative_ihc_ax.set_title(title)
    cumulative_ihc_ax.grid(color='#e1e0d9', linewidth=1)
    cumulative_ihc_ax.set_axisbelow(True)
    cumulative_ihc_ax.spines['top'].set_visible(False)
    cumulative_ihc_ax.spines['right'].set_visible(False)
    cumulative_ihc_ax.legend(
        handles=[
            *[mpl.lines.Line2D([], [], linewidth=2, **ihc_lines[ordering]) for ordering in ihc_lines],
            *([mpl.patches.Patch(color=lighten(random_color), label=f'{100*confidence_level:.0f}% CI')]
              if has_intervals else []),
        ],
        frameon=False, loc='lower right',
    )
    cumulative_ihc_fig.tight_layout()
    return cumulative_ihc_fig


# IHC requests simulated based on the probability for the subtype
if simulate_ihc_requests:
    cumulative_ihc_fig = plot_cumulative_ihc(df_cumulative_ihc, 'Simulated IHC requests')
# observed IHC requests (specimens from the selected years only)
cumulative_observed_ihc_fig = plot_cumulative_ihc(
    df_cumulative_observed_ihc, f"Observed IHC requests ({', '.join(observed_ihc_prefixes)})",
)

# --- Example figures ------------------------------------------------------
# stacked bar per ordering for a single repetition of the sampling, in which
# each specimen in the worklist is a segment colored by its true category
bar_labels = {'AI': 'AI-prioritised', 'random': 'Random'}
example_figs = []
for example_orderings in examples:
    example_fig, example_ax = plt.subplots(figsize=(11, 2.6))
    example_size = len(example_orderings['random'])
    positions = np.arange(example_size)
    for ordering, bar_label in bar_labels.items():
        severity_ordered = example_orderings[ordering]
        example_ax.barh(
            bar_label, 1, left=positions, height=0.6, edgecolor='white', linewidth=0.3,
            color=[category_colors[severity_order[severity]] for severity in severity_ordered],
        )
    example_ax.legend(
        handles=[mpl.patches.Patch(color=category_colors[category], label=category.capitalize())
                 for category in severity_order[::-1]],
        frameon=False, ncol=len(severity_order), loc='lower center', bbox_to_anchor=(0.5, 1.0),
    )
    example_ax.set_xlim(0, example_size)
    example_ax.set_xlabel(f'Position in worklist of {example_size} specimens')
    example_ax.tick_params(left=False)
    for spine in ['top', 'right', 'left']:
        example_ax.spines[spine].set_visible(False)
    example_fig.tight_layout()
    example_figs.append(example_fig)

print(f'Saved: {output_path_xlsx}')
if args.save_plots:
    figures = {
        OUTPUT_NAME: fig,
        f'{OUTPUT_NAME}_cumulative': cumulative_fig,
        f'{OUTPUT_NAME}_cumulative_IHC_observed': cumulative_observed_ihc_fig,
    }
    if simulate_ihc_requests:
        figures[f'{OUTPUT_NAME}_cumulative_IHC'] = cumulative_ihc_fig
    for i, example_fig in enumerate(example_figs, start=1):
        figures[f'{OUTPUT_NAME}_example_{i}'] = example_fig
    for name, figure in figures.items():
        output_path_png = output_directory/f'{name}.png'
        output_path_eps = output_directory/f'{name}.eps'
        figure.savefig(output_path_png, dpi=300)
        figure.savefig(output_path_eps)
        print(f'Saved: {output_path_png}\nSaved: {output_path_eps}')
if args.show_plots:
    plt.show()
