"""
Utility functions for evaluating model predictions, including the multi-label
confusion matrix, classification metrics, bootstrapped confidence intervals,
and plotting of confusion matrices.
"""

import random
from functools import partial
from typing import Callable, Optional, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm


def MLCM(label_true: np.array, label_pred: np.array) -> np.array:
    """
    Compute the multi-label confusion matrix (MLCM) according to:
    M. Heydarian, T. Doyle, and R. Samavi, MLCM: Multi-Label Confusion Matrix,
    IEEE Access, Feb. 2022, DOI: 10.1109/ACCESS.2022.3151048

    Implemented by Mohammadreza Heydarian, at BioMedic.AI (McMaster University)
    Aug 13, 2020; Modified: Feb 8, 2022.
    Source: https://github.com/mrh110/mlcm (function `cm` in mlcm/mlcm.py),
    licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).

    Modified by Ruben Lucassen in 2026: renamed from `cm`, replaced the
    deprecated `np.int` dtype by `np.int64`, and removed the normalized matrix,
    the printed note, and the `print_note` argument, such that only the
    confusion matrix is returned.

    Args:
        label_true:  Multi-hot encoded true labels as (instances, classes).
        label_pred:  Multi-hot encoded predicted labels as (instances, classes).

    Returns:
        conf_mat:  Multi-label confusion matrix as (classes+1, classes+1), with
            the true labels as rows and the predicted labels as columns. The last
            row is for instances without a true label (NTL) and the last column
            is for instances without a predicted label (NPL).
    """
    num_classes = len(label_pred[0])  # number of all classes
    num_instances = len(label_pred)  # number of instances (input) 
    # initializing the confusion matrix
    conf_mat = np.zeros((num_classes+1,num_classes+1), dtype=np.int64) 

    for i in range(num_instances): 

        num_of_true_labels = np.sum(label_true[i])
        num_of_pred_labels = np.sum(label_pred[i])

        if num_of_true_labels == 0: 
            if num_of_pred_labels == 0: 
                conf_mat[num_classes][num_classes] += 1 
            else:
                for k in range(num_classes):
                    if label_pred[i][k] == 1:  
                        conf_mat[num_classes][k] += 1  # NTL 


        elif num_of_true_labels == 1:  
            for j in range(num_classes): 
                if label_true[i][j] == 1:  
                    if num_of_pred_labels == 0: 
                        conf_mat[j][num_classes] += 1  # NPL 
                    else: 
                        for k in range(num_classes): 
                            if label_pred[i][k] == 1:  
                                conf_mat[j][k] += 1 

        else: 
            if num_of_pred_labels == 0: 
                for j in range(num_classes): 
                    if label_true[i][j] == 1: 
                        conf_mat[j][num_classes] += 1  # NPL               
            else: 
                true_checked = np.zeros((num_classes,1), dtype=np.int64) 
                pred_checked = np.zeros((num_classes,1), dtype=np.int64) 
                # Check for correct prediction
                for j in range(num_classes): 
                    if label_true[i][j] == 1: 
                        if label_pred[i][j] == 1: 
                            conf_mat[j][j] += 1 
                            true_checked[j] = 1 
                            pred_checked[j] = 1  
                # check for incorrect prediction(s)
                for k in range(num_classes): 
                    if (label_pred[i][k] == 1) and (pred_checked[k] != 1): 
                        for j in range(num_classes):
                            if (label_true[i][j] == 1)and(true_checked[j]!=1):
                                conf_mat[j][k] += 1 
                                pred_checked[k] = 1 
                                true_checked[j] = 1 
                # check for incorrect prediction(s) while all True labels were
                # predicted correctly
                for k in range(num_classes):
                    if (label_pred[i][k] == 1) and (pred_checked[k] != 1): 
                        for j in range(num_classes): 
                            if (label_true[i][j] == 1): 
                                conf_mat[j][k] += 1 
                                pred_checked[k] = 1 
                                true_checked[j] = 1 
                # check for cases with True label(s) and no predicted label
                for k in range(num_classes):
                    if (label_true[i][k] == 1) and (true_checked[k] != 1): 
                        conf_mat[k][num_classes] += 1  # NPL               

    return conf_mat


def MLCM_stats(conf_mat: np.array, class_names: list[str],
               ) -> Optional[dict[str, dict[str, float]]]:
    """
    Compute the precision, recall, and F1-score for each class, as well as the
    micro, macro, and weighted average over all classes, based on the multi-label
    confusion matrix (MLCM). If all instances have at least one true label, all
    cells in the last row of the MLCM are zero and are ignored for calculating
    the statistics, whereas the last column of the MLCM is always used.

    Implemented by Mohammadreza Heydarian, at BioMedic.AI (McMaster University)
    Aug 13, 2020; Modified: Feb 8, 2022.
    Source: https://github.com/mrh110/mlcm (function `stats` in mlcm/mlcm.py),
    licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).

    Modified by Ruben Lucassen in 2026: renamed from `stats`, added the
    `class_names` argument, replaced the deprecated `np.float` dtype by
    `np.float64`, and removed the one-vs-rest matrices and all printing, such
    that the per-class and averaged precision, recall, and F1-score are
    returned in a dictionary instead.

    Args:
        conf_mat:  Multi-label confusion matrix as (classes+1, classes+1), with
            the true labels as rows and the predicted labels as columns. The last
            row is for instances without a true label (NTL) and the last column
            is for instances without a predicted label (NPL).
        class_names:  Class names, including a name for the last row of the
            MLCM. If None, the class indices are used as names.

    Returns:
        statistics:  Dictionary with 'precision', 'recall', and 'f1_score' as keys
            and dictionaries as values, which map each class name and 'micro_avg',
            'macro_avg', and 'weighted_avg' to the corresponding value.
    """
    num_classes = conf_mat.shape[1]
    tp = np.zeros(num_classes, dtype=np.int64)   
    fp = np.zeros(num_classes, dtype=np.int64)  
    fn = np.zeros(num_classes, dtype=np.int64)  

    precision = np.zeros(num_classes, dtype=np.float64)  
    recall = np.zeros(num_classes, dtype=np.float64)  
    f1_score = np.zeros(num_classes, dtype=np.float64)  

    if class_names is None:
        class_names = [str(i) for i in range(num_classes-1)]
    elif len(class_names) != num_classes:
        print(class_names, num_classes)
        raise ValueError 

    # Calculating TP, TN, FP, FN from MLCM
    for k in range(num_classes): 
        tp[k] = conf_mat[k][k]
        for i in range(num_classes):
            if i != k:
                fp[k] += conf_mat[i][k]
                fn[k] += conf_mat[k][i]

    # Calculating precision, recall, and F1-score for each of classes
    precision = tp/(tp+fp)
    recall = tp/(tp+fn)
    f1_score = 2*tp/(2*tp+fn+fp)

    divide = conf_mat.sum(axis=1, dtype='int64') # sum of each row of MLCM
    if divide[-1] == 0: # some instances have not been assigned with any label 
        class_names = class_names[:-1]
        precision = precision[:-1]
        recall = recall[:-1]
        f1_score = f1_score[:-1]
        divide = divide[:-1]
        num_classes -= 1

    statistics = {'precision': {}, 'recall': {}, 'f1_score': {}}
    for i, class_name in enumerate(class_names):
        statistics['precision'][class_name] = float(precision[i])
        statistics['recall'][class_name] = float(recall[i])
        statistics['f1_score'][class_name] = float(f1_score[i])

    statistics['precision']['micro_avg'] = float(tp.sum()/(tp.sum()+fp.sum()))
    statistics['precision']['macro_avg'] = float(precision.sum()/num_classes)
    statistics['precision']['weighted_avg'] = float((precision*divide).sum()/divide.sum())

    statistics['recall']['micro_avg'] = float(tp.sum()/(tp.sum()+fn.sum()))
    statistics['recall']['macro_avg'] = float(recall.sum()/num_classes)
    statistics['recall']['weighted_avg'] = float((recall*divide).sum()/divide.sum())

    statistics['f1_score']['micro_avg'] = float((2*tp.sum())/(2*tp.sum()+fn.sum()+fp.sum()))
    statistics['f1_score']['macro_avg'] = float(f1_score.sum()/num_classes)
    statistics['f1_score']['weighted_avg'] = float((f1_score*divide).sum()/divide.sum())

    return statistics


def top_K_accuracy(y_true: list[np.array], y_pred: list[np.array], K: int) -> float:
    """
    Calculate the top-K accuracy for a multi-class, multi-label setting.

    Args:
        y_true:  List with ground truth class labels.
        y_pred:  List with predicted probabilities for classes.
        K:  Number of classes with the highest predicted probability considered
            for predicting the accuracy.

    Returns:
        accuracy:  Calculated top-K accuracy.
    """
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length.")
    elif not len(y_true):
        return ValueError("y_true and y_pred must atleast have a length of 1.")

    correct = 0

    for true_labels, pred_probs in zip(y_true, y_pred):
        true_labels = np.asarray(true_labels)
        pred_probs = np.asarray(pred_probs)
        k = min(K, len(pred_probs))
        total = np.sum(true_labels)

        sorted_indices = np.argsort(pred_probs)[::-1]
        top_k_true_labels = true_labels[sorted_indices][:k]

        correct += np.sum(top_k_true_labels)/min(k, total)

    return {f'top-{K} accuracy': [float(correct / len(y_true))]}


def subset_accuracy(y_true: list[np.array], y_pred_binary: list[np.array]) -> dict[str, list[float]]:
    """
    Calculate the subset (exact match) accuracy for a multi-label setting: a
    case only counts as correct if all of its labels are predicted correctly.

    Args:
        y_true:  List with ground truth binary labels.
        y_pred_binary:  List with predicted binary labels.

    Returns:
        accuracy:  Calculated subset accuracy.
    """
    if len(y_true) != len(y_pred_binary):
        raise ValueError("y_true and y_pred_binary must have the same length.")
    elif not len(y_true):
        raise ValueError("y_true and y_pred_binary must atleast have a length of 1.")

    correct = sum(
        np.array_equal(np.asarray(true), np.asarray(pred))
        for true, pred in zip(y_true, y_pred_binary)
    )

    return {'accuracy': [float(correct / len(y_true))]}


def bootstrap_MLCM(
    y_true: list[list[int]],
    y_pred_binary: list[list[int]],
    labels: list[str],
) -> dict[str, float]:
    """
    Compute F1-scores based on the multi-label confusion matrix (MLCM).

    Args:
        y_true:  Multi-hot encoded true labels per case.
        y_pred_binary:  Multi-hot encoded binary predictions per case.
        labels:  Class names.

    Returns:
        result:  Dictionary with the micro, macro, and weighted average F1-score,
            and the F1-score for every class.
    """
    matrix = MLCM(y_true, y_pred_binary)
    statistics = MLCM_stats(matrix, labels)
    result = {
        'micro_f1': statistics['f1_score']['micro_avg'],
        'macro_f1': statistics['f1_score']['macro_avg'],
        'weighted_f1': statistics['f1_score']['weighted_avg'],
    }
    for class_name, value in statistics['f1_score'].items():
        if class_name not in ('micro_avg', 'macro_avg', 'weighted_avg'):
            result[f'{class_name}_f1'] = value
    return result


def exclude_class(
    labels: list[str],
    y_true: list[np.ndarray],
    y_pred: list[np.ndarray],
    class_name: str,
    thresholds: Optional[list[float]] = None,
) -> tuple:
    """
    Remove a class from the evaluation as a possible prediction, without dropping
    any instance: every instance is assumed to still have a meaningful label among
    the remaining classes, regardless of whether 'class_name' also applies to it.

    Args:
        labels:  Class names, with 'No label' appended as the last entry (which
            is not part of y_true and y_pred).
        y_true:  Multi-hot encoded true labels per case.
        y_pred:  Predictions per case.
        class_name:  Name of the class to exclude.
        thresholds:  Optional classification threshold per class.

    Returns:
        labels:  Class names without the excluded class.
        y_true:  True labels per case without the excluded class.
        y_pred:  Predictions per case without the excluded class.
        thresholds:  Classification thresholds without the excluded class (None
            if no thresholds were provided).
        excluded:  Indicates whether the class was excluded (False if the class
            is not present in 'labels', in which case the inputs are returned
            unmodified).
    """
    if class_name not in labels[:-1]:
        return labels, y_true, y_pred, thresholds, False

    idx = labels.index(class_name)

    labels = labels[:idx] + labels[idx+1:]
    y_true = [np.delete(y, idx) for y in y_true]
    y_pred = [np.delete(y, idx) for y in y_pred]
    if thresholds is not None:
        thresholds = thresholds[:idx] + thresholds[idx+1:]
    return labels, y_true, y_pred, thresholds, True


def compute_f1_and_accuracy_results(
    y_true: list[np.ndarray],
    y_pred_binary: list[np.ndarray],
    labels: list[str],
    use_bootstrapping: bool,
    iterations: int,
    confidence_level: float,
    seed: int,
    show_progress: bool,
    verbose: bool = False,
) -> dict:
    """
    Compute the precision, recall, and F1-score (based on the MLCM) and the
    subset accuracy, optionally with bootstrap confidence intervals.

    Args:
        y_true:  Multi-hot encoded true labels per case.
        y_pred_binary:  Multi-hot encoded binary predictions per case.
        labels:  Class names, with 'No label' appended as the last entry.
        use_bootstrapping:  Indicates whether bootstrap confidence intervals are
            calculated.
        iterations:  Number of bootstrap iterations.
        confidence_level:  Confidence level of the intervals (e.g., 0.95).
        seed:  Random seed for bootstrapping.
        show_progress:  Indicates whether a progress bar is shown.
        verbose:  Indicates whether the results are printed.

    Returns:
        results:  Dictionary with the confusion matrix, the class names, and
            dataframes with the (bootstrapped) F1-score and accuracy results.
    """
    matrix = MLCM(y_true, y_pred_binary)
    statistics = MLCM_stats(matrix, labels)
    if verbose:
        for key in statistics['f1_score']:
            print((f"{key} - Precision: {statistics['precision'][key]:0.2f}, "
                   f"Recall: {statistics['recall'][key]:0.2f}, "
                   f"F1-score: {statistics['f1_score'][key]:0.2f}"))

    results = {
        'matrix': matrix,
        'labels': labels,
        'df_statistics': pd.DataFrame.from_dict({
            'category': list(statistics['f1_score'].keys()),
            'precision': list(statistics['precision'].values()),
            'recall': list(statistics['recall'].values()),
            'f1_score': list(statistics['f1_score'].values()),
        }),
    }

    if use_bootstrapping:
        bootstrap_results = bootstrapper(
            y_true=y_true,
            y_pred=y_pred_binary,
            eval_func=partial(bootstrap_MLCM, labels=labels),
            iterations=iterations,
            stratified=False,
            each_class_sampled=True,
            confidence_level=confidence_level,
            seed=seed,
            show_progress=show_progress,
        )
        avg_prefixes = ('micro_f1 ', 'macro_f1 ', 'weighted_f1 ')
        avg_bootstrap_results = {
            key: value for key, value in bootstrap_results.items() if key.startswith(avg_prefixes)
        }
        class_f1_bootstrap_results = {
            key: value for key, value in bootstrap_results.items() if not key.startswith(avg_prefixes)
        }
        results['df_bootstrap'] = pd.DataFrame.from_dict({
            'metric': list(avg_bootstrap_results.keys()),
            'value': list(avg_bootstrap_results.values()),
        })
        results['df_class_f1_bootstrap'] = pd.DataFrame.from_dict({
            'metric': list(class_f1_bootstrap_results.keys()),
            'value': list(class_f1_bootstrap_results.values()),
        })

    accuracy_dict = subset_accuracy(y_true, y_pred_binary)
    if verbose:
        print(f"Accuracy: {accuracy_dict['accuracy'][0]:0.2f}")
    results['df_accuracy_statistics'] = pd.DataFrame.from_dict(accuracy_dict)

    if use_bootstrapping:
        bootstrap_accuracy_results = bootstrapper(
            y_true=y_true,
            y_pred=y_pred_binary,
            eval_func=subset_accuracy,
            iterations=iterations,
            stratified=False,
            each_class_sampled=False,
            confidence_level=confidence_level,
            seed=seed,
            show_progress=show_progress,
        )
        results['df_accuracy_bootstrap'] = pd.DataFrame.from_dict({
            'metric': list(bootstrap_accuracy_results.keys()),
            'value': list(bootstrap_accuracy_results.values()),
        })

    return results


def bootstrapper(
    y_true: list[int], 
    y_pred: list[float], 
    eval_func: Callable,
    iterations: int,
    stratified: bool,
    each_class_sampled: bool,
    confidence_level: float,
    seed: int,
    show_progress: bool = True,
    return_sample_results: bool = False,
) -> dict[str, list]:
    """
    Compute bootstrap estimates of the mean and confidence interval for every
    metric returned by the evaluation function.

    Args:
        y_true:  True labels per case.
        y_pred:  Predictions per case.
        eval_func:  Function that takes the sampled true labels and predictions
            and returns a dictionary with metric names and values.
        iterations:  Number of bootstrap iterations.
        stratified:  Indicates whether cases are resampled per class, such that
            the number of cases per class is preserved.
        each_class_sampled:  Indicates whether samples are redrawn until every
            class occurs at least once (only used if stratified is False, and
            assumes multi-hot encoded true labels).
        confidence_level:  Confidence level of the interval (e.g., 0.95).
        seed:  Random seed.
        show_progress:  Indicates whether a progress bar is shown.
        return_sample_results:  Indicates whether the metric values of all
            bootstrap samples are also returned.

    Returns:
        bootstrap_results:  Dictionary with the mean, lower bound, and upper
            bound of the confidence interval for every metric.
        sample_results:  Dictionary with the metric values of all bootstrap
            samples (only returned if return_sample_results is True).
    """
    # set seed
    random.seed(seed)

    # group per class
    classes = {}
    for i, label in enumerate(y_true):
        label = str(label)
        if label not in classes:
            classes[label] = [i]
        else:
            classes[label].append(i)

    # initialize iterator
    if show_progress:
        iterator = tqdm(range(iterations))
    else:
        iterator = range(iterations)

    # sample with replacement with or without stratification         
    sample_results = {}
    for _ in iterator:
        # generate indices
        if stratified:
            sample_indices = []
            for values in classes.values():
                sample_indices.extend(
                    [values[random.randint(0, len(values)-1)] for _ in range(len(values))]
                )
        elif each_class_sampled:
            while True:
                sample_indices = [random.randint(0, len(y_true)-1) for _ in range(len(y_true))]
                y_true_sampled = np.sum(np.array([y_true[i] for i in sample_indices]), axis=0)
                if np.min(y_true_sampled) > 0:
                    break
        else:
            sample_indices = [random.randint(0, len(y_true)-1) for _ in range(len(y_true))]

        # select cases with replacement based on generated indices
        y_true_sampled = [y_true[i] for i in sample_indices]
        y_pred_sampled = [y_pred[i] for i in sample_indices]
        output = eval_func(y_true_sampled, y_pred_sampled)
        for key, value in output.items():
            if key not in sample_results:
                sample_results[key] = []
            sample_results[key].append(value)

    if None in sample_results:
        sample_results.pop(None)
    
    # calculate mean and confidence intervals for bootstrap samples
    bootstrap_results = {}
    for key, value in sample_results.items():
        sample_bootstrap_results = {
            f'{key} mean': float(np.mean(value)),
            f'{key} {confidence_level*100:0.0f}% CI lower': float(np.quantile(value, (1-confidence_level)/2)),
            f'{key} {confidence_level*100:0.0f}% CI upper': float(np.quantile(value, 1-((1-confidence_level)/2))),
        }
        bootstrap_results = {**bootstrap_results, **sample_bootstrap_results}
    if return_sample_results:
        return bootstrap_results, sample_results
    else:
        return bootstrap_results
    

def plot_confusion_matrix(matrix, labels, output_path):
    """
    Plot a confusion matrix and save the figure. Cell colors are based on the
    log10 of the counts, while the cells are annotated with the original counts.

    Args:
        matrix:  Confusion matrix with true labels as rows and predicted
            labels as columns.
        labels:  Class names.
        output_path:  Path where the figure is saved.
    """
    # matrix shown as numbers
    cm_display = matrix  
    # matrix used for coloring (e.g. normalized or transformed)
    cm_color = np.log10(matrix)

    fig, ax = plt.subplots()
    fig.set_size_inches(9,9)
    plt.subplots_adjust(left=0.35, bottom=0.3, right=0.98, top=0.98)

    im = ax.imshow(
        cm_color,
        cmap='Blues',
    )
    # add colorbar
    plt.colorbar(im, ax=ax)

    # ticks and labels
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45)
    ax.set_yticklabels(labels)
    ax.tick_params(axis='x', labelsize=8)
    ax.tick_params(axis='y', labelsize=8)

    # annotate with original values
    for i in range(cm_display.shape[0]):
        for j in range(cm_display.shape[1]):
            ax.text(
                j, i,
                f"{cm_display[i, j]}",
                ha="center",
                va="center",
                color="black"
            )

    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")

    plt.savefig(output_path)
    plt.close()