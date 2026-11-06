"""
Randomly split the dataset into a training, validation, and test set at the
patient level, such that all specimens of a patient are in the same subset.
Specimens without a category label are only used for pretraining. The
distribution of the categories across the subsets is printed.
"""

import random
from pathlib import Path

import pandas as pd
from tqdm import tqdm

data_path = Path(r"")
output_path = Path(r"")

seed = 96
test = 0.21
validation = 0.105
verbose = True

if __name__ == '__main__':

    if False:
        random.seed(seed)

        df = pd.read_excel(data_path)

        case_dict = {}
        patient_ids = sorted(list(set(df['patient_id'].tolist())))
        for patient_id in tqdm(patient_ids):
            selected_cases = df[df['patient_id'] == patient_id]
            
            only_pretrain = []
            for i, row in selected_cases.iterrows():
                if None in eval(row['categories']) or None in eval(row['categories']):
                    only_pretrain.append(True)
                else:
                    only_pretrain.append(False)
            
            if any(only_pretrain):
                for i, (_, row) in enumerate(selected_cases.iterrows()):
                    if only_pretrain[i]:
                        case_dict[f"{row['pa_number']}{row['specimen']}"] = 'pretrain'
                    else:
                        case_dict[f"{row['pa_number']}{row['specimen']}"] = 'train'
            else:
                rand = random.random()
                if rand <= test:
                    subset = 'test'
                elif rand <= test+validation:
                    subset = 'val'
                else:
                    subset = 'train'
                
                for i, row in selected_cases.iterrows():
                    case_dict[f"{row['pa_number']}{row['specimen']}"] = subset

        subset_column = []
        for i, row in df.iterrows():
            subset_column.append(case_dict[f"{row['pa_number']}{row['specimen']}"])

        df['subset'] = subset_column

        if verbose:
            print('')
            for subset in ['pretrain', 'train', 'val', 'test']:
                print(f"{subset}: {len(df[df['subset']==subset])/len(df)*100:0.2f}%")
            print('')

        all_categories = []
        for categories in df['categories'].tolist():
            all_categories.extend(eval(categories))
        unique_categories = sorted([i for i in list(set(all_categories)) if i is not None])
        
        largest_length = max([len(c) for c in unique_categories])

        errors = []
        for category in unique_categories:
            count_dict = {}
            for subset in ['train', 'val', 'test']:
                count_dict[subset] = 0
                df_subset = df[df['subset'] == subset]
                for i, row in df_subset.iterrows():
                    if category in eval(row['categories']):
                        count_dict[subset] += 1
            total = count_dict['train']+count_dict['val']+count_dict['test']
            if verbose:
                print(f"{(largest_length-len(category))*' '}{category} - Train: {count_dict['train']} ({count_dict['train']/total*100:0.1f}%), Val: {count_dict['val']} ({count_dict['val']/total*100:0.1f}%), Test: {count_dict['test']} ({count_dict['test']/total*100:0.1f}%), Total: {total}")
            if total < 50:
                errors.append(abs(10-count_dict['val']/total*100))
                errors.append(abs(20-count_dict['test']/total*100))

        print(f"seed: {seed} - error: {sum(errors)/len(errors)}")

        df.to_excel(output_path)

    if True:
        df = pd.read_excel(output_path)

        all_categories = []
        for categories in df['categories'].tolist():
            all_categories.extend(eval(categories))
        unique_categories = sorted([i for i in list(set(all_categories)) if i is not None])
        
        largest_length = max([len(c) for c in unique_categories])

        errors = []
        for category in unique_categories:
            count_dict = {}
            for subset in ['train', 'val', 'test']:
                count_dict[subset] = 0
                df_subset = df[df['subset'] == subset]
                for i, row in df_subset.iterrows():
                    if category in eval(row['categories']):
                        count_dict[subset] += 1
            total = count_dict['train']+count_dict['val']+count_dict['test']
            if verbose:
                print(f"{(largest_length-len(category))*' '}{category} - Train: {count_dict['train']} ({count_dict['train']/total*100:0.1f}%), Val: {count_dict['val']} ({count_dict['val']/total*100:0.1f}%), Test: {count_dict['test']} ({count_dict['test']/total*100:0.1f}%), Total: {total}")

            errors.append(abs(10-count_dict['val']/total*100))
            errors.append(abs(20-count_dict['test']/total*100))

        print(f"error: {sum(errors)/len(errors)}")