"""
Create the dataset spreadsheet with one row per specimen, containing the
patient information, the slide names, and the (diagnostic) categories, which
are derived from the diagnosis codes using the code mapping.
"""

import json
from pathlib import Path

import pandas as pd
from tqdm import tqdm

spreadsheet_path = Path(r"")
mapping_path = Path(r"")
out_path = Path(r"")

with open(mapping_path, 'r') as f:
    mapping_dict = json.loads(f.read())

dataset = {
    "patient_id": [],
    "pa_number": [],
    "specimen": [],
    "age": [],
    "sex": [],
    "location": [],
    "location_group": [],
    "slides": [],
    "code": [],
    "diagnosis": [],
    "categories": [],
    "categories_include": [],
    "diagnostic_categories": [],
    "diagnostic_categories_include": [],
    "non-melanocytic_lesions": [],
}

df = pd.read_excel(spreadsheet_path)
for i, row in tqdm(df.iterrows()):
    diagnosis = row['melanocytic_code']
    categories = []
    diagnostic_categories = []
    for k in mapping_dict:
        if k in diagnosis:
            diagnosis = diagnosis.replace(k, mapping_dict[k]['name'])
            categories.append(mapping_dict[k]['category'])
            diagnostic_categories.append(mapping_dict[k]['diagnostic category'])
    categories = list(set(categories))
    diagnostic_categories = list(set(diagnostic_categories))

    # add information to dictionary
    dataset["patient_id"].append(row["patient_id"])
    dataset["pa_number"].append(row["pa_number"])
    dataset["specimen"].append(row["specimen"])
    dataset["age"].append(row["age"])
    dataset["sex"].append(row["sex"])
    dataset["location"].append(row["location"])
    dataset["location_group"].append(row["location_group"])
    dataset["slides"].append(list(set([Path(i[1][0]).name.replace('.1.dcm', '').replace('.2.dcm', '').replace('.3.dcm', '').replace('.4.dcm', '').replace('.ndpi', '').replace('.svs', '').replace('.isyntax', '') for i in eval(row["selected_images"])])))
    dataset["code"].append(row["melanocytic_code"])
    dataset["diagnosis"].append(diagnosis)
    dataset["categories"].append(categories)
    dataset["categories_include"].append(False if None in categories else True)
    dataset["diagnostic_categories"].append(diagnostic_categories)
    dataset["diagnostic_categories_include"].append(False if None in diagnostic_categories else True)
    dataset["non-melanocytic_lesions"].append(row["non-melanocytic findings"])

df_out = pd.DataFrame.from_dict(dataset)
df_out.to_excel(out_path, index=False)