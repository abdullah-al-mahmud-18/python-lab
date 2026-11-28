import numpy as np
import pandas as pd

df = pd.DataFrame({
    "name": ["Rafi", "Mina", "Rafi", "Tanvir", "Mina", "Sara", "Karim", "Nila", "Arif", "Jui",
             "Sabbir", "Tania", "Hasan", "Rumi", "Sara", "Faisal", "Lima", "Shanto", "Nabil", "Priya",
             "Tanvir", "Mitu", "Rakib", "Sumi", "Jamal", "Jui", "Omar", "Karim", "Ruma", "Zahid"],
    "dept": ["IT", "HR", "IT", "IT", "HR", "Sales", "Sales", None, "Finance", "IT",
             "HR", "Sales", "Finance", "IT", "Sales", "Sales", "HR", None, "IT", "Finance",
             "IT", "HR", "Sales", "Finance", "IT", "Sales", "HR", "Sales", "Finance", "IT"],
    "city": ["Dhaka", "Ctg", "Dhaka", "Dhaka", "Ctg", "Dhaka", "Sylhet", "Dhaka", "Ctg", "Sylhet",
             "Dhaka", "Ctg", "Dhaka", "Ctg", "Dhaka", "Sylhet", "Sylhet", "Ctg", "Dhaka", "Sylhet",
             "Dhaka", "Ctg", "Dhaka", "Ctg", "Sylhet", "Ctg", "Dhaka", "Sylhet", "Dhaka", "Ctg"],
    "salary": [50, 40, 50, 65, 42, 55, 48, 45, 70, 58,
               38, 52, 75, 61, 55, 47, 41, 44, 72, 66,
               68, 39, 53, 69, 57, 50, 43, 48, 71, 63],
    "bonus": [5, 4, 5, 8, 4, 6, 5, 3, 9, 6,
              3, 5, 10, 7, 6, 4, 4, 3, 9, 8,
              8, 3, 5, 8, 6, 5, 4, 5, 9, 7],
})

LB = '='*100

def dropped(result):
    return df.loc[df.index.difference(result.index)]

def p(obj):
    print(obj)
    print(LB)

# No parameters
no_param_flag = False

if no_param_flag:
    duplicates = df[df.duplicated(keep=False)]
    r = df.drop_duplicates()
    p(r.shape)
    p(r)
    p(dropped(r))
    p(duplicates)

# subset
subset_flag = False

if subset_flag:
    p(df)
    r = df.drop_duplicates(["name", "dept"])
    p(r.shape)
    p(dropped(r))

# keep
keep_flag = True

if keep_flag:
    p(df)
    r = df.drop_duplicates(["name", "dept"], keep=False)
    p(r.shape)
    p(dropped(r))
