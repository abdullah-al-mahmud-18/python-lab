import math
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

def p(obj):
    print(obj)
    print(LB)

g_by_dept = df.groupby("dept")
g_by_dept_city = df.groupby(["dept", "city"])

p(g_by_dept["salary"].mean())
p(g_by_dept_city["salary"].mean())

