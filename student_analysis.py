import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split

df= pd.read_csv("Data/student-mat.csv", sep =";")

print("=" * 60)
print("STUDENT PERFORMANCE DATASET")
print("=" * 60)

print("First five row: ")
print(df.head())

print("\n Dataset shape: ")
print(df.shape)

print("\n column names: ")
print(df.columns.tolist())

print("\n Dataset information: ")
df.info()

print("\n Summary Statistics: ")
print(df.describe())

# ============================================
# Exploratory Data Analysis (EDA)
# ==========================================

# 1. Distribution of Final Grades


sns.histplot(data = df, x= "G3" , bins=20)

plt.title("Distribution of Final Grades")
plt.xlabel("Final Grade(G3)")
plt.ylabel("Number of Students")

#plt.show()

# 2. Study time vs Final Grades
plt.figure(figsize = (8,5))

sns.boxplot(data=df, x="studytime", y="G3")

plt.title("Study Time Vs Final Grade")
plt.xlabel("Study Time")
plt.ylabel("Final Grades(G3)")

#plt.show()


# 3. Absences vs Final Grade

plt.figure(figsize=(8,5))

sns.regplot(
    data=df,
    x="absences",
    y = "G3",
    scatter_kws = {"alpha" : 0.6},
    line_kws={"color": "red"}

)

plt.title("Absence vs Final grades")
plt.xlabel("absences")
plt.ylabel("G3")

#plt.show()

# 4. Correlation Heatmap

plt.figure(figsize=(12,8))

correlation = df.corr(numeric_only=True)

sns.heatmap(
    correlation,
    annot = True,
    cmap="coolwarm",
    fmt="0.2f"
)

plt.title("Correlation Heatmap")
plt.show()


# Data Preprocessing


print("\n Missing Values: ")
print(df.isnull().sum())


# Encoding Categorical Variables

print("\n Categorical Columns: ")
print(df.select_dtypes(include="object").columns)


# One-Hot Encoding

df= pd.get_dummies(df, drop_first=True)

print("\n Dataset after Encoding:")
print(df.columns)
print(df.head())


X = df.drop("G3", axis = 1)
Y = df["G3"]

# Machine Learning Preparation

print("\nFeatures shape:")
print(X.shape)

print("\nTarget shape:")
print(Y.shape)


X_train, X_test, Y_train, Y_test = train_test_split(
    X,
    Y,
    test_size= 0.20,
    random_state=42
)

print("\nTraining Features Shape: ")
print(X_train.shape)

print("\n Testing Features Shape: ")
print(X_test.shape)

print("\n Training Target Shape: ")
print(Y_train.shape)

print("\n Testing Target Shape: ")
print(Y_test.shape)
