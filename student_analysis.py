import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression 
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score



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

plt.show()

# 2. Study time vs Final Grades
plt.figure(figsize = (8,5))

sns.boxplot(data=df, x="studytime", y="G3")

plt.title("Study Time Vs Final Grade")
plt.xlabel("Study Time")
plt.ylabel("Final Grades(G3)")

plt.show()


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

plt.show()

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


# Split Dataset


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


# Train Linear Regression Model

model = LinearRegression()

model.fit(X_train, Y_train)
Y_pred =model.predict(X_test)

print("\n Model Training completed.")
print("Number of predictions: ", len(Y_pred))


# Model Evaluation


mae = mean_absolute_error(Y_test, Y_pred)
mse = mean_squared_error(Y_test, Y_pred)
rmse = mse** 0.5
r2 = r2_score(Y_test, Y_pred)

print("\n ======== MODEL EVALUTION =========")

print("Mean Absolute Error (MAE): ", round(mae,2))
print("Mean Squared Error (MSE): ", round(mse, 2))
print("Root Mean Squared Error(RMSE): ", round(rmse, 2))
print("R2 Score: ", round(r2, 2))



# Actual vs Predicted Grades


results = pd.DataFrame({
    "Actual Grade": Y_test,
    "Predicted Grade" : Y_pred


})

print("\n =========== ACTUAL VS PREDICTED ===========")
print(results.head(10))



# Actual vs Predicted Plot



plt.figure(figsize=(8,6))

plt.scatter(Y_test, Y_pred)

plt.xlabel("Actual Grades")
plt.ylabel("Predicted Grades")
plt.title("Actual vs Predicted Student Grades")

plt.show()