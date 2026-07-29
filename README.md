# 🎓 Student Performance Prediction

## 📖 Project Overview

This project uses Python and machine learning to analyze student performance and predict students' final grades.

The project includes:

- Exploratory Data Analysis
- Data visualization
- Missing-value checking
- One-hot encoding
- Train-test splitting
- Linear Regression model training
- Model evaluation
- Actual vs. predicted grade comparison

The target variable is **G3**, which represents the student's final grade.

---

## 📂 Dataset

**Dataset:** Student Performance Dataset  
**Source:** UCI Machine Learning Repository  
**File:** `student-mat.csv`

- Total students: **395**
- Original features: **33**
- Features after encoding: **42**

The dataset includes information about:

- Student demographics
- Parents' education
- Family background
- Study time
- Travel time
- School support
- Internet access
- Alcohol consumption
- Absences
- Previous grades (`G1`, `G2`)
- Final grade (`G3`)

---

## 🛠️ Technologies Used

- Python
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Git
- GitHub
- Visual Studio Code

---

## 📊 Exploratory Data Analysis

The following analyses were completed:

### Dataset Inspection

- Displayed the first five rows
- Checked dataset dimensions
- Reviewed column names
- Examined data types
- Generated summary statistics
- Checked for missing values

### Visualizations

- Distribution of Final Grades
- Study Time vs. Final Grade
- Absences vs. Final Grade
- Correlation Heatmap
- Actual vs. Predicted Grades

---

## 🔧 Data Preprocessing

The preprocessing steps included:

- Confirming that the dataset contained no missing values
- Identifying categorical columns
- Applying one-hot encoding
- Separating features (`X`) and target (`y`)
- Splitting the data into:
  - 80% training data
  - 20% testing data

---

## 🤖 Machine Learning Model

The project uses a **Linear Regression** model.

The model was trained using the training dataset and tested using 79 unseen student records.

The goal was to predict:

```text
G3 = Final Grade