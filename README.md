# 🎓 Student Performance Prediction System

## 🚀 Overview

This project predicts whether a student will **PASS or FAIL** based on academic and behavioral features using Machine Learning.

It is an **end-to-end ML system** with:

* Data ingestion & preprocessing pipeline
* Model training with cross-validation
* Evaluation (F1-score, confusion matrix)
* Fairness analysis (bias detection)
* Interactive **Streamlit dashboard**

---

## 📊 Features

* 🔮 Predict student performance (Pass/Fail)
* 📈 Model comparison (Logistic Regression vs Random Forest)
* 📊 Confusion Matrix visualization
* 📄 Classification Report (Precision, Recall, F1)
* ⚖️ Fairness Dashboard (group-wise performance)
* 📉 Feature Importance analysis
* 🌐 Interactive Streamlit UI

---

## 🛠 Tech Stack

* **Language:** Python
* **Libraries:** Pandas, NumPy, Scikit-learn
* **Visualization:** Matplotlib, Seaborn
* **UI:** Streamlit
* **Model Storage:** Joblib
* **Data Format:** CSV → Parquet

---

## 📁 Project Structure

```
Student-Performance-Prediction/
│
├── data/
├── src/
├── app/
├── models/
├── outputs/
├── images/
├── README.md
├── requirements.txt
```

---

## 📸 Screenshots

### 🔹 Streamlit Dashboard

![App UI](images/app_ui.png)

### 🔹 model_performance

![model_performance](images/model_performance.png)

### 🔹 Confusion Matrix

![Confusion Matrix](images/confusion_matrix(2).png)

### 🔹 Fairness Dashboard

![Fairness](images/fairness_dashboard.png)

### 🔹 Feature Importance

![Feature Importance](images/feature_importance.png)

---

## ▶️ How to Run

### 1️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

### 2️⃣ Run Training Pipeline

```bash
python src/train.py
```

### 3️⃣ Launch Streamlit App

```bash
cd app
streamlit run app.py
```

---

## 📊 Model Performance

* **Best Model:** Random Forest
* **F1 Score:** ~0.90
* **Evaluation:** 5-Fold Cross Validation

---

## ⚖️ Fairness Analysis

The model evaluates performance across different groups (e.g., gender) to detect bias.

* Group-wise F1 scores
* Performance gap detection
* Helps ensure **ethical AI practices**

---

## 🧠 Machine Learning Workflow

```
Student Data → Preprocessing → Feature Engineering → Model Training → Evaluation → Prediction → Dashboard
```

---

## 💼 Use Cases

* Identify **at-risk students**
* Improve academic performance
* Enable **personalized learning**
* Support **early intervention systems**
* Used in EdTech platforms

---

## 📌 Future Improvements

* SHAP Explainability (model interpretability)
* ROC Curve visualization
* Batch prediction (CSV upload)
* Cloud deployment (Streamlit Cloud / Render)
* Real-time student tracking dashboard

---

## 👩‍💻 Author

**Shweta Singh**

---

## ⭐ If you like this project

Give it a ⭐ on GitHub!
