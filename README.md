# 📱 Mobile Price Range Prediction Web App

A Machine Learning web application that predicts the **price range of a mobile phone** based on its specifications using **XGBoost** and **Streamlit**.

---

## 🚀 Project Overview
The goal of this project is to build an end-to-end Machine Learning system:
- Train a powerful classification model
- Save the trained model
- Deploy it as an interactive **web application**

The app allows users to input mobile phone features and get the predicted **price category** instantly.

---

## 🧠 Machine Learning Model
- **Algorithm:** XGBoost Classifier
- **Problem Type:** Multi-class Classification
- **Target Variable:** `price_range` (0 = Low, 3 = High)
- **Why XGBoost?**
  - High performance on structured data
  - Handles non-linear relationships well
  - No need for feature scaling
  - Widely used in real-world ML applications

---

## 📊 Dataset
- Source: Kaggle (Mobile Price Classification Dataset)
- Features include:
  - Battery power
  - RAM
  - Screen size
  - Camera specs
  - Connectivity features (3G, 4G, WiFi)
- Target:
  - `price_range` (0, 1, 2, 3)

---

## 🌐 Web Application
- Built using **Streamlit**
- Features:
  - Sidebar navigation
  - Data exploration & visualization
  - Correlation heatmap
  - Price prediction using trained model

---

## 🛠️ Technologies Used
- Python
- Pandas & NumPy
- Scikit-learn
- XGBoost
- Matplotlib & Seaborn
- Streamlit
- Joblib

---

## ▶️ How to Run the App Locally

### 1️⃣ Clone the repository
```bash
git clone https://github.com/your-username/Mobile-Price.git
cd Mobile-Price
