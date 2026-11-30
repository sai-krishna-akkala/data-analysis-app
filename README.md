# 🔍 Automated EDA & No-Code Data Analysis Web App

> **Live Deployed Streamlit + Python + SQL Server Platform** enabling business stakeholders and analysts to ingest CSV or SQL Server tables, clean missing/duplicate values, filter records, and generate interactive charts without writing code.

🚀 **Live App:** [web-app-analyze-by-clicks.streamlit.app](https://web-app-analyze-by-clicks.streamlit.app/)

![Python](https://img.shields.io/badge/Python-Pandas_%26_NumPy-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Deployed_Live-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![SQL Server](https://img.shields.io/badge/SQL_Server-pyodbc-CC2927?style=for-the-badge&logo=microsoftsqlserver&logoColor=white)

---

## 🖼️ Application Screenshots

### Home & Data Source Ingestion (CSV / SQL Server)
![Home Page](images/home.png)

### Exploratory Data Analysis (EDA)
![EDA View](images/eda.png)

### Dynamic Filtering
![Filtering View](images/filter.png)

### Data Cleaning Controls
![Data Cleaning View](images/clean.png)

### Interactive Visualizations
![Visualizations View](images/visual1.png)

---

## 🎯 Key Business Impact & Capabilities

- **Self-Service Analytics Without Code:** Eliminates repetitive Python/SQL boilerplate for non-technical stakeholders by turning CSV and SQL Server profiling into a click-driven workflow.
- **Dual Data Source Ingestion:** Supports direct **CSV file uploads** as well as live **Microsoft SQL Server** connections via `pyodbc` (Windows Trusted Connection or SQL Authentication).
- **Automated EDA & Data Cleaning:** One-click dataset inspection (`head`, `tail`, `shape`, `describe`, `info`, missing-value counts), null handling, duplicate removal, and row filtering.
- **Interactive Visual Exploration:** Generates dynamic charts using **Matplotlib** and **Plotly** so users can inspect distributions and trends interactively.

---

## 🛠️ Tech Stack

- **Frontend / App Framework:** Streamlit (`.streamlit/config.toml` custom styling)
- **Data Processing:** Python, Pandas, NumPy
- **Visualization:** Matplotlib, Plotly
- **Database Connector:** `pyodbc` (ODBC Driver 17 for SQL Server)

---

## 📂 Repository Structure

```text
data-analysis-app/
├── app.py                # Main Streamlit application (553 lines)
├── requirements.txt      # streamlit, pandas, numpy, matplotlib, plotly, pyodbc
├── .streamlit/
│   └── config.toml       # Theme configuration
├── images/               # Application UI screenshots
└── README.md
```

---

## 🚀 How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com/sai-krishna-akkala/data-analysis-app.git
   cd data-analysis-app
   ```
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Launch the app:**
   ```bash
   streamlit run app.py
   ```
   Or try the live hosted version directly: **[web-app-analyze-by-clicks.streamlit.app](https://web-app-analyze-by-clicks.streamlit.app/)**

---

**Author:** Akkala Venkata Sai Krishna · [Portfolio](https://sai-krishna-akkala.github.io/portfolio/) · [LinkedIn](https://www.linkedin.com/in/venkata-krishna03)
