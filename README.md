# 🚀 Maternal Health Risk Prediction & Explainability Demo Suites

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=flat&logo=python&logoColor=white)
![Gradio](https://img.shields.io/badge/Gradio-4.0%2B-orange?style=flat&logo=gradio&logoColor=white)
![CatBoost](https://img.shields.io/badge/CatBoost-Classifier-yellow?style=flat&logo=catboost&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.0%2B-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![LIME](https://img.shields.io/badge/XAI-LIME-green?style=flat)
![FastAPI](https://img.shields.io/badge/FastAPI-0.95%2B-009688?style=flat&logo=fastapi&logoColor=white)

## 📌 Overview

The **Maternal Health Risk Prediction & Explainability Demo Suites** is a clinical decision support system (CDSS) designed to evaluate and triage maternal health risks during pregnancy. By ingesting six fundamental physiological parameters—**Age, Systolic Blood Pressure, Diastolic Blood Pressure, Blood Glucose, Body Temperature, and Heart Rate**—the platform classifies patient risk into one of three standardized clinical categories: **Low Risk**, **Mid Risk**, or **High Risk**.

To demonstrate operational deployment tradeoffs in clinical machine learning engineering, this codebase provides two distinct architectural implementations:

* 📦 **Monolithic / Direct Engine (`Not_API/gradio_app.py` + `Not_API/function.py`)**: A fully integrated, single-process application where the CatBoost classification pipeline, preprocessing transforms, and local interpretable model-agnostic explanations (LIME) execute within the same process boundary as the Gradio UI server.
* 🌐 **Decoupled / Microservice Client (`Use_API/gradio_app.py`)**: A distributed architecture where UI interaction is decoupled from backend computation. User inputs are structured into form-encoded payloads and dispatched over network boundaries to a remote FastAPI microservice handling inference (`/predict`) and explainability (`/explain`).

This repository acts as a blueprint for evaluating latency, fault isolation, dependency footprint, and explainability integration across localized vs. microservice-backed machine learning serving systems.

---

## 🎯 Context & Problem Statement

### 🏥 The Clinical Triage Challenge
Maternal mortality remains a critical healthcare metric globally. Early detection of high-risk physiological indicators (e.g., severe preeclampsia heralded by elevated systolic blood pressure or gestational diabetes indicated by high blood glucose) allows healthcare providers to intervene before adverse outcomes occur. In rural or resource-constrained environments, triage systems must provide rapid, explainable risk assessments to assist clinical personnel.

### ⚙️ Machine Learning & Explainability (XAI)
Black-box machine learning models can yield high statistical performance, but lack clinical trust if healthcare providers cannot verify *why* a specific risk tier was assigned. By combining gradient-boosted decision trees (CatBoost) with local feature-attribution explanations (LIME), this system highlights the exact vital metrics driving a patient's risk profile (e.g., indicating that Blood Glucose $> 10 \text{ mmol/L}$ was the primary driver for a **High Risk** rating).

### 🏗️ Architectural Evaluation Strategy
Deploying machine learning models in healthcare requires balancing deployment complexity with operational resilience:
* **Direct Embedded Pattern**: Minimizes infrastructure dependencies and eliminates network serialization latency, ideal for localized point-of-care embedded devices.
* **API Microservice Pattern**: Enables centralized model lifecycle management, scale-out inference, and multi-client access (web, mobile, EHR integrations), but introduces network dependency, latency overhead, and distributed error modes.

---

## 📊 Quantitative Metrics

The underlying machine learning engine utilizes a hyperparameter-tuned **CatBoost Gradient Boosting Classifier** trained on patient records collected from rural clinical settings in Bangladesh.

### 📈 Global Classifier Performance

The model was evaluated against a held-out test dataset ($N = 91$ unique patient test cases derived from an overall baseline dataset of $N = 452$ records).

| Evaluation Metric | Benchmark Value | Metric Description / Clinical Interpretation |
| :--- | :--- | :--- |
| 🎯 **Overall Accuracy** | **71.00%** | Percentage of total patient risk categories correctly assigned. |
| 📐 **Macro Precision** | **64.95%** | Unweighted average precision across Low, Mid, and High risk classes. |
| 🔄 **Macro Recall** | **63.07%** | Unweighted average sensitivity across all clinical risk classes. |
| ⚖️ **Macro F1-Score** | **63.13%** | Harmonic mean balancing precision and recall across risk categories. |
| 📉 **Log Loss** | **0.6590** | Cross-entropy loss measuring model confidence alignment. |
| 🧪 **Training Set Size** | **$N = 361$** | Records used to fit the model (80% stratified split of the 452 cleaned records). |
| 🗂️ **Total Cleaned Dataset** | **$N = 452$** | Unique patient records sourced from the UCI Maternal Health Risk dataset, after removing 562 duplicate rows from the 1,014 raw records. |

### 🔍 Class-Specific Diagnostic Insights
* 🟢 **Low Risk & 🔴 High Risk Classes**: Exhibit strong linear and non-linear feature separation. Decision boundaries are primarily driven by **Blood Glucose (`BS`)** and **Systolic Blood Pressure (`SystolicBP`)**.
* 🟡 **Mid Risk Class**: Represents the primary source of decision ambiguity, yielding a significantly lower class-level F1-score (~0.29). This is caused by continuous feature distribution overlaps where intermediate physiological values blend into upper Low-Risk and lower High-Risk boundaries.

---

## 📷 Screenshots & Demo

### 1. Landing Interface
![Landing Interface](assets/home_ui.png)  
*The primary interactive user interface featuring bounded clinical sliders and input fields configured according to domain physiological limits.*

### 2. Direct Monolithic Triage & Inference
![Direct App Interface](assets/direct_ui.png)  
*In-process prediction rendering real-time risk classification alongside model confidence percentages without external API calls.*

### 3. Feature Importance & Local XAI Explanation
![LIME Explanation Output](assets/lime_explanation.png)  
*Dynamic LIME feature contribution visualization injected into a custom dark-mode styled HTML frame, displaying top positive and negative risk factors.*

---

## ⚙️ Architecture & Data Flow

### 🔐 Core Components & Execution Mechanics

#### 🤖 1. Feature Input Schema Contract
The system validates incoming numerical vitals using strict clinical input boundaries enforced at the UI widget and payload levels:

| Parameter | Key | Data Type | Range Bounds | Default Value | Clinical Unit |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 👤 Patient Age | `Age` | Integer | $10 \le \text{Age} \le 70$ | `25` | Years |
| 🫀 Systolic BP | `SystolicBP` | Integer | $70 \le \text{SBP} \le 160$ | `120` | mmHg |
| 🫀 Diastolic BP | `DiastolicBP` | Integer | $49 \le \text{DBP} \le 100$ | `80` | mmHg |
| 🩸 Blood Glucose | `BS` | Float | $6.0 \le \text{BS} \le 19.0$ | `7.5` | mmol/L |
| 🌡️ Body Temp | `BodyTemp` | Float | $98.0 \le \text{Temp} \le 103.0$ | `98.6` | °F |
| 💓 Heart Rate | `HeartRate` | Integer | $60 \le \text{HR} \le 90$ | `75` | BPM |

#### 🔄 2. In-Process Inference & Pipeline Mechanics (`function.py`)
1. **Data Structuring**: Standardizes raw input parameters into a $1 \times 6$ Pandas DataFrame $\mathbf{X}_{\text{raw}} \in \mathbb{R}^{1 \times 6}$ matching training feature vectors.
2. **Scikit-Learn Pipeline Dissection**: The binary model payload (`best_hp_model.joblib`) contains a multi-stage pipeline, dissected as follows:
   ```python
   preprocessor = pipeline.named_steps["Preprocessing"]
   estimator = pipeline.named_steps["Model"]
   ```
3. **Probability Evaluation**:
   * Generates target label prediction $\hat{y} \in \{0, 1, 2\} \implies \{\text{Low Risk}, \text{Mid Risk}, \text{High Risk}\}$.
   * Derives class distribution vector $\mathbf{P} = [p_{\text{low}}, p_{\text{mid}}, p_{\text{high}}]$.
   * Evaluates top prediction confidence as $\max(\mathbf{P}) \times 100\%$.
4. **Local Feature Attribution (LIME)**:
   * Transforms input vector: $\mathbf{X}_{\text{processed}} = \text{Preprocessor.transform}(\mathbf{X}_{\text{raw}})$.
   * Instantiates `LimeTabularExplainer` fed with pre-processed training feature distribution matrices (`lime_training_data.npy`).
   * Computes localized perturbation weights directly against `Estimator.predict_proba`.
   * Produces an isolated HTML/D3.js dynamic visual payload.

#### 🎨 3. Dynamic Visual Styling Engine
To maintain UI cohesion within dark-theme applications, the system interceptively injects dynamic CSS rules into the LIME HTML string before rendering it inside a sandboxed `<iframe>`:

```css
<style>
    body { background-color: transparent !important; color: #E0E0E0 !important; }
    svg text { fill: #E0E0E0 !important; }
    .lime-table { color: #E0E0E0 !important; }
    .lime-table th, .lime-table td { border-color: #444444 !important; }
</style>
```

### 🔁 End-to-End System Topology Diagram

```mermaid
flowchart TD
    subgraph UI["💻 Client Interface Layer (Gradio Soft Theme)"]
        A["👤 User Enters Vitals (6 Parameters)"] --> B{"🔀 Select Deployment Pattern"}
    end

    subgraph DirectApp["📦 Monolithic Direct Engine (Not_API/gradio_app.py)"]
        B -->|"In-Process Call"| C["🛠️ prepare_data() -> Pandas DataFrame"]
        C --> D["⚙️ Scikit-Learn Pipeline Preprocessor"]
        D --> E["🤖 CatBoost Estimator (.predict_proba)"]
        D --> F["🔍 LIME Explainer Engine (lime_training_data.npy)"]
        F --> G["🎨 Inject Dark-Mode Dynamic CSS"]
    end

    subgraph ApiApp["🌐 Decoupled Microservice Client (Use_API/gradio_app.py)"]
        B -->|"HTTP POST (Form-Encoded Payload)"| H["📡 Remote FastAPI Endpoint /predict"]
        B -->|"HTTP POST (Form-Encoded Payload)"| I["📡 Remote FastAPI Endpoint /explain"]
        H --> J["☁️ Remote Backend Compute Engine"]
        I --> J
        J --> K["📥 Serialize JSON & HTML Response"]
    end

    E --> L["📊 Output Risk Label & Confidence Meter"]
    G --> M["🖼️ Inject HTML Frame into DOM srcdoc"]
    K --> L
    K --> M
```
*Note: This architecture diagram is AI-generated using Mermaid.js. If you encounter rendering issues on certain platforms, minor manual syntax adjustments (e.g., escaping special characters or fixing subgraph IDs) may be required.*

---

## 💻 Installation & Reproduction Steps

### 📋 Prerequisites & System Requirements
* **Python**: Version `3.8` or higher installed.
* **Environment**: Virtual environment manager (`venv` or `conda`).
* **OS Support**: Linux, macOS, or Windows (WSL recommended).

### 🛠️ Step-by-Step Environment Setup

1. **Clone the Repository**:
   ```bash
   git clone https://github.com/viochris/Maternal-Health-Risk-Gradio.git
   cd Maternal-Health-Risk-Gradio
   ```

2. **Initialize and Activate Virtual Environment**:
   ```bash
   # On Linux/macOS
   python3 -m venv venv
   source venv/bin/activate

   # On Windows
   python -m venv venv
   venv\Scripts\activate
   ```

3. **Install Dependencies**:
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

   *Core dependency manifest:*
   ```text
   gradio>=4.0.0
   requests>=2.28.0
   pandas>=1.5.0
   numpy>=1.21.0
   scipy>=1.7.0
   lime>=0.2.01
   joblib>=1.2.0
   catboost>=1.1
   ```

4. **Environment Configuration**:
   The applications read an optional `PORT` environment variable (defaults to `7860` if unconfigured):
   ```bash
   export PORT=7860
   ```

### 🚀 Launching the Applications

#### Option A: Launch Monolithic Direct Application (Recommended for offline testing)
```bash
cd Not_API
python gradio_app.py
```
* Access the web UI locally at `http://127.0.0.1:7860`.
* Requires the `Maternal-Health-Risk-Model/` folder (containing `best_hp_model.joblib`, `feature_names.joblib`, `lime_training_data.npy`) to be reachable via a relative path from `Not_API/`.

#### Option B: Launch Decoupled Microservice Client Application
```bash
cd Use_API
python gradio_app.py
```
* Access the API client UI locally at `http://127.0.0.1:7860`.
* Note: this app has no local model dependency — it only makes HTTP requests to the `MATERNAL_HEALTH_RISK_BASE_URL` defined at the top of `gradio_app.py`.

---

## ⚠️ System Limitations & Future Work

### 🚨 Operational Callout (Hugging Face Space Status)

> ⚠️ **CRITICAL DEPLOYMENT NOTICE**
> 
> * **Direct App (`Not_API/gradio_app.py`)**: Deployed and fully operational at [`Silvio0/maternal-risk-gradio-direct`](https://huggingface.co/spaces/Silvio0/maternal-risk-gradio-direct). It self-contains all pipeline binaries (`best_hp_model.joblib`, `lime_training_data.npy`) and handles local real-time inference without external service requirements.
> * **API Client App (`Use_API/gradio_app.py`)**: Deployed at [`Silvio0/maternal-risk-gradio-use-api`](https://huggingface.co/spaces/Silvio0/maternal-risk-gradio-use-api). This Space targets a remote demonstration endpoint (`https://silvio0-maternal-health-api.hf.space`). Because the external FastAPI backend microservice is **not actively hosted**, prediction and explanation requests on this specific Space will trigger intentional connection errors (`🚨 [NETWORK ERROR]`). This application serves as an architectural pattern reference for remote API integration and error handling.

---

### 🏛️ Architectural & Technical Limitations

#### 1. Codebase Duplication & Schema Coupling
* High redundancy exists between `Not_API/gradio_app.py` and `Use_API/gradio_app.py` regarding dynamic CSS strings, HTML iframe wrappers, form definitions, and error handling structures. Schema changes require synchronized updates across multiple scripts.

#### 2. Single-Patient Transaction Constraint ($N=1$)
* The input pipeline is hardcoded to single-record evaluation ($1 \times 6$ arrays). The system lacks batch processing interfaces, batch prediction endpoints, or CSV file upload workflows.

#### 3. Synchronous Network Operations & Latency Bottlenecks
* The API client (`Use_API/gradio_app.py`) employs blocking `requests.post()` calls sequentially inside callback routines. Under high user concurrency or network degradation, transactions risk reaching 15-second or 30-second network timeouts.

---

### 🩺 Runtime & Clinical Domain Limitations

#### 1. Geographic & Demographic Sample Constraints
* The model's underlying dataset is anchored on 452 total unique records collected from rural clinical sites in Bangladesh (361 of which were used for training). Feature distributions (e.g., physiological baselines for blood pressure and glucose) may not generalize to wider international demographic profiles or alternative clinical contexts.

#### 2. Mid-Risk Decision Boundary Ambiguity
* The CatBoost estimator exhibits notable classification error on the "Mid Risk" class ($F_1 \approx 0.29$). Intermediate clinical vitals frequently overlap with lower High-Risk or upper Low-Risk distributions, creating sensitivity gaps for mid-tier risk patient classification.

#### 3. Governance, Authentication & Compliance Requirements
* The demonstration software lacks API token validation, rate-limiting headers, user role-based access controls (RBAC), audit logging, or HIPAA/GDPR data privacy controls. It is designed exclusively for research, architectural prototyping, and demonstration purposes.

---

---
**Author:** [Silvio Christian, Joe](https://github.com/viochris)

*“Bridging the gap between machine learning performance, clinical interpretability, and robust deployment architectures.”*
