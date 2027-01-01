# 🩺 Maternal Health Risk Predictor | Dual-Architecture Gradio & LIME XAI

![Python](https://img.shields.io/badge/Python-3.12%2B-blue?style=flat&logo=python&logoColor=white)
![Gradio](https://img.shields.io/badge/Gradio-6.34.0-orange?style=flat&logo=gradio&logoColor=white)
![CatBoost](https://img.shields.io/badge/CatBoost-1.2.10-yellowgreen?style=flat)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![LIME](https://img.shields.io/badge/XAI-LIME-green?style=flat)
![FastAPI](https://img.shields.io/badge/FastAPI-Client-009688?style=flat&logo=fastapi&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=flat)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Hugging%20Face%20Spaces-FFD21E?style=flat&logo=huggingface&logoColor=black)](https://huggingface.co/spaces/Silvio0/maternal-risk-gradio-direct)

## 📌 Overview

**Maternal Health Risk Predictor (Gradio Edition)** is an interactive clinical risk-triage application that classifies pregnancy-related health risk across three categories (**Low Risk**, **Mid Risk**, and **High Risk**) from six routine physiological vital signs. It serves as the Gradio counterpart to the Streamlit dashboard in this portfolio, pairing a clean single-page web interface with class-wise probability breakdowns and an embedded **LIME** explanation so reviewers can inspect which vital signs influenced every prediction rather than trusting an unexplained label.

Just like its Streamlit companion, this repository implements **two parallel deployment architectures** sharing the same trained 3-class CatBoost pipeline and Gradio interface layout. The **Monolithic Direct Engine** (`Not_API/`) loads the serialized model, background data, and feature metadata directly into Python memory and executes preprocessing, inference, and LIME generation in-process with zero network round-trips. The **Decoupled Microservice Client** (`Use_API/`) contains no local model files and instead dispatches form-encoded HTTP requests to a remote FastAPI backend (`POST /predict` and `POST /explain`).

A notable technical enhancement in this repository's `Not_API/function.py` is how LIME presents explanations: the stored background matrix (`lime_training_data.npy`) is **inverse-transformed back into original clinical units** (`mmHg`, `mmol/L`, `°F`, `BPM`, `Years`) before constructing the explainer. That lets the embedded dark-mode LIME iframe display human-readable thresholds rather than standardized z-scores, making each explanation far easier for non-technical readers to interpret.

### 🔗 Live Deployments
* **Monolithic Direct App (Fully Functional):** [Silvio0/maternal-risk-gradio-direct](https://huggingface.co/spaces/Silvio0/maternal-risk-gradio-direct) on Hugging Face Spaces: self-contained and running both CatBoost inference and original-unit LIME explanations in-process using the artifacts bundled in `Maternal-Health-Risk-Model/`. Nothing needs to be installed locally, and you can test different vital-sign combinations directly in your browser.
* **API-Consumer Client App (Demonstration Only):** [Silvio0/maternal-risk-gradio-use-api](https://huggingface.co/spaces/Silvio0/maternal-risk-gradio-use-api) is live on Hugging Face Spaces and uses a **placeholder/example backend URL** (`https://silvio0-maternal-health-api.hf.space`, not an active hosted server, returns `HTTP 404`) showing where to insert your own live FastAPI URL. Submitting the form on this variant intentionally surfaces the client's structured `[API Error]` / `[NETWORK ERROR]` handling as an architectural reference for decoupled REST integration.

> ⚠️ **Medical Disclaimer:** This repository is strictly an educational, architectural, and portfolio demonstration. Its underlying model was trained on a small historical dataset of 452 cleaned records from rural Bangladesh and is **not** a medical device. It must never be used to diagnose, screen, prescribe, or replace consultation with a qualified doctor, midwife, or healthcare professional.

---

## ✨ Key Features

* 🏗️ **Side-by-side dual deployment patterns.** Both `Not_API/gradio_app.py` and `Use_API/gradio_app.py` expose identical Gradio input widgets, output cards, probability labels, and dark-mode LIME iframe wrappers while executing completely different backends. Comparing the two files makes practical engineering trade-offs concrete, including memory usage, startup caching, network serialization, timeout handling, and fault isolation.
* 🩺 **Three-class maternal risk triage.** Preserves all three original categories (**Low Risk**, **Mid Risk**, and **High Risk**) from the [UCI Maternal Health Risk Dataset](https://archive.ics.uci.edu/dataset/863/maternal+health+risk) rather than collapsing them into a binary target. Alongside the uppercase winning risk label and confidence score, Gradio's `gr.Label` widget visualizes the probability share of all three classes rounded to four decimal places.
* 🧠 **Original-unit LIME explainability in a sandboxed iframe.** In `Not_API/function.py`, `explain()` pulls the fitted `Standard Scaler` from the scikit-learn pipeline and inverse-transforms `lime_training_data.npy` back into real clinical units before wrapping predictions with `predict_original()`. The resulting HTML/D3.js chart is styled with dark-mode CSS overrides, escaped with `html.escape()`, and embedded via `<iframe srcdoc="...">` so Gradio's built-in script sanitization does not strip LIME's interactive charts.
* 🛡️ **Granular `gr.Error` exception routing.** Rather than allowing unhandled tracebacks to crash requests, both `Not_API/` and `Use_API/` classify failures into explicit categories (`DATA ERROR`, `MODEL ERROR`, `LIME ERROR`, `API ERROR`, `NETWORK ERROR`, `TIMEOUT ERROR`, `PAYLOAD ERROR`, and `SYSTEM ERROR`) and re-raise intentional `gr.Error` objects cleanly so Gradio surfaces clear, actionable toast banners to the user.
* ⚡ **Startup model loading & portable file paths.** Executing `load_models()` once at module level ensures Gradio loads `best_hp_model.joblib`, `lime_training_data.npy`, and `feature_names.joblib` only during server startup instead of on every prediction click. Resolving the artifact folder with `Path(__file__).resolve().parent.parent / "Maternal-Health-Risk-Model"` prevents path errors whether the app is launched from the repository root or from inside `Not_API/`.
* ⚙️ **ZeroGPU & deployment-ready Gradio configuration.** Both apps bind to `server_name="0.0.0.0"`, read `PORT` from environment variables (defaulting to `7860`), disable unsolicited flagging via `flagging_mode="never"`, apply `gr.themes.Soft()`, and decorate their main handler with `@spaces.GPU` (`spaces==0.52.1`) to satisfy Hugging Face Spaces' free-tier ZeroGPU startup check cleanly.

---

## 🎯 Context & Problem Statement

Pregnancy-related complications such as severe preeclampsia, gestational hypertension, and hyperglycemia often develop through subtle changes across routine vital signs before escalating into medical emergencies. In rural or resource-constrained healthcare facilities, rapid first-pass triage helps frontline personnel recognize which patients warrant closer monitoring or specialist referral. However, statistical performance alone does not earn clinical trust when a black-box classifier cannot explain which physiological measurements drove a warning.

Beyond explainability, deploying clinical machine learning models introduces real architectural decisions. Embedding the preprocessing pipeline, CatBoost model, and LIME explainer directly inside the UI process eliminates network latency and external dependencies, yet it ties frontend memory and scaling directly to model execution. Decoupling inference behind a FastAPI microservice enables independent scaling and multi-client reuse across web, mobile, or EHR systems, yet it adds sequential HTTP latency, serialization complexity, and remote outage modes that the frontend must handle gracefully.

| Question | Does This Project Answer It? | How |
| :--- | :--- | :--- |
| **Which risk tier matches a given patient profile in this dataset?** | Yes, for the UCI dataset | 3-class tuned CatBoost pipeline trained on 6 vital signs |
| **Which physiological metrics drove a single prediction?** | Yes, in original clinical units | `LimeTabularExplainer` with inverse-transformed background data |
| **How do monolith and microservice Gradio apps differ in code?** | Yes, side by side | Identical Gradio UI in `Not_API/` (in-process) vs. `Use_API/` (REST client) |
| **Is a "High Risk" result a clinical diagnosis?** | No | Requires proper examination and judgment from a qualified clinician |
| **Does the model generalize globally across populations?** | Not established | Trained on 452 cleaned rows from rural Bangladesh; external validation required |

---

## 🤔 Why This Project Was Built

This project was built to explore how the exact same clinical machine learning pipeline translates from **Streamlit** to **Gradio** while keeping strict parity between two contrasting serving architectures. Working with Gradio introduces distinct frontend engineering constraints compared with Streamlit, such as returning typed output tuples to `gr.Interface`, raising `gr.Error` instead of calling `st.stop()`, and isolating LIME's D3.js script payload inside an escaped `srcdoc` iframe so it renders reliably without being sanitized away.

Implementing both `Not_API/` and `Use_API/` inside one repository also makes deployment trade-offs tangible for anyone reviewing the codebase. You can inspect how local module-level artifact caching compares with blocking `requests.post()` calls, how Gradio formats class distributions through `gr.Label`, and why clear error routing matters as soon as a remote server sits between the interface and the model.

---

## 💡 What It Solves and Why

| Need | How Far It Is Met | How the App Handles It | Why It Matters |
| :--- | :--- | :--- | :--- |
| **Turning six vital signs into a clear triage output** | Met for this dataset | `gr.Textbox` label/confidence + `gr.Label` class breakdown | Keeps both the winning tier and competing probabilities visible |
| **Explaining predictions in human-readable units** | Met (local approximation) | Inverse-transforms scaled background data before calling LIME | Displays intuitive units (`mmHg`, `mmol/L`, `°F`) instead of raw z-scores |
| **Comparing monolithic vs. decoupled Gradio deployments** | Met | Parallel `Not_API/` and `Use_API/` implementations with identical UIs | Highlights real differences in dependencies, caching, latency, and errors |
| **Rendering D3.js LIME charts safely inside Gradio** | Met | Dark-mode CSS injection + `html.escape()` inside `<iframe srcdoc>` | Prevents broken layouts, white-on-white text, and stripped scripts |
| **Handling missing files or offline backend servers** | Met | Structured `gr.Error` routing for every local and HTTP failure mode | Replaces raw Python tracebacks with clear diagnostic banners |
| **Processing batches of patients via CSV upload** | Not met | Single-patient manual form only (`N=1`) | Batch screening and export are documented as future work |

Together, these pieces make the repository a practical blueprint for pairing interpretable tabular machine learning with Gradio's interface model. Reviewers can inspect how the exact same 3-class CatBoost pipeline behaves across both local execution and a decoupled REST client, see how dark-mode D3.js explanations are embedded safely inside an escaped iframe, and read honest documentation about the limits separating a portfolio demo from a clinical production system.

---

## 🧭 Features in Detail

### 📝 Gradio Input Interface
The interface is declared via `gr.Interface` with six bounded `gr.Number` fields representing Age, Systolic BP, Diastolic BP, Blood Glucose, Body Temperature, and Heart Rate. Every field enforces minimum and maximum bounds matching the physiological limits of the training dataset and starts with a realistic baseline default, allowing immediate one-click testing as well as systematic sensitivity checks. Setting `flagging_mode="never"` keeps the UI uncluttered and avoids writing submitted measurements to local CSV logs.

### 📊 Risk Label & Probability Breakdown
Each submission returns four coordinated output components: the uppercase predicted class in `gr.Textbox`, the formatted top confidence percentage in `gr.Textbox`, a dictionary of rounded probabilities (`Low Risk`, `Mid Risk`, `High Risk`) passed to `gr.Label`, and the custom LIME HTML container passed to `gr.HTML`. Showing `gr.Label` alongside the winning tier prevents borderline predictions from looking artificially decisive when two classes sit close together.

### 🧠 Inverse-Transformed LIME inside a Sandboxed `<iframe>`
Unlike a naive LIME setup that shows standardized z-scores like `BS > 0.85`, `Not_API/function.py` extracts the fitted `Standard Scaler` from `best_model.named_steps["Preprocessing"]` and calls `scaler.inverse_transform(X_train_processed)`. When LIME generates synthetic variations in original units, a tiny wrapper function (`predict_original`) transforms them back through `preprocessor.transform()` before querying `ml_model.predict_proba`. Finally, `Not_API/gradio_app.py` prepends dark-mode CSS, escapes the HTML via `html.escape()`, and injects it into an `<iframe srcdoc="...">` so D3.js executes cleanly inside Gradio.

### 🛡️ Clean `gr.Error` Passthrough & Routing
In both `gradio_app.py` files, an explicit `except gr.Error: raise` clause sits directly above the generic `except Exception as e:` block. That prevents intentional validation or API errors raised earlier in the function from being caught and re-wrapped as `[UNKNOWN ERROR]`. Network failures in `Use_API/gradio_app.py` are further split into `ConnectionError`, `Timeout`, `JSONDecodeError`, non-200 HTTP statuses, and missing JSON keys so debugging stays straightforward.

---

## ⚖️ Dual-Architecture Comparison

| Dimension | Monolithic (`Not_API/`) | Microservice Client (`Use_API/`) |
| :--- | :--- | :--- |
| **Execution model** | Single Python process running Gradio, CatBoost, and LIME | Thin Gradio frontend calling an external FastAPI backend |
| **Model artifacts on disk** | Loads 3 files from `Maternal-Health-Risk-Model/` at startup | None; sends raw numerical inputs over HTTP POST |
| **LIME unit display** | Inverse-transformed back into original clinical units | Renders whatever HTML the remote `/explain` endpoint returns |
| **Core execution path** | `prepare_data()` → `predict()` → `explain()` in `function.py` | `POST /predict` (`timeout=15s`) → `POST /explain` (`timeout=30s`) |
| **Error mechanism** | Local `gr.Error` banners (`DATA`, `MODEL`, `LIME`, `SYSTEM`) | Network `gr.Error` banners (`API`, `NETWORK`, `TIMEOUT`, `PAYLOAD`) |
| **Network dependency** | None after startup; runs fully offline once installed | Requires a reachable FastAPI backend returning JSON and HTML |
| **Current live status** | **Fully functional** (`Silvio0/maternal-risk-gradio-direct`) | **Demo reference only** (Space live; legacy API returns `404`) |

---

## 📖 How to Use the App

1. **Open the live Hugging Face Space** (or run `python Not_API/gradio_app.py` locally) and review the six default baseline vital signs loaded into the input fields. Note that body temperature is entered in **Fahrenheit (`°F`)** rather than Celsius, and blood glucose uses **mmol/L** to match the training dataset units exactly.
2. **Adjust any combination of vital signs** within the enforced physiological boundaries and click **Submit**. Gradio calls `process_maternal_health()` once with all six values, returning the predicted risk tier, confidence score, three-class probability distribution, and embedded LIME breakdown in a single update.
3. **Inspect the `gr.Label` probability breakdown** together with the top label. Whenever two tiers sit close together, treat the result as uncertain rather than focusing exclusively on the single winning class name, because the model has lower separation power around intermediate **Mid Risk** values.
4. **Read the AI Decision Breakdown iframe** below the probabilities to check which original-unit vital signs pushed the prediction up or down. Treat those weights as evidence of how the *classifier* responded to the numbers, never as proof of clinical causation or a substitute for medical assessment.

### 📝 Input Fields Reference

| Parameter | Key | Data Type | Range Bounds | Default | Unit |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Patient Age** | `Age` | Integer | `10` – `70` | `25` | Years |
| **Systolic BP** | `SystolicBP` | Integer | `70` – `160` | `120` | mmHg |
| **Diastolic BP** | `DiastolicBP` | Integer | `49` – `100` | `80` | mmHg |
| **Blood Glucose** | `BS` | Float | `6.0` – `19.0` | `7.5` | mmol/L |
| **Body Temperature** | `BodyTemp` | Float | `98.0` – `103.0` | `98.6` | °F |
| **Heart Rate** | `HeartRate` | Integer | `60` – `90` | `75` | BPM |

---

## 📊 Quantitative Metrics

Both deployment editions target the exact same hyperparameter-tuned **3-class CatBoost Classifier** pipeline saved inside `Maternal-Health-Risk-Model/best_hp_model.joblib`. Unlike the separate binary (2-class) Streamlit triage project in this portfolio, this Gradio suite keeps all three original target levels (**Low Risk**, **Mid Risk**, and **High Risk**). The complete training, model comparison, class-imbalance experiments, and tuning notebook for this 3-class model live in the companion repository: **[Maternal-Health-Risk-Model-Research](https://github.com/viochris/Maternal-Health-Risk-Model-Research)**.

* **Dataset Source:** This project uses the official **[UCI Maternal Health Risk Dataset](https://archive.ics.uci.edu/dataset/863/maternal+health+risk)** (Dataset ID `863`), originally collected from hospitals, community clinics, and maternal healthcare centers in rural Bangladesh through an IoT-based risk monitoring system. The raw file contains `1,014` records spanning six physiological vital signs and a three-tier clinical risk label.
* **Total Cleaned Samples:** After removing **`562` exact duplicate rows** prior to splitting, **`452` unique patient instances** remain for training and evaluation. Removing duplicates before splitting is crucial on a compact clinical table so identical patient records cannot appear in both training and testing splits and artificially inflate accuracy.
* **Train / Test Distribution:** The cleaned dataset is partitioned into **`361` training rows (80% stratified split)** and **`91` held-out test rows (20%)**. Because the held-out set contains only 91 patients, every single misclassification shifts overall accuracy by just over one percentage point.

| Evaluation Metric | Held-Out Test Score | Clinical / Modeling Interpretation |
| :--- | :---: | :--- |
| **Overall Accuracy** | **71.00%** | Share of total test records assigned to the matching risk class |
| **Macro Precision** | **64.95%** | Unweighted average precision across Low, Mid, and High Risk |
| **Macro Recall** | **63.07%** | Unweighted average sensitivity across all three risk tiers |
| **Macro F1-Score** | **63.13%** | Harmonic mean balancing precision and recall across classes |
| **Log Loss** | **0.6590** | Cross-entropy loss measuring probability alignment |

* **Low Risk & High Risk Classes:** Show clearer separation across the feature space, driven heavily by **Blood Glucose (`BS`)** and **Systolic Blood Pressure (`SystolicBP`)**. Both extreme tiers behave far more consistently than the intermediate category when vital signs move sharply outside baseline ranges.
* **Mid Risk Class (`F1 ≈ 0.29`):** Remains the hardest class to separate because intermediate vital signs overlap heavily with upper Low-Risk and lower High-Risk records. Even modest shifts in age, blood pressure, or blood glucose can move a borderline profile across class boundaries, which is why reporting macro precision, recall, and F1 alongside overall accuracy is essential instead of letting the `71.00%` headline score hide weaker mid-tier reliability.

---

## 📷 Screenshots

### 1. Landing Interface
![Landing Interface](assets/home_ui.png)
*The main Gradio interface opens with the Maternal Health Dashboard header, medical disclaimer, and six bounded clinical number inputs arranged cleanly for immediate entry. Realistic baseline values are pre-filled so visitors can click Submit right away or edit individual vitals like blood pressure and blood glucose to observe how the risk tier and explanation react.*

### 2. Direct Monolithic Inference Output
![Direct App Interface](assets/direct_ui.png)
*After submission, the output panel displays the uppercase predicted risk tier, formatted Model Confidence Score, and Gradio's interactive `gr.Label` probability breakdown across Low Risk, Mid Risk, and High Risk. Showing all three class scores side by side lets reviewers spot borderline assessments immediately instead of seeing only a single winning label.*

### 3. Local Explainability (Original-Unit LIME Panel)
![LIME Explanation Output](assets/lime_explanation.png)
*The embedded AI Decision Breakdown panel renders LIME's tabular explanation inside a sandboxed dark-mode iframe with custom CSS overrides for SVG text, tables, and borders. Because background samples are inverse-transformed back to clinical units, the contribution rules appear in readable measurements rather than standardized z-scores.*

---

## 🏗️ Architecture & Data Flow

```mermaid
flowchart TD
    subgraph UI["Client Interface Layer (Gradio Soft Theme)"]
        A["User Enters 6 Vital Signs"] --> B{"Deployment Pattern"}
    end

    subgraph DirectApp["Monolithic Direct Engine (Not_API/gradio_app.py)"]
        B -->|"In-Process Call"| C["prepare_data() DataFrame"]
        C --> D["best_hp_model.joblib (Preprocessing + CatBoost)"]
        C --> E["LimeTabularExplainer (Inverse-Transformed Units)"]
        D --> F["Class Label & Probability Dict"]
        E --> G["Dark-Mode CSS + html.escape() Iframe"]
    end

    subgraph ApiApp["Decoupled Microservice Client (Use_API/gradio_app.py)"]
        B -->|"HTTP POST Form Payload"| H["Remote FastAPI /predict (timeout=15s)"]
        B -->|"HTTP POST Form Payload"| I["Remote FastAPI /explain (timeout=30s)"]
        H --> J["Remote Backend Server (Legacy HF Space)"]
        I --> J
        J --> K["JSON Metrics & Escaped LIME HTML"]
    end

    F --> L["Gradio Textbox & Label Outputs"]
    G --> M["Gradio HTML Iframe Output"]
    K --> L
    K --> M
```

### Internal Pipeline Dissection (`Not_API/function.py`)
`Not_API/function.py` isolates `preprocessor = best_model.named_steps["Preprocessing"]` and `ml_model = best_model.named_steps["Model"]` from the loaded pipeline, then calls `scaler.inverse_transform(X_train_processed)` using `preprocessor.named_transformers_["Standard Scaler"]`. During perturbation, `predict_original(rows)` rebuilds a DataFrame with `feature_names`, runs `preprocessor.transform()`, and returns `ml_model.predict_proba()`. Flattening `best_model.predict()` via `np.array(y_pred).flatten()` also keeps label extraction safe across estimators like CatBoost that may return 2D arrays.

---

## 🧩 Tech Stack

| Layer | Library / Version | Role in This Repository |
| :--- | :--- | :--- |
| **UI Framework** | `gradio==6.34.0`, `spaces==0.52.1` | Builds `gr.Interface`, input bounds, `gr.Label`, `gr.Error`, and HF Spaces compatibility |
| **HTTP Client** | `requests==2.34.2` | Sends synchronous form-encoded POST requests in `Use_API/gradio_app.py` |
| **Data Processing** | `pandas==3.1.2`, `numpy==2.6.0`, `scipy==1.18.1` | Constructs single-row DataFrames and handles numeric arrays |
| **ML Pipeline** | `scikit-learn==1.6.1`, `imbalanced-learn==0.14.2`, `catboost==1.2.10`, `xgboost==3.5.0` | Unpickles and executes the serialized 3-class CatBoost pipeline |
| **Explainability** | `lime==0.2.0.1` | Generates local tabular explanations in original clinical units |
| **Serialization** | `joblib==1.6.0` | Loads `best_hp_model.joblib` and `feature_names.joblib` at startup |

---

## 🔌 Integrations & What You Need

| Service or Component | Used For | Needed From You |
| :--- | :--- | :--- |
| **Hugging Face Spaces** | Hosting the live monolithic Gradio app (`maternal-risk-gradio-direct`) | Nothing required; open the link directly in a browser |
| **Local Model Artifacts** | Offline inference and LIME inside `Not_API/` | Already bundled in `Maternal-Health-Risk-Model/` |
| **Legacy FastAPI Space** | Target URL for `Use_API/gradio_app.py` | Currently inactive (`HTTP 404`); point to your own API to run live |
| **GitHub** | Source control for code, artifacts, and screenshots | Git only when cloning locally |

No database, user account, payment plan, or external LLM API key is required to run the monolithic edition. Submitted vital signs are processed solely in memory to generate a single response and are not logged or persisted by the application. Setting `flagging_mode="never"` also ensures Gradio never writes user-entered health measurements into local flagging CSV files, which keeps the runtime footprint minimal and avoids leaving stray data behind between test runs.

---

## 📁 Project Structure

```text
├── Not_API/
│   ├── function.py                               # Module-level loader, inference & inverse-unit LIME
│   └── gradio_app.py                             # Monolithic Gradio UI (in-process execution)
├── Use_API/
│   └── gradio_app.py                             # Microservice client UI (FastAPI REST consumer)
├── Maternal-Health-Risk-Model/
│   ├── best_hp_model.joblib                      # Tuned preprocessing + 3-class CatBoost pipeline
│   ├── feature_names.joblib                      # Feature labels for LIME display
│   └── lime_training_data.npy                    # Scaled background matrix for LIME
├── assets/
│   ├── home_ui.png                               # Gradio input form screenshot
│   ├── direct_ui.png                             # Prediction & probability output screenshot
│   └── lime_explanation.png                      # Dark-mode LIME iframe screenshot
├── requirements.txt                              # Pinned Python dependencies
├── LICENSE                                       # MIT License
└── README.md
```

---

## 💻 Installation & Reproduction Steps

### 📋 Prerequisites
* **Python 3.12 or newer** (the pinned NumPy and SciPy versions do not install on older releases) with `pip`. Using a virtual environment is recommended because serialized scikit-learn and CatBoost pipelines require matching package versions (`scikit-learn==1.6.1`, `catboost==1.2.10`, `joblib==1.6.0`) to unpickle cleanly without errors or silent incompatibility warnings.
* **No dataset download or API key is required** to run `Not_API/gradio_app.py`. All three model artifacts (`best_hp_model.joblib`, `feature_names.joblib`, and `lime_training_data.npy`) are already committed inside `Maternal-Health-Risk-Model/`, so live inference and original-unit LIME explanations work immediately once the pinned dependencies are installed in your virtual environment.

### 🛠️ Run Locally

#### 1. Clone the Repository
```bash
git clone https://github.com/viochris/Maternal-Health-Risk-Gradio.git
cd Maternal-Health-Risk-Gradio
```

#### 2. Create and Activate a Virtual Environment
```bash
# macOS / Linux
python3 -m venv venv
source venv/bin/activate

# Windows
python -m venv venv
venv\Scripts\activate
```

#### 3. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

#### 4. Launch Either Edition

**Option A: Monolithic Direct App (Recommended)**
```bash
python Not_API/gradio_app.py
```
Open `http://127.0.0.1:7860` in your browser to access the local Gradio interface. Because `Not_API/function.py` resolves `Maternal-Health-Risk-Model/` relative to its own file path via `Path(__file__).resolve().parent.parent`, the command works reliably from the repository root as well as if you first run `cd Not_API` and then `python gradio_app.py`. The model loads once during startup, so repeated test submissions respond quickly after the page initializes.

**Option B: Decoupled Microservice Client App (Architectural Demo)**
```bash
python Use_API/gradio_app.py
```
Optionally set `export PORT=7860` before launching. Note that `MATERNAL_HEALTH_RISK_BASE_URL` in `Use_API/gradio_app.py` is a **placeholder/example URL** (`https://silvio0-maternal-health-api.hf.space`, returns `HTTP 404`). Replace it with your own live FastAPI backend URL exposing `/predict` and `/explain` to run real remote inference; otherwise, form submissions demonstrate the client's `[API ERROR]` / `[NETWORK ERROR]` handling.

---

## 🛠️ Troubleshooting

| Symptom | Likely Cause | How to Fix |
| :--- | :--- | :--- |
| `[DATA ERROR] FileNotFoundError` at startup | Repository clone is incomplete or `Maternal-Health-Risk-Model/` was moved | Confirm all 3 artifact files exist inside `Maternal-Health-Risk-Model/` |
| `AttributeError` or unpickling failure | Installed `scikit-learn` / `catboost` versions differ from `requirements.txt` | Recreate a clean venv and run `pip install -r requirements.txt` |
| `[NETWORK ERROR]` or `404` in `Use_API/` | Default remote FastAPI Space is inactive (`HTTP 404`) | Run `Not_API/gradio_app.py` for live predictions, or change `MATERNAL_HEALTH_RISK_BASE_URL` |
| LIME iframe appears blank or clipped | Browser blocked inline scripts or height needs scrolling | Scroll inside the 400px iframe container or inspect browser console |
| Port `7860` already in use | Another Gradio app is running locally | Pass a different port with `PORT=7861 python Not_API/gradio_app.py` |

---

## 💪 Strengths
* **Readable original-unit LIME explanations.** Inverse-transforming the background data before constructing `LimeTabularExplainer` means feature thresholds appear in intuitive clinical units (`mmHg`, `mmol/L`, `°F`) rather than opaque standardized z-scores, which makes local explanations far easier to review and explain.
* **Clean architectural comparison in Gradio.** Keeping both a monolithic direct engine (`Not_API/`) and a decoupled REST client (`Use_API/`) over identical inputs and outputs illustrates real deployment trade-offs in dependency footprint, latency, error handling, and iframe isolation inside a single repository.
* **Safe, themed D3.js rendering.** Escaping LIME HTML with `html.escape()` inside a sandboxed `<iframe srcdoc>` plus targeted dark-mode CSS overrides ensures interactive visualizations render crisply without tripping Gradio's script sanitization rules. Keeping the styling transparent inside the iframe also lets it inherit the surrounding dark card seamlessly, preventing unreadable black-on-dark labels or jarring white boxes around the chart.
* **Portable, zero-key reproducibility.** Dynamic `MODEL_DIR` resolution via `pathlib.Path`, pinned `requirements.txt`, and committed model artifacts let anyone clone and launch the working monolithic app in minutes from either the repository root or `Not_API/`. There are no external credentials to provision, no separate dataset downloads required for inference, and no manual path edits needed before testing predictions locally.

---

## ⚠️ System Limitations

### 🏗️ Architectural Limitations
* **Placeholder backend URL for `Use_API/`.** Both Gradio Hugging Face Spaces (`maternal-risk-gradio-direct` and `maternal-risk-gradio-use-api`) are live and configured with `@spaces.GPU` for ZeroGPU compatibility. The `MATERNAL_HEALTH_RISK_BASE_URL` value in `Use_API/gradio_app.py` (`https://silvio0-maternal-health-api.hf.space`) is an example placeholder rather than an active backend (returns `HTTP 404`). Replace it with your own live FastAPI URL to run remote inference, while `Not_API/` performs live inference out of the box.
* **Code duplication across editions.** Dark-mode CSS overrides, iframe wrapper markup, `gr.Number` bounds, launch configuration, and error-routing blocks are duplicated between `Not_API/gradio_app.py` and `Use_API/gradio_app.py`, so schema or styling updates must be applied in both files manually.
* **Single-patient constraint (`N=1`).** Both interfaces accept only one manually entered profile per request and do not support batch CSV uploads, bulk triage tables, or downloadable prediction reports. That keeps the demonstration focused and simple to follow, yet anyone evaluating dozens or hundreds of patient records at once would currently need to submit each row individually or call the model directly inside Python.
* **Sequential blocking HTTP requests.** `Use_API/gradio_app.py` runs `requests.post(/predict)` and `requests.post(/explain)` synchronously inside the callback, which means the explanation call waits until the prediction call finishes before even leaving the client. Under slow networks, cold-starting containers, or concurrent usage, that blocking pattern increases total latency and makes transactions more likely to hit the 15-second or 30-second timeouts.

### 🔬 Runtime & Domain Limitations
* **Small, geographically narrow dataset.** Model weights come from `452` cleaned unique patient rows (`361` train, `91` test) collected from rural healthcare centers in Bangladesh. Physiological baselines and label distributions may not generalize to other countries or hospital systems without fresh local validation.
* **Mid Risk boundary overlap (`F1 ≈ 0.29`).** The **Mid Risk** class overlaps heavily with both Low Risk and High Risk across age, blood pressure, and glucose measurements, causing notably lower sensitivity and precision on mid-tier predictions compared with the two extreme classes.
* **No clinical calibration or causality.** Probability values represent relative model confidence learned from a compact historical benchmark rather than calibrated hospital risk odds. Likewise, LIME weights approximate local *classifier* behavior around a single row by sampling perturbations around it; they show which numbers influenced the prediction and must never be read as proof of medical cause and effect.
* **No authentication, rate limiting, or compliance controls.** Built solely as an educational portfolio demonstration, the app omits API token authentication, request throttling, role-based access control, audit logging, and HIPAA/GDPR compliance safeguards. Moving anything resembling this workflow toward real clinical usage would require formal security review, encrypted storage, and governance oversight from qualified healthcare teams.

---

## 💡 Suggestions

### For Users
Use this app to explore how routine vital signs move both the three-class probabilities and the original-unit LIME weights, never as a medical checkup. Read all three probability bars in `gr.Label` alongside the top class, especially when **Mid Risk** sits close to **Low Risk** or **High Risk**. Avoid submitting personally identifiable health data into public demos hosted on shared infrastructure.

### For Future Development
* **Extract shared Gradio UI and CSS helpers** into a common module imported by both `Not_API/` and `Use_API/` so iframe styling, input bounds, launch parameters, and error routing only have to be maintained in one place. Centralizing those pieces prevents visual or validation drift between the monolithic and microservice editions over time, while leaving each entrypoint script focused purely on its backend execution path.
* **Redeploy the FastAPI backend and switch to async requests** (reading `MATERNAL_HEALTH_RISK_BASE_URL` from an environment variable) so `Use_API/` can run live side by side with `Not_API/`. Switching the client from blocking `requests.post()` calls to an asynchronous HTTP client would also allow `/predict` and `/explain` to execute concurrently where appropriate, lowering end-to-end wait time and making real latency benchmarking practical.
* **Add batch CSV upload and downloadable triage reports** so researchers can upload entire tables of clinical records, validate all six vital-sign columns automatically, and export predictions alongside class probabilities and risk flags. Supporting bulk evaluation would make it far easier to inspect error patterns across risk tiers and compare distributions across multiple patient profiles without submitting forms one by one.
* **Benchmark LIME against SHAP** on identical test patients to verify whether both explainability frameworks agree on the dominant physiological risk drivers, particularly around borderline **Mid Risk** cases. Because LIME relies on randomized local perturbations that can shift slightly across runs, comparing those attributions against TreeSHAP values for CatBoost would provide stronger confidence in the consistency of every explanation.
* **Add automated smoke tests in CI** verifying artifact loading, prediction flattening, probability sums, `gr.Error` routing, and escaped LIME iframe generation after future dependency updates. Even a compact test suite running against a handful of fixed patient profiles would catch unpickling regressions, broken HTML escaping, or mismatched probability formats before changes reach a live Hugging Face Space.

---

## ✅ Conclusion

**Maternal Health Risk Predictor (Gradio Edition)** brings together a tuned 3-class CatBoost pipeline, original-unit LIME explainability rendered safely inside a dark-mode sandboxed iframe, and a side-by-side comparison of monolithic versus FastAPI microservice serving in Gradio. Keeping portable local artifacts, pinned dependencies, and honest disclosures around the inactive legacy backend and **Mid Risk** overlap makes the project easy to launch, straightforward to inspect, and clear about the boundary between an educational showcase and a production clinical tool.

---

## 📄 License

This project is licensed under the **MIT License**, which allows you to use, copy, modify, and share the code as long as the copyright notice and the license text are kept with it. The software is provided without any warranty. See the [LICENSE](LICENSE) file for the full terms, which are the authoritative version. The license covers the code in this repository and does not turn the model's outputs into medical advice or confer separate rights over external datasets.

---
**Author:** [Silvio Christian, Joe](https://github.com/viochris)

*"Bridging the gap between machine learning performance, clinical interpretability, and robust deployment architectures."*
