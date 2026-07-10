AICTE IBM SkillsBuild INTERNSHIP PROJECT
# Materials-Informatics-AI-Portal
## High-Temperature Hot Strip Rolling Process Parameter Optimization & Roll-Bending Force Prediction

An AI-powered Materials Informatics web platform built to optimize high-temperature hot strip rolling processes in modern steel manufacturing. This project utilizes an advanced **AutoAI ARIMA-based Time-Series Forecasting pipeline** hosted on **IBM watsonx.ai Runtime** to predict the dynamic hydraulic roll-bending force required to counteract work-roll deflection, preventing strip crown and flatness defects in real-time.

---

## 📌 Problem Statement

During continuous hot strip rolling ($850^\circ\text{C}$ to $1200^\circ\text{C}$), massive mechanical separating forces cause industrial work rolls to bend elastically. Without real-time hydraulic compensation, this deflection produces structural shape variations—such as a **strip crown defect** (thicker center, thinner edges)—and microstructural failure due to suppressed **Dynamic Recrystallization (DRX)**.

This portal bridges data science and metallurgy by instantly predicting the necessary **`bending_force`** over consecutive rolling intervals, protecting equipment health and eliminating physical tonnage scrap.

---

## 🧪 Metallurgical & Physics Core Principles

* **Constitutive Flow Stress Modeling:** Governed by the Arrhenius hyperbolic sine relationship, evaluating material resistance as a dynamic function of processing temperature ($T$) and strain rate ($\dot{\varepsilon}$):

$$\dot{\varepsilon} = A \left[ \sinh(\alpha \sigma) \right]^n \exp\left(-\frac{Q}{R T}\right)$$

* **Dynamic Recrystallization (DRX):** Tracks whether the combination of entry temperature and dynamic strain rate permits grain refinement (yielding ductile, high-toughness equiaxed austenite grains) or causes extreme work-hardening.
* **Roll Bending Mechanics:** Counterbalances structural roll separating forces on the roll necks using predictive calculations to ensure flat geometric profiling.

---

* **AI Infrastructure:** IBM Cloud, watsonx.ai Studio, watsonx.ai Runtime API.
* **Core SDK:** `ibm-watsonx-ai` / `ibm-watson-machine-learning` SDK.
* **Backend Framework:** Python Flask web server.
* **Frontend Web UI:** Clean engineering grid utilizing Tailwind CSS with responsive layout animations.
* **Unit Testing:** Pytest suite with mock tracking for offline API route simulation.

---

## 📁 Repository Structure

* `app.py` (Main Flask web application and WML API connection)
* `templates/index.html` (Clean Tailwind CSS-driven process parameter input UI)
* `templates/result.html` (AI Prediction display and Metallurgical Insights Engine UI)
* `.env.example` (Template environment file for configuration mapping)
* `.gitignore` (Security file targeting local credentials)
* `requirements.txt` (Dependency file containing exact framework versions)
* `test_app.py` (Automated offline Pytest routing suite)

---

## 📊 Data Schema Specification

The forecasting pipeline processes a continuous 9-feature schema to track the historical context and map subsequent mill settings:

* **`deformation_resistance`** | Range: 50.0 - 250.0 | Default: 120.0 MPa
* **`entry_temperature`** | Range: 850.0 - 1200.0 | Default: 1050.0 $^\circ\text{C}$
* **`exit_temperature`** | Range: 800.0 - 1050.0 | Default: 920.0 $^\circ\text{C}$
* **`friction_coefficient`** | Range: 0.1 - 0.5 | Default: 0.3 $\mu$
* **`reduction_ratio`** | Range: 10.0 - 50.0 | Default: 30.0 $\%$
* **`roll_diameter`** | Range: 400.0 - 800.0 | Default: 600.0 mm
* **`rolling_speed`** | Range: 1.0 - 10.0 | Default: 4.5 m/s
* **`strain_rate`** | Range: 1.0 - 100.0 | Default: 15.0 $\text{s}^{-1}$
* **`strip_thickness`** | Range: 5.0 - 100.0 | Default: 25.0 mm

**Target Variable Output:** `bending_force` (Units: kN)

---

## 🚀 Local Installation & Setup Instructions

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/materials-informatics-portal.git
cd materials-informatics-portal

```

### 2. Configure the Environment Variables

Copy the template configuration file to create your active `.env` profile:

```bash
cp .env.example .env

```

Open the `.env` file and input your specific IBM credentials (do not enclose variables in quotation marks):

* `IBM_API_KEY` = your_ibm_cloud_platform_api_key
* `WML_URL` = [https://us-south.ml.cloud.ibm.com](https://www.google.com/search?q=https://us-south.ml.cloud.ibm.com)
* `PROJECT_ID` = your_watson_studio_project_id
* `DEPLOYMENT_ID` = your_online_model_deployment_id
* `FLASK_SECRET_KEY` = steel_rolling_secret_2026

### 3. Install Locked Dependencies

```bash
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt

```

### 4. Run the Application

Launch the local web server:

```bash
python app.py

```

Open your browser and navigate to `[http://127.0.0.1:5000](http://127.0.0.1:5000)` to interact with the dashboard.

---

## 🔬 Validation & Test Runs

* **Balanced Baseline Test:** Submit blank forms to execute with the standard metallurgical defaults. The system registers a balanced operational load around **117.9 kN** under an **Optimal** structural status with **DRX Active**.
* **High-Load Mill Malfunction Test:** Increase parameters to maximum bounds (e.g., 250 MPa resistance, 50% reduction). The model will forecast an elevated structural force load (**205.1 kN**), prompting the **Metallurgical Insights Engine** to trigger targeted process modification recommendations.

---

*Developed as part of the IBM SkillsBuild AICTE Internship Capstone Project.*
