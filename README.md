# GlassBox Clinical ML — Type-2 Diabetes Risk & Black-Box X-Ray

An interactive Machine Learning studio built on the **Kaggle Pima Indians Diabetes Dataset** (`768` clinical patient records), featuring a tactile **Black Box ↔ See Inside Black Box** toggle and pop-out X-Ray Inspector Window.

## Clinical & ML Innovations
1. **Leak-Free Physiological Data Cleaning & Feature Engineering**:
   - Treats medically impossible `0`s (`Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`) as missing and imputes them using **training-split medians only**.
   - Engineers two domain biomarkers: **HOMA-IR Insulin Resistance Proxy** `(Glucose × Insulin) / 405` and **Glycemic-BMI Metabolic Load** `(Glucose × BMI) / 1000`.
2. **Three Glass-Box ML Models**:
   - **Neural Network (`GlassBoxMLP`)**: Pure NumPy MLP with Adam optimizer, epoch-by-epoch snapshots, interactive neuron math inspector (`z = Σ w·a + b`, activations), and backprop input saliency (`∂P/∂x_k`).
   - **Decision Tree (`GlassBoxDecisionTree`)**: CART tree with Gini impurity, raw-unit split rules, and glowing root-to-leaf path tracing.
   - **Logistic Regression (`GlassBoxLogistic`)**: Gradient-descent linear model with exact log-odds terms (`w_i · z_i`) and interactive Sigmoid curve.
3. **Actionable Counterfactual Clinical Recourse**:
   - Computes minimal changes to **modifiable biomarkers** (`Glucose`, `BMI`, `BloodPressure`, `Insulin`) holding `Age`, `Pregnancies`, and `DiabetesPedigreeFunction` fixed, with one-click **Apply Target**.
4. **Nearest Historical Kaggle Patients (Clinical Twins)**:
   - Retrieves the 3 most similar real patients in standardized biomarker space along with their ground-truth Kaggle diagnosis.
5. **Interactive Clinical Threshold `τ` Calibration**:
   - Switch between **Screening (`τ = 0.30`)**, **Balanced (`τ = 0.50`)**, and **Confirmation (`τ = 0.70`)** modes and watch Sensitivity, Specificity, Confusion Matrix, and ROC operating point update live.
6. **Exact Game-Theoretic Shapley Attribution**:
   - Exact coalition Shapley values across all `2^10 = 1,024` biomarker subsets.

## Quick Start
```bash
PYTHONPATH=. .venv/bin/uvicorn backend.app:app --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000` in your browser.

## Presentation Study Guide
See [PRESENTATION_MASTER_GUIDE.md](file:///home/bell_classified/ProjectX1/PRESENTATION_MASTER_GUIDE.md) for a complete, line-by-line walkthrough of every concept, equation, and source file.

## Run Tests
```bash
PYTHONPATH=. .venv/bin/pytest -v tests
```
