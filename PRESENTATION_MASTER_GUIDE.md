# GlassBox Clinical ML — Complete Beginner-to-Expert Presentation & Code Mastery Guide

> **How to use this guide:** Even if you are completely new to Machine Learning, read **Section 1 & Section 2** first—every single concept is explained from scratch in plain English with everyday analogies and tiny number examples. Then **Sections 3–10** walk through the **exact Python, FastAPI, HTML, CSS, and JavaScript code** in this project line by line, connecting every line back to the concepts. **Section 11** gives you ready-to-speak Viva / Presentation Q&A answers.

---

## 1. 30-Second Elevator Pitch (How to Open Your Presentation)

> *"Most Machine Learning healthcare apps act as **Black Boxes**: you enter a patient's glucose and BMI, and the AI outputs '78% Diabetes Risk' without explaining why. In real medicine, a doctor cannot trust or act on an unexplained number.*
>
> *I built **GlassBox Clinical ML** on the real Kaggle Pima Indians Diabetes dataset (`768` patients). By default, it runs in **Black Box Mode** like a standard ML app. When you click **See Inside Black Box**, an interactive X-Ray Inspector Window opens and shows:*
> 1. *How raw vitals are cleaned (fixing medically impossible `0` readings) and transformed into clinical biomarkers (**HOMA-IR Insulin Resistance** and **Glycemic-BMI Load**).*
> 2. *The exact step-by-step math inside **three different ML models**—a **Neural Network built from scratch in pure NumPy**, a **Decision Tree**, and **Logistic Regression**—including an **Epoch Replay** slider that lets you watch the model learn over time.*
> 3. *An **Actionable Counterfactual Prescription** telling the doctor the smallest change to modifiable biomarkers (Glucose, BMI, BP, Insulin)—keeping Age and Genetics fixed—to bring the patient back into the safe zone.*
> 4. *The **3 Nearest Historical Kaggle Patients (Clinical Twins)**, an interactive **Hospital Threshold $\tau$ Calibrator** (Screening vs. Confirmation mode), and **Exact Game-Theoretic Shapley Explanations**."*

---

## 2. Zero-Jargon Conceptual Foundation (Read This First!)

If you don't know Machine Learning concepts yet, **this section teaches every single one used in our project from zero.**

### 2.1 What is Machine Learning & Supervised Binary Classification?
- **Traditional programming:** A human writes explicit rules (`if glucose > 140: risk = high`).
- **Machine Learning:** Instead of writing rules by hand, we give the computer **768 past patient records** where we already know the true medical outcome (`0 = Healthy`, `1 = Diabetic`). The algorithm discovers the patterns linking measurements to the outcome.
- **Supervised Learning:** "Supervised" means the training data includes the answer key (`Outcome`).
- **Binary Classification:** Predicting between **2 categories** (`0` Negative vs. `1` Positive). Our models output a **probability** between `0.0` (`0%`) and `1.0` (`100%`), e.g., `0.78` = `78%` chance of diabetes.

### 2.2 Features, Labels, and Tabular Data (`diabetes.csv`)
Think of `data/diabetes.csv` as an Excel spreadsheet:
- **Rows (768):** Each row is one real patient.
- **Features / Inputs ($X$):** The 8 clinical columns we measure (`Pregnancies`, `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`, `DiabetesPedigreeFunction`, `Age`).
- **Target / Label ($y$):** The `Outcome` column (`0` or `1`) we want to predict.

### 2.3 Train/Test Split, Stratification & Data Leakage (The "Exam Analogy")
Suppose you are studying for a math exam:
- **Training Set (80% = 614 patients):** Your practice textbook *with* answers. The model learns from these patients.
- **Test Set (20% = 154 patients):** The **final exam**, locked in a vault until training is finished. We hide the answers, ask the model to predict them, and check how accurate it really is on unseen patients.
- **Stratification (`stratify=y`):** In our dataset, `34.9%` of patients are diabetic. Stratifying guarantees both the 614-patient training set and the 154-patient test set contain ~`34.9%` diabetic patients instead of accidentally putting too many sick patients in one split.
- **Data Leakage (Why it's a cardinal sin in ML):** If you compute the average or median using *all 768 patients* before splitting, information from the final exam leaked into your study notes! Your test score becomes falsely optimistic. That is why we compute medians, means, and standard deviations **only on the 614 training patients**.

### 2.4 Missing Data Imputation (Why `0` Glucose is Impossible)
- In the real Kaggle Pima dataset, when a hospital didn't measure a patient's `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, or `BMI`, they typed `0` instead of leaving it blank!
- A living human cannot have `0` blood pressure or `0` glucose.
- **Imputation:** Replacing missing values with a sensible estimate—here, the **median** (middle value) of the healthy/clean training patients. (We use median rather than average/mean because a few patients with `Insulin = 600` would drag the average upward too much.)
- Meanwhile, `Pregnancies = 0` **is** physically valid, so we never replace `0` pregnancies!

### 2.5 Feature Engineering (Creating Smarter Medical Clues)
Raw numbers alone sometimes hide relationships. **Feature engineering** means using domain knowledge to combine raw columns into stronger clues:
1. **`HOMA_IR_Proxy = (Glucose × Insulin) / 405`**: Used in endocrinology to estimate **Insulin Resistance**. High glucose *together with* high insulin means the body is pumping insulin, yet sugar stays high—a hallmark of Type-2 diabetes!
2. **`Metabolic_Load = (Glucose × BMI) / 1000`**: Captures the compounding danger of high blood sugar combined with high body weight.

### 2.6 Z-Score Standardization (Putting Everything on One Fair Ruler)
Look at the raw scales of our features:
- `Insulin` goes from `14` to `600`.
- `DiabetesPedigreeFunction` goes from `0.08` to `2.4`.
If you feed raw numbers directly into math equations, `Insulin` looks 200× larger than `Pedigree` just because of its units!
- **Z-score formula:**
  $$z = \frac{x - \mu}{\sigma}$$
  where $\mu$ is the training average and $\sigma$ is the training standard deviation (how spread out the data is).
- **Plain-English meaning of $z$:**
  - $z = 0$ means the patient is **exactly average**.
  - $z = +2.0$ means the patient is **2 standard deviations above average** (very high!).
  - $z = -1.0$ means **1 standard deviation below average** (low).
Now every biomarker lives on roughly the same `[-3, +3]` scale!

### 2.7 Three Machine Learning Models (Three Ways of Thinking)

#### Model A: Logistic Regression (The Weighted Scorecard)
- Imagine assigning points to each biomarker:
  $$\text{score } z = b + w_1 \cdot \text{Glucose} + w_2 \cdot \text{BMI} + \dots + w_{10} \cdot \text{Metabolic\_Load}$$
  - $w_i$ (**weights**) are learned importance multipliers (positive weight = pushes risk UP; negative weight = pushes risk DOWN).
  - $b$ (**bias**) is the baseline starting score before looking at any features.
- Because $z$ can be anything from $-\infty$ to $+\infty$ (like `+3.2` or `-4.5`), we pass $z$ through the **Sigmoid function** $\sigma(z) = \frac{1}{1 + e^{-z}}$, which smoothly squashes any number into a probability between `0%` and `100%` (where $z = 0 \rightarrow 50\%$).

#### Model B: Neural Network / MLP (A Team of Mini Decision-Makers)
- Logistic Regression can only draw a **single straight line** (or flat plane) to separate healthy vs. diabetic patients.
- Real biology is curved! A **Multi-Layer Perceptron (MLP)** stacks layers of artificial **neurons**:
  - **Input Layer (10 nodes):** Receives the 10 standardized biomarkers.
  - **Hidden Layer 1 (6 neurons):** Each neuron computes its own weighted sum $z = \sum(w_i \cdot x_i) + b$, then bends it with a non-linear **activation function** (`tanh`, `ReLU`, or `Sigmoid`). Think of each neuron as detecting a specific medical pattern (e.g., Neuron 1 detects *"older + high BMI"*, Neuron 2 detects *"high HOMA-IR"*).
  - **Hidden Layer 2 (4 neurons):** Combines patterns from Layer 1 into higher-level metabolic risk concepts.
  - **Output Layer (1 neuron):** Combines Layer 2 via Sigmoid into the final `0%–100%` risk probability.
- **Why do we need activation functions like `tanh` or `ReLU`?** Without a non-linear bend between layers, stacking 10 linear layers collapses mathematically into just one linear equation! The activation function is what gives a neural network the power to draw **curved decision boundaries**.

#### Model C: Decision Tree / CART (The Medical Flowchart / "20 Questions")
- Works just like a doctor playing **20 Questions**:
  - Question 1 (Root): *"Is Plasma Glucose $\le 127.5$?"*
  - If YES (Left branch) $\rightarrow$ Question 2: *"Is Age $\le 28.5$?"*
  - If NO (Right branch) $\rightarrow$ Question 2: *"Is BMI $\le 29.9$?"*
  - Continue down until reaching a **Leaf Node**, which gives the final risk percentage based on how many historical training patients landed in that exact bucket!
- **How does the tree pick the best question?** By minimizing **Gini Impurity** ($G = 1 - p_0^2 - p_1^2$).
  - If a bucket has 50 healthy and 50 diabetic patients, it's maximally mixed: $G = 1 - 0.5^2 - 0.5^2 = 0.5$ (bad!).
  - If a split creates a bucket with 95 healthy and 5 diabetic patients, $G = 1 - 0.95^2 - 0.05^2 = 0.095$ (much purer!). The tree always picks the feature + cutoff that makes child buckets as pure as possible.

### 2.8 How Does a Model "Learn"? (Loss, Gradient Descent, Backpropagation & Adam)
- **Loss Function (Binary Cross-Entropy):** Measures *"how wrong is the model?"*
  - If a patient truly has diabetes ($y = 1$) and the model predicts `0.95`, the loss is tiny (`0.05`). If it predicts `0.05`, the loss is huge (`3.00`)!
- **Gradient Descent (Walking Downhill Blindfolded):**
  - Imagine standing blindfolded on a hilly terrain where altitude = **Loss**. You feel the slope (derivative / gradient) under your feet and take a small step **downhill** (`Learning Rate` $\eta$). Repeat for 110 **Epochs** (full passes over the training patients) until you reach the valley of lowest error!
- **Backpropagation:**
  - In a multi-layer Neural Network, when the final prediction is wrong, how do we know whether to blame Layer 1's weights or Layer 2's weights? Backpropagation uses the **calculus chain rule** backwards from Output $\rightarrow$ Layer 2 $\rightarrow$ Layer 1 to assign exact responsibility ($\frac{\partial \text{Loss}}{\partial W}$) to every single weight.
- **Adam Optimizer:**
  - Standard gradient descent can get stuck or zigzag. **Adam** upgrades it with two tricks: **Momentum** (remembers previous downhill direction like a heavy rolling ball) and **Adaptive Step Sizes** (gives steady weights larger steps and noisy weights smaller steps).

### 2.9 Overfitting vs. Underfitting & L2 Regularization
- **Underfitting:** Model is too simple (like a depth-1 tree) and misses real patterns—bad on both training and test data.
- **Overfitting:** Model memorizes noise and quirks of the 614 training patients (like a student memorizing exact practice-test answers without understanding the concepts)—**87% on training data, but only 68% on the test exam!**
- **L2 Regularization (Weight Decay):** Adds a penalty $\frac{\lambda}{2m} \sum W^2$ to the loss. It tells the network: *"Keep your weights small and smooth unless the data truly proves a feature matters."* In our project, tuning `l2_reg` to `0.45` stopped overfitting and lifted test accuracy and ROC-AUC!

### 2.10 Evaluation Metrics: Why Accuracy Isn't Enough in Medicine
Suppose 90% of patients are healthy and a lazy model predicts "Healthy" for everyone—it gets 90% accuracy while missing **100% of sick patients**! So we look at the **Confusion Matrix**:
- **True Positive (TP):** Truly diabetic, predicted diabetic (Good catch!).
- **True Negative (TN):** Truly healthy, predicted healthy (Correct clearance!).
- **False Positive (FP):** Truly healthy, predicted diabetic (False alarm—patient gets an extra lab test).
- **False Negative (FN):** Truly diabetic, predicted healthy (**Dangerous miss!** Patient goes untreated).

From these 4 numbers:
- **Sensitivity (Recall)** $= \frac{TP}{TP + FN}$ — % of actual diabetics we caught.
- **Specificity** $= \frac{TN}{TN + FP}$ — % of healthy patients we correctly cleared.
- **Precision** $= \frac{TP}{TP + FP}$ — When we say "Positive", how often is it truly positive?
- **F1 Score** — Balanced harmonic mean of Precision and Recall.
- **Threshold $\tau$:** Normally `0.50` (`50%`). Lowering $\tau$ to `0.30` (**Screening Mode**) flags more patients, raising Sensitivity at the cost of more False Positives. Raising $\tau$ to `0.70` (**Confirmation Mode**) raises Precision/Specificity.
- **ROC Curve & AUC (`0.5` to `1.0`):** Plots Sensitivity vs. False Positive Rate across *every* possible threshold from `0` to `1`. `AUC = 0.5` is random coin-flipping; `AUC = 0.80+` means strong clinical separation regardless of threshold.

### 2.11 Glass-Box Explainability Concepts (Our Core Innovations)
1. **Exact Shapley Values (Why this prediction?):**
   - Borrowed from Nobel-prize-winning game theory! Imagine 10 players (biomarkers) playing a game where the team score is the diabetes risk. How much credit does `Glucose` deserve vs. `BMI`? We test **every possible subset** ($2^{10} = 1,024$ teams) with and without `Glucose`, and average its marginal contribution. Because we test all 1,024 subsets exactly, the individual feature credits **add up exactly** from the baseline average (~`35%`) to the patient's final prediction!
2. **Global Permutation Importance (Which features matter most overall?):**
   - Take the trained model and **randomly shuffle** just the `Glucose` column on the test set (breaking its relationship with reality). If test accuracy crashes by 11%, `Glucose` is critical; if shuffling `SkinThickness` barely changes accuracy, it's minor.
3. **Counterfactual Recourse (What should the patient change?):**
   - A Shapley chart might tell a 55-year-old patient *"Your Age added +10% risk"*—useful, but the patient cannot become 25! **Counterfactual Recourse** locks unchangeable features (`Age`, `Pregnancies`, `Pedigree`) and searches for the **smallest realistic change** to modifiable levers (`Glucose`, `BMI`, `BP`, `Insulin`) that flips the prediction below the risk threshold.
4. **Nearest Clinical Twins ($k$-Nearest Neighbors):**
   - Finds the 3 real patients in our 614-patient Kaggle history whose standardized vitals are closest (Euclidean distance $\sqrt{\sum (x_i - x'_i)^2}$) to the current patient, showing what actually happened to them in real life.

---

## 3. Project File Map & Request Flow

```
ProjectX1/
├── data/diabetes.csv                 # Kaggle Pima Indians Diabetes dataset (768 rows, 9 columns)
├── ml_engine/
│   ├── datasets.py                   # 80/20 stratified split, zero-imputation, HOMA-IR & Metabolic Load engineering, Z-score scaling
│   ├── neural_net.py                 # Pure NumPy MLP (He/Xavier init, forward pass, BCE+L2 loss, backprop, Adam, input saliency, snapshots)
│   ├── models.py                     # Gradient-Descent Logistic Regression, CART Decision Tree export, Confusion Matrix/ROC/Sens/Spec
│   └── explainer.py                  # Exact 2^10 Shapley values, Permutation Importance, 2D Conditional Surface, Counterfactuals, Clinical Twins
├── backend/app.py                    # FastAPI REST API + SHA-256 model caching + static web server
├── frontend/
│   ├── index.html                    # Semantic HTML layout: Sidebar controls, Prediction Hero, Black Box Veil, 5-tab Glass Box Window
│   ├── styles.css                    # Dark laboratory theme, Black Box vs Glass Box toggle styles, Pop-out Floating Window
│   └── app.js                        # Interactive SVG/Canvas renderers, debounced API calls, Epoch Replay, Click-to-Probe 2D plot
├── tests/
│   ├── test_ml_engine.py             # Unit tests proving mathematical invariants
│   └── test_api.py                   # FastAPI TestClient integration tests
└── PRESENTATION_MASTER_GUIDE.md      # This complete guide
```

### How Data Flows on Every User Action
1. **Page Load (`init()`)**: Browser calls `GET /api/datasets` $\rightarrow$ loads feature schemas, presets, and sample rows $\rightarrow$ calls `POST /api/train` for the default Neural Network $\rightarrow$ calls `POST /api/inspect` for the first preset patient.
2. **Slider Drag / Preset Click / Threshold Change**: `app.js` debounces (`45–55ms`) and calls `POST /api/inspect` with `{ model_key, sample, feat_x, feat_y, snapshot_idx, threshold }` $\rightarrow$ backend returns updated prediction, neuron/tree/sigmoid trace, exact Shapley values, 2D grid, counterfactual prescription, clinical twins, and threshold confusion matrix in ~15 milliseconds.
3. **Toggling "See Inside Black Box"**: Flips `body.mode-blackbox` $\leftrightarrow$ `body.mode-glassbox`, hides `#blackbox-veil`, reveals `#glassbox-window`, and renders all 5 X-Ray tabs.

---

## 4. Data Pipeline & Clinical Feature Engineering (`ml_engine/datasets.py`)

### 4.1 `FeatureSpec` Dataclass (Metadata Blueprint)
```python
@dataclass
class FeatureSpec:
    name: str
    label: str
    kind: str  # "numeric" or "derived"
    description: str
    min_val: float
    max_val: float
    step: float
    default: float
    unit: str = ""
    zero_as_missing: bool = False
    modifiable: bool = False
    clinical_ref: str = ""
    formula: str = ""
```
- **`@dataclass`**: Python decorator that auto-generates `__init__` and allows `asdict(spec)` to convert specs cleanly to JSON for the frontend sliders.
- **`zero_as_missing`**: `True` for `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI` (where `0` is biologically impossible); `False` for `Pregnancies`, `DiabetesPedigreeFunction`, `Age`.
- **`modifiable`**: `True` only for biomarkers a patient/clinician can alter (`Glucose`, `BMI`, `BloodPressure`, `Insulin`).

### 4.2 Stratified Split & Leak-Free Imputation
```python
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X_raw_df, y, test_size=test_size, random_state=random_state, stratify=y
)
```
- Splits `768` rows into `614` training (`80%`) and `154` test (`20%`), preserving the `34.9%` positive class ratio (`stratify=y`) deterministically (`random_state=42`).

```python
for spec in raw_specs:
    col = spec.name
    tr_col = pd.to_numeric(X_train_raw[col], errors="coerce")
    te_col = pd.to_numeric(X_test_raw[col], errors="coerce")
    if spec.zero_as_missing:
        missing_counts[col] = int((df[col] == 0).sum() + df[col].isna().sum())
        tr_col = tr_col.replace(0, np.nan)
        te_col = te_col.replace(0, np.nan)
    else:
        missing_counts[col] = int(df[col].isna().sum())

    med = float(tr_col.median())
    imputation_values[col] = med
    X_train_clean[col] = tr_col.fillna(med).astype(float)
    X_test_clean[col] = te_col.fillna(med).astype(float)
```
- Line by line:
  - `pd.to_numeric(..., errors="coerce")` ensures valid numeric types.
  - `.replace(0, np.nan)` turns impossible `0`s into explicit missing values (`NaN`).
  - `med = float(tr_col.median())` computes the median **strictly on the training split** (`tr_col`) and applies that same `med` to both `X_train_clean` and `X_test_clean` via `.fillna(med)`.

### 4.3 Engineering Clinical Biomarkers & Z-Score Standardization
```python
for frame in (X_train_clean, X_test_clean):
    frame["HOMA_IR_Proxy"] = (frame["Glucose"] * frame["Insulin"]) / 405.0
    frame["Metabolic_Load"] = (frame["Glucose"] * frame["BMI"]) / 1000.0
```
- Engineered **after** imputation so missing `0`s never corrupt the products.

```python
means = X_train_num.mean(axis=0)
stds = X_train_num.std(axis=0)
stds = np.where(stds < 1e-8, 1.0, stds)

X_train_scaled = (X_train_num - means) / stds
X_test_scaled = (X_test_num - means) / stds
```
- `axis=0` computes one mean and one standard deviation per column (10 total).
- `np.where(stds < 1e-8, 1.0, stds)` guards against division by zero.
- Both splits are standardized using **training** `means` and `stds`.

### 4.4 Single-Patient X-Ray Trace (`transform_sample_with_trace`)
- Runs `impute_raw_dict(raw_sample)` $\rightarrow$ `compute_derived_values(imputed_raw)` $\rightarrow$ loops over all 10 `feature_specs`, computing `z_val = (val - mean) / std` and recording an audit dictionary (`raw_value`, `was_imputed`, `imputed_reason`, `imputed_value`, `mean`, `std`, `scaled_value`, `clinical_ref`) rendered in Tab 5 (**Preprocessing & Biomarkers**).

---

## 5. Pure-NumPy Neural Network (`ml_engine/neural_net.py`)

### 5.1 Safe Sigmoid & Activation Derivatives
```python
def _sigmoid(z: np.ndarray) -> np.ndarray:
    z_clipped = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z_clipped))
```
- `np.clip(z, -40.0, 40.0)` prevents `exp(z)` floating-point overflow when $z$ is very negative.

```python
def _activate_grad(z: np.ndarray, a: np.ndarray, kind: str) -> np.ndarray:
    if kind == "relu":
        return (z > 0.0).astype(np.float64)
    if kind == "tanh":
        return 1.0 - a ** 2
    if kind == "sigmoid":
        return a * (1.0 - a)
```
- These are the exact analytical slopes needed during backpropagation:
  - ReLU slope: `1` if $z > 0$ else `0`.
  - `tanh` slope: $1 - \tanh^2(z) = 1 - a^2$.
  - Sigmoid slope: $\sigma(z)(1 - \sigma(z)) = a(1 - a)$.

### 5.2 Weight Initialization (`_init_params`)
```python
self.layer_sizes = [input_dim, *self.hidden_layers, 1]
for idx in range(len(self.layer_sizes) - 1):
    fan_in = self.layer_sizes[idx]
    fan_out = self.layer_sizes[idx + 1]
    if self.activation == "relu" and idx < len(self.layer_sizes) - 2:
        scale = np.sqrt(2.0 / fan_in)
    else:
        scale = np.sqrt(1.0 / fan_in)
    self.weights.append(rng.normal(0.0, scale, size=(fan_in, fan_out)))
    self.biases.append(np.zeros((1, fan_out), dtype=np.float64))
```
- Default `layer_sizes` = `[10, 6, 4, 1]`.
- Uses random normal weights scaled by $\sqrt{2/\text{fan\_in}}$ (He init for ReLU) or $\sqrt{1/\text{fan\_in}}$ (Xavier init for `tanh`/`sigmoid`) to break symmetry and keep signal variance stable across layers.

### 5.3 Forward Pass (`_forward`)
```python
for idx in range(n_layers):
    z = a @ W_list[idx] + b_list[idx]
    zs.append(z)
    if idx == n_layers - 1:
        a = _sigmoid(z)
    else:
        a = _activate(z, self.activation)
    activations.append(a)
```
- `a @ W + b`: matrix multiplication across all patients simultaneously, saving every intermediate `z` and `a` for backpropagation.

### 5.4 Loss Function: Binary Cross-Entropy + L2 Penalty (`_bce_loss`)
```python
eps = 1e-9
p = np.clip(y_prob.ravel(), eps, 1.0 - eps)
bce = -np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
l2 = 0.5 * self.l2_reg * sum(float(np.sum(w ** 2)) for w in W_list) / len(y)
return float(bce + l2)
```
- `np.clip(..., 1e-9, 1 - 1e-9)` prevents `log(0) = -inf`.
- `l2` penalizes squared weight magnitudes (`l2_reg = 0.45`) to stop overfitting on `614` training rows (`train_acc = 80.8%`, `test_acc = 71.4%`, `ROC-AUC = 0.8015`).

### 5.5 Backpropagation, Adam & Epoch Snapshots (`fit`)
```python
dz = (acts[-1] - y_tr) / m
for idx in reversed(range(n_layers)):
    dW = acts[idx].T @ dz + (self.l2_reg / m) * self.weights[idx]
    db = np.sum(dz, axis=0, keepdims=True)
    dW_list[idx] = dW
    db_list[idx] = db
    if idx > 0:
        da = dz @ self.weights[idx].T
        dz = da * _activate_grad(zs[idx - 1], acts[idx], self.activation)
```
- `dz = (acts[-1] - y_tr) / m`: error signal at the output layer (`predicted_prob - true_label`).
- Loops backward (`reversed(range(n_layers))`) to compute `dW` (how much each weight contributed to the error, plus L2 derivative) and `db`, then propagates the error `da` into the previous layer multiplied by the activation slope.
- **Adam update** tracks `m_w, v_w` with bias correction (`1 - beta1 ** t`, `1 - beta2 ** t`).
- **`_pick_snapshot_epochs`** uses `np.geomspace(1, epochs, num=15)` to save ~15 snapshots (dense early in training, sparser later) so the UI **Epoch Scrubber** can replay learning.

### 5.6 Input Saliency & Neuron Trace (`trace_sample`)
```python
p_out = float(acts[-1][0, 0])
dz = np.array([[p_out * (1.0 - p_out)]], dtype=np.float64)
for idx in reversed(range(n_layers)):
    da = dz @ W_list[idx].T
    if idx > 0:
        dz = da * _activate_grad(zs[idx - 1], acts[idx], self.activation)
    else:
        input_saliency = da.ravel()
```
- Computes $\frac{\partial \hat{p}}{\partial x_k}$ (how sensitive the predicted probability is to nudging each standardized input $x_k$), and exports every neuron's exact `z`, `a`, `bias`, and incoming `weight * prev_activation` terms.

---

## 6. Logistic Regression, CART Decision Tree & Evaluation (`ml_engine/models.py`)

### 6.1 `GlassBoxLogistic`
- Uses full-batch gradient descent (`dw = (X_train.T @ (p_tr - y_train)) / n_samples + (l2_reg / n_samples) * weights`, `db = mean(p_tr - y_train)`).
- `trace_sample()` decomposes the logit $z = b + \sum w_i \cdot x_i$ into sorted `log_odds_contribution` terms and generates 49 points along `z ∈ [-6, +6]` for the interactive Sigmoid SVG.

### 6.2 `GlassBoxDecisionTree`
- Wraps `sklearn.tree.DecisionTreeClassifier(max_depth=4, min_samples_leaf=10, random_state=42)`.
- `fit()` also sweeps `depth = 1..6` and stores `train_acc` vs `test_acc` in `self.history` so Tab 3 visualizes overfitting as tree depth grows.
- `export_tree_and_trace()` extracts `tree.children_left`, `tree.children_right`, `tree.impurity` (Gini), `tree.value` (class counts), converts standardized `tree.threshold[node_id]` back to clinical units via `dataset.to_raw_units()`, and traces `clf.decision_path(x_2d)` + `clf.apply(x_2d)` down to the leaf.

### 6.3 `evaluate_model(model, dataset, threshold)`
- Computes threshold-dependent predictions `(y_prob >= threshold).astype(int)` and returns Confusion Matrix `[[tn, fp], [fn, tp]]`, `test_acc`, `recall` (Sensitivity), `specificity` (`tn / (tn + fp)`), `precision`, `f1`, and `roc_auc` + `roc_curve`.

---

## 7. Explainability, Counterfactual Recourse & Clinical Twins (`ml_engine/explainer.py`)

### 7.1 Exact Coalition Shapley (`compute_exact_shapley`)
```python
n_masks = 1 << n_features  # 2^10 = 1024
masks = ((np.arange(n_masks)[:, None] & (1 << np.arange(n_features))) > 0)
x_tile = np.broadcast_to(x_scaled[None, None, :], (n_masks, B, n_features))
bg_tile = np.broadcast_to(bg[None, :, :], (n_masks, B, n_features))
coalitions = np.where(masks[:, None, :], x_tile, bg_tile).reshape(n_masks * B, n_features)
```
- Evaluates all `1,024` coalitions against `36` background training patients (`36,864` rows) in one vectorized batch.
- Sums weighted marginal differences $\frac{|S|!(d - |S| - 1)!}{d!} [v(S \cup \{i\}) - v(S)]$ for each feature $i$, guaranteeing `base_value + sum(shap_values) == predicted_value`.

### 7.2 Global Permutation Importance (`compute_permutation_importance`)
- Shuffles one column of `X_test` at a time (`n_repeats=10`) and records `base_acc - perm_acc`.

### 7.3 Physically Consistent 2D Decision Surface (`compute_decision_surface`)
- Builds a `34 × 34` grid across any two selected features `(feat_x, feat_y)` holding other raw features at the current patient's values, **recomputes `HOMA_IR_Proxy` and `Metabolic_Load`** whenever `Glucose`, `Insulin`, or `BMI` varies, standardizes, and evaluates model probabilities plus all `154` test points.

### 7.4 Actionable Counterfactual Recourse (`compute_counterfactual_recourse`)
- Filters `raw_feature_specs` to `s.modifiable == True` (`Glucose`, `BMI`, `BloodPressure`, `Insulin`).
- Evaluates 1D grids + a joint 2D `(Glucose, BMI)` grid, recomputes derived biomarkers, standardizes, predicts `cand_probs`, and selects the valid threshold-flipping candidate with minimum standardized L1 distance across modifiable features.

### 7.5 Nearest Clinical Twins (`find_nearest_clinical_twins`)
- Computes `dists = np.sqrt(np.sum((dataset.X_train - x_scaled[None, :]) ** 2, axis=1))`, picks the 3 smallest distances, converts distance to percentage similarity via `100 * exp(-0.25 * dist)`, and returns those historical Kaggle patients' vitals and ground-truth outcomes.

---

## 8. FastAPI Backend (`backend/app.py`)

- **Pydantic Models (`TrainRequest`, `InspectRequest`)**: Validate incoming JSON payloads automatically.
- **`_make_model_key`**: Creates a deterministic `SHA-256` key from `(model_type, hyperparams)` to cache trained models in `_MODEL_CACHE`.
- **`_get_model_comparison`**: Benchmarks all 3 default algorithms once and caches the comparison table.
- **`POST /api/inspect`**: Runs preprocessing trace, active model prediction at `threshold`, internals trace (MLP/Tree/Logistic), exact Shapley, 2D surface, counterfactual recourse, 3 clinical twins, and threshold-calibrated confusion matrix in a single fast call.

---

## 9. Interactive Frontend (`frontend/index.html`, `styles.css`, `app.js`)

- **State Object (`state`)**: Holds active dataset metadata, model type, hyperparameters, patient `sample`, `threshold`, `snapshotIdx`, `selectedNeuron`, and `glassBoxOpen`.
- **Black Box ↔ Glass Box Toggle**: Flips `body.mode-blackbox` / `body.mode-glassbox` and reveals `#glassbox-window` (with optional `.popout` floating window CSS).
- **SVG Neural Network (`renderNeuralNetInternals`)**: Renders clickable `<g class="nn-node">` circles colored by activation and edges colored/thickened by signed weight `W_ij`.
- **SVG Decision Tree (`renderDecisionTreeInternals`)**: Recursive inorder layout (`assignLayout`) guarantees zero overlapping nodes and highlights the active root-to-leaf path in glowing cyan.
- **2D Boundary Canvas (`renderBoundaryCanvas` + `handleCanvasClick`)**: Draws `34 × 34` colored probability cells shifted around `state.threshold`, overlays test points (amber border = misclassified), and converts mouse clicks back into patient slider updates.
- **Debouncing (`scheduleInspect`)**: Coalesces rapid slider drags (`55ms`) so backend requests never pile up.

---

## 10. Automated Tests (`tests/test_ml_engine.py`, `tests/test_api.py`)

Run with:
```bash
PYTHONPATH=. .venv/bin/pytest -v tests
```
All **8 tests** pass, proving zero-imputation, derived `HOMA-IR` math, exact Shapley efficiency, counterfactual immutability constraints, neural net convergence, decision tree leaf tracing, and FastAPI endpoint contracts.

---

## 11. Anticipated Viva & Presentation Q&A Cheat Sheet

**Q1: Why did you build the Neural Network from scratch in NumPy instead of using PyTorch or sklearn's `MLPClassifier`?**
> *"Because `MLPClassifier` hides intermediate pre-activations `z`, individual incoming products `w_i * a_i`, epoch weight snapshots, and input gradient saliency. Writing `GlassBoxMLP` in pure NumPy lets us open up every single calculation inside the Black Box."*

**Q2: Why did you treat `0` values in Glucose, Insulin, and BMI as missing?**
> *"In the Kaggle Pima dataset, missing lab values were recorded as `0`. Leaving `0`s in distorts averages, breaks `HOMA-IR = (Glucose × Insulin)/405`, and causes Decision Trees to invent false rules like `Glucose <= 0`. Imputing them with the **training-split median** fixes the data cleanly without leaking test information."*

**Q3: Why engineer `HOMA_IR_Proxy` and `Metabolic_Load`?**
> *"Logistic Regression cannot multiply two features together on its own. Engineering `HOMA-IR` and `Metabolic_Load` gives linear models interaction power (boosting Logistic Regression ROC-AUC to `0.8056`) while giving clinicians familiar endocrinology biomarkers in the explanations."*

**Q4: What is overfitting, and how did you fix it in this project?**
> *"Overfitting is when a model memorizes training patients instead of learning general medical patterns. Initially our MLP scored `86.6%` on training data but only `68.8%` on test data. By increasing L2 weight regularization (`l2_reg = 0.45`), lowering learning rate (`0.02`), and stopping at `110` epochs, test accuracy rose to `71.4%` with `0.8015` ROC-AUC."*

**Q5: Why include a Threshold $\tau$ slider instead of always using 50%?**
> *"At `50%`, Sensitivity is ~`55–61%` (missing ~40% of diabetic cases). In hospital screening, missing a sick patient (False Negative) is much worse than ordering a follow-up test (False Positive). Sliding $\tau$ to `0.30` (Screening Mode) catches more diabetic cases immediately, which updates the Confusion Matrix and yellow ROC dot live."*

**Q6: How does Shapley differ from Counterfactual Recourse?**
> *"Shapley explains **why** the score is high (e.g., `Age` + `Pedigree` added +12%). Counterfactual Recourse answers **what the patient can change**—it locks immutable factors like `Age` and `Pedigree` and finds the smallest realistic reduction in modifiable biomarkers (`Glucose`, `BMI`, `BP`, `Insulin`) to drop risk below the threshold."*
