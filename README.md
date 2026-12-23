# StockPulse AI — Stock Market Direction Prediction Using Machine Learning

> **A dedicated, equity-focused machine learning prototype that transforms historical and real-time OHLCV stock data, multi-timeframe technical indicators, and volumetric signals into clear Up (`1`) / Down (`0`) directional bias predictions.**

---

## Table of Contents

1. [Project Overview & Team](#1-project-overview--team)
2. [Problem Statement & Proposed Solution](#2-problem-statement--proposed-solution)
3. [Main Functions & Core Modules](#3-main-functions--core-modules)
4. [System Architecture, UML & Data Flow](#4-system-architecture-uml--data-flow)
5. [Database Schema (ER Model)](#5-database-schema-er-model)
6. [Technology Stack (Backend & Frontend)](#6-technology-stack-backend--frontend)
7. [Real-Time & Historical Stock Data APIs](#7-real-time--historical-stock-data-apis)
8. [ML & DL Algorithms for Directional Bias Prediction](#8-ml--dl-algorithms-for-directional-bias-prediction)
9. [Detailed Project Structure](#9-detailed-project-structure)
10. [Configuration & Environment Variables](#10-configuration--environment-variables)
11. [Documentation Index](#11-documentation-index)
12. [Disclaimer](#12-disclaimer)

---

## 1. Project Overview & Team

- **Project Title:** StockPulse AI: Stock Market Direction Prediction Using Machine Learning
- **Team Members:** E. Akshay Kumar & B. Sathvik
- **Programme:** BCA VI Semester, Department of Computer Science, Bhavan's Vivekananda College of Science, Humanities and Commerce

StockPulse AI streamlines short-term equity directional analysis by replacing subjective manual chart reading with a transparent, end-to-end machine learning pipeline and an interactive web dashboard.

---

## 2. Problem Statement & Proposed Solution

### Problem Statement
Retail market participants face rapid intraday price fluctuations, noisy momentum shifts, and emotional decision-making (fear/FOMO). Existing workflows—such as manual candlestick chart reading paired with multi-asset platforms like TradingView—have key limitations:
- **Human Guesswork:** Users still manually interpret indicators and decide whether price will rise or fall.
- **Multi-Market Clutter:** Multi-asset platforms mix equities, crypto, forex, and commodities.
- **Explanation vs. Dedicated Prediction:** Copilot tools typically explain historical moves rather than acting as a dedicated Up/Down classification engine.
- **Paywalled Features:** Advanced indicators and AI helpers often require paid tiers.

### Proposed System
StockPulse AI focuses exclusively on equities to provide:
1. **Automated OHLCV Ingestion & Cleaning** from market data APIs and historical datasets.
2. **Multi-Timeframe Feature Engineering** (trend, momentum, and volumetric signals).
3. **Supervised ML / Sequence DL Classification** to predict **Up (`1`)** or **Down (`0`)** directional bias with a calibrated **Confidence Score**.
4. **Transparent Evaluation & Interactive Dashboard** displaying price/volume charts, technical indicators, Accuracy, F1-score, and a Prediction History Log.

---

## 3. Main Functions & Core Modules

Derived from the project abstract (`Abstract Final.pdf`), Use Case Diagram, and Data Flow Diagrams (DFD Levels 0–2), the system is organized into **five core modules**:

### Module 1: Data Ingestion & Preprocessing (`1.0`)
- **Sub-processes:** `1.1 Fetch Historical Stock Data`, `1.2 Clean & Format Price Data`
- **Functions:**
  - Accept user parameters: `ticker_symbol`, `lookback` window, and `forecast_horizon`.
  - Retrieve historical and real-time OHLCV (`Open`, `High`, `Low`, `Close`, `Volume`) timeseries via Market Data APIs (`yfinance`, real-time REST/WebSocket feeds) or local CSV fallbacks.
  - Handle missing values, align chronological timestamps/trading calendars, validate schema integrity, and compute baseline daily returns.
  - Persist cleaned timeseries into **Data Store `D1 | Historical Stock Data`**.

### Module 2: Feature Engineering & Target Labeling (`2.0`)
- **Sub-processes:** `2.1 Compute Technical Indicators`, `2.2 Generate Target Labels (Up/Down)`
- **Functions:**
  - **Trend Indicators:** Simple Moving Averages (**SMA**) and Exponential Moving Averages (**EMA**) across short- and medium-term windows.
  - **Momentum Indicators:** Relative Strength Index (**RSI**) and Moving Average Convergence Divergence (**MACD** line, signal line, histogram).
  - **Volumetric Analysis:** Volume moving averages, volume spikes, price–volume divergences, and rate-of-change metrics.
  - **Target Formulation:** Compute forward directional labels (`Up = 1` if future close exceeds current close over the forecast horizon, else `Down = 0`) without look-ahead leakage.
  - Store feature matrices and target vectors in **Data Store `D2 | Engineered Features`**.

### Module 3: ML / DL Model Training & Inference (`3.0`)
- **Sub-processes:** `3.1 Train & Evaluate Classifier`, `3.2 Generate Direction Inference`
- **Functions:**
  - Fuse price action, multi-timeframe indicators, momentum, and volume features into a unified feature matrix.
  - Split data chronologically (time-ordered train/validation/test or walk-forward splits) to prevent future data leakage.
  - Train and compare supervised ML classifiers and sequence DL models to forecast next-period directional bias.
  - Compute evaluation metrics (**Accuracy**, **F1-score**, Precision, Recall, ROC-AUC) on unseen test windows.
  - Output `predicted_direction` (`Up`/`Down`), `confidence_score`, `accuracy`, and `f1_score` to **Data Store `D3 | Predictions & Metrics`**.

### Module 4: Interactive Dashboard & Visualization (`4.0`)
- **Sub-process:** `4.1 Render Dashboard & Prediction UI`
- **Functions:**
  - Stock ticker selector, lookback period selector, and forecast horizon control.
  - Interactive candlestick/line price charts and volume histograms.
  - Overlay/subplot visualizations for SMA, EMA, RSI, and MACD indicators.
  - At-a-glance **Up / Down** directional bias banner with **Prediction Confidence**.
  - Model evaluation scorecard (**Accuracy**, **F1-score**) and **Prediction History Log**.

### Module 5: System Configuration & Maintenance (`5.0`)
- **Sub-process:** `5.1 Configure System & Parameters`
- **Functions:**
  - Manage Market Data API keys, provider fallback order, and polling/streaming intervals.
  - Tune model hyperparameters, indicator windows, and retraining schedules.
  - Emit system logs, diagnostics, and run automated unit/integration tests.

---

## 4. System Architecture, UML & Data Flow

### Actors & Use Cases (from `USE CASE Diagram.pdf`)
| Actor | Associated Use Cases |
|---|---|
| **End User / Student** | Select Stock Ticker, Lookback & Horizon (`«include»` Fetch & Clean Historical Data), View Price & Volume Charts, View Trend, Momentum & Indicators, Run Up/Down Prediction (`«include»` Fetch & Clean Historical Data, `«include»` Train & Test ML Model, `«extend»` View Prediction Confidence), View Evaluation Metrics, View Prediction History Log |
| **Developer / Maintainer** | Configure Data Sources, Fetch & Clean Historical Data, Train & Test ML Model, View Prediction Confidence, Maintain Codebase & Run Tests |

### End-to-End Data Flow Pipeline (DFD Levels 0–2)

```mermaid
flowchart LR
    User["End User / Student"] -->|"Ticker, Lookback & Horizon"| P1["1.0 Data Ingestion & Preprocessing\n(1.1 Fetch | 1.2 Clean)"]
    API["Market Data API\n(yfinance / Real-Time APIs)"] <-->|"API Request / Raw OHLCV"| P1
    P1 -->|"Clean Stock Data"| D1[("D1: Historical Stock Data")]
    D1 -->|"Historical Prices"| P2["2.0 Feature Engineering\n(2.1 Indicators | 2.2 Labels)"]
    P2 -->|"Features & Labels"| D2[("D2: Engineered Features")]
    D2 -->|"Feature Vectors"| P3["3.0 ML/DL Training & Inference\n(3.1 Train/Eval | 3.2 Inference)"]
    P3 -->|"Predictions & Metrics"| D3[("D3: Predictions & Metrics")]
    D1 -->|"Price & Volume Data"| P4["4.0 Dashboard & Visualization"]
    D2 -->|"Technical Indicators"| P4
    D3 -->|"Predictions & Accuracy"| P4
    P4 -->|"Charts, Signals & Metrics"| User
    Dev["Developer / Maintainer"] <-->|"Config, API Keys / Logs & Tests"| P5["5.0 System Config & Maintenance"]
```

---

## 5. Database Schema (ER Model)

Derived from `ER Diagram.pdf`, StockPulse AI models three core entities with `1:N` relationships:

```mermaid
erDiagram
    STOCK ||--o{ HISTORICAL_DATA : HAS
    STOCK ||--o{ PREDICTION : PREDICTED_FOR

    STOCK {
        int stock_id PK
        string ticker_symbol
        string company_name
        string exchange
    }

    HISTORICAL_DATA {
        int data_id PK
        int stock_id FK
        date trade_date
        float open_price
        float high_price
        float low_price
        float close_price
        bigint volume
        float sma
        float ema
        float rsi
        float macd
    }

    PREDICTION {
        int prediction_id PK
        int stock_id FK
        string forecast_horizon
        string predicted_direction
        float confidence_score
        float accuracy
        float f1_score
        datetime predicted_at
    }
```

---

## 6. Technology Stack (Backend & Frontend)

### Core Stack (Specified in Project Documentation)
| Layer | Technologies | Purpose |
|---|---|---|
| **Language** | Python 3.10+ | Core language across ingestion, feature engineering, modeling, and UI |
| **Data Processing** | `pandas`, `numpy` | Chronological alignment, OHLCV cleaning, returns, and feature matrix construction |
| **Technical Analysis** | `pandas-ta` / `ta` / custom `numpy`/`pandas` | Computation of SMA, EMA, RSI, MACD, and volumetric divergence metrics |
| **Machine Learning** | `scikit-learn` | Supervised directional classifiers, preprocessing scalers, `TimeSeriesSplit`, Accuracy & F1 evaluation |
| **Market Data (Baseline)** | `yfinance`, CSV datasets | Historical & near-real-time OHLCV extraction |
| **Frontend / Dashboard** | **Streamlit** (or **Flask**) | Interactive web application for ticker selection, live predictions, and evaluation metrics |
| **Data Visualization** | **Plotly**, **Matplotlib** | Interactive candlestick charts, volume bars, technical indicator overlays, and metric charts |

### Extended Production & Real-Time Stack (Recommended for Full Implementation)
| Layer | Technologies | Purpose |
|---|---|---|
| **Backend API Service** | **FastAPI** (or **Flask**) + `uvicorn` | REST endpoints (`/predict`, `/historical`, `/metrics`, `/history`) and async WebSocket relay |
| **Deep Learning** | **PyTorch** or **TensorFlow / Keras** | Sequence models (LSTM, GRU, 1D-CNN+LSTM, Transformer) for temporal bias prediction |
| **Gradient Boosting** | **XGBoost**, **LightGBM** | High-performance tabular classifiers for multi-timeframe technical features |
| **Database & Persistence** | **SQLite** (dev) / **PostgreSQL** (prod) + **SQLAlchemy** | Implements the `STOCK`, `HISTORICAL_DATA`, and `PREDICTION` ER schema |
| **Caching / Streaming** | **Redis** (optional) + `websockets` / `aiohttp` | Low-latency caching of real-time quotes and streaming tick buffers |
| **Testing & Config** | `pytest`, `pydantic-settings`, `python-dotenv` | Automated pipeline/API tests and secure API key management |

---

## 7. Real-Time & Historical Stock Data APIs

To support both historical model training and real-time directional inference (mapped to the **Market Data API** external entity in DFD 0/1/2), the ingestion layer uses a unified provider interface:

| API / Library | Transport | Data Extracted | Free Tier / Key | Role in StockPulse AI |
|---|---|---|---|---|
| **`yfinance` (Yahoo Finance)** | REST (Python wrapper) | Historical daily/intraday OHLCV, ticker metadata (`company_name`, `exchange`), fast quote snapshots | No API key required | **Primary baseline source** (explicitly specified in abstract) for historical training datasets and quick ticker lookups |
| **Finnhub Stock API** | REST + **WebSocket** | Real-time trade ticks (`wss://ws.finnhub.io`), live quotes (bid/ask/last), intraday candles, company profiles | API Key (Free tier available) | **Primary real-time streaming feed** for live price updates and sub-minute directional refresh |
| **Alpha Vantage API** | REST | Intraday (`1min`, `5min`, `15min`, `60min`), daily adjusted OHLCV, global real-time quote, built-in RSI/MACD/SMA/EMA endpoints | API Key (Free tier: rate-limited) | **Secondary real-time & indicator verification API** for cross-checking technical features |
| **Polygon.io (Massive) / Alpaca Market Data** | REST + **WebSocket** | Low-latency consolidated US equity trades, aggregates (minute/hour/day bars), real-time market status | API Key (Free tier delayed/limited) | **Scalable intraday & streaming bar ingestion** for multi-timeframe inference |
| **Twelve Data API** | REST + **WebSocket** | Global equities OHLCV (US, India NSE/BSE, etc.) and real-time price streams | API Key (Free tier available) | **Multi-exchange support** when extending beyond US tickers |
| **Kite Connect / Upstox / Angel One SmartAPI** *(Optional for Indian Equities)* | REST + **WebSocket** | Real-time NSE/BSE tick data and intraday OHLCV candles | Broker API Key | Optional regional adapter for NSE/BSE tickers (e.g., `RELIANCE.NS`, `TCS.NS`) |

### Recommended Ingestion Strategy
1. **Training / Backtesting:** Fetch multi-year daily/hourly OHLCV via `yfinance` or Polygon/Alpha Vantage REST endpoints and cache in `D1 | Historical Stock Data`.
2. **Live Inference:** Subscribe to **Finnhub / Alpaca WebSocket** (or poll REST quotes on a configurable interval) to append the latest forming/closed candle, recompute rolling indicators incrementally, and refresh the directional bias prediction.
3. **Resilience:** Implement provider fallback (`Primary Real-Time API -> yfinance -> Local CSV`) inside Module `1.0`.

---

## 8. ML & DL Algorithms for Directional Bias Prediction

### 8.1 Problem Formulation: Calculating Direction & Bias
Given historical OHLCV data and engineered features $\mathbf{X}_t$ at time $t$, StockPulse AI frames directional forecasting over horizon $h$ as both **binary classification** and **continuous bias scoring**:

1. **Forward Return:**
   $$r_{t+h} = \frac{\text{Close}_{t+h} - \text{Close}_t}{\text{Close}_t}$$
2. **Binary Direction Label:**
   $$y_t = \begin{cases} 1 \ (\text{Up / Bullish}) & \text{if } \text{Close}_{t+h} > \text{Close}_t \\ 0 \ (\text{Down / Bearish}) & \text{if } \text{Close}_{t+h} \le \text{Close}_t \end{cases}$$
3. **Directional Bias & Confidence Score:**
   - Model outputs calibrated class probability $p_t = P(y_t = 1 \mid \mathbf{X}_t) \in [0, 1]$.
   - **Bias Signal:** `Up` if $p_t \ge 0.5$ else `Down` (with optional dead-zone/neutral filtering when $|p_t - 0.5| < \tau$, e.g. $\tau = 0.05$, to suppress noisy low-confidence signals).
   - **Confidence Score:** $\max(p_t, 1 - p_t) \times 100\%$.

### 8.2 Feature Engineering Calculations (Inputs to Models)
- **Trend:** $\text{SMA}_n = \frac{1}{n}\sum_{i=0}^{n-1} C_{t-i}$ and $\text{EMA}_n$ (e.g., 10, 20, 50, 200 windows), price-to-SMA/EMA ratios, and crossover signals ($\text{EMA}_{\text{short}} - \text{EMA}_{\text{long}}$).
- **Momentum:**
  - **RSI** (14-period): $\text{RSI} = 100 - \frac{100}{1 + RS}$ where $RS = \frac{\text{Avg Gain}}{\text{Avg Loss}}$.
  - **MACD:** $\text{EMA}_{12} - \text{EMA}_{26}$, Signal $\text{EMA}_9(\text{MACD})$, and Histogram ($\text{MACD} - \text{Signal}$).
  - **Rate of Change (ROC) & Log Returns** across multi-timeframe lags ($1, 3, 5, 10$ periods).
- **Volatility & Price Action:** Rolling standard deviation of returns, High–Low range $\frac{H_t - L_t}{C_t}$, Bollinger Band %B, Average True Range (ATR).
- **Volumetric Signals:** Volume Z-score / spike ratio $\frac{V_t}{\text{SMA}_{20}(V)}$, On-Balance Volume (OBV) slope, and price–volume divergence.

### 8.3 Machine Learning Algorithms (Tabular Feature Fusion)
Explicitly aligned with `Abstract Final.pdf` (`scikit-learn` + ensemble boosting):

| Algorithm | Category | Role & Why It Is Required |
|---|---|---|
| **Logistic Regression** | Linear Classifier | Fast, interpretable baseline estimating linear log-odds of Up vs. Down directional bias; establishes benchmark accuracy/F1. |
| **Random Forest Classifier** | Bagging Ensemble | Handles non-linear interactions across SMA/EMA/RSI/MACD/volume without heavy scaling; resists overfitting on noisy market features and outputs feature importances. |
| **Gradient Boosting / XGBoost / LightGBM** | Boosting Ensemble | Sequentially minimizes classification error on hard-to-predict market regimes; excels on structured multi-timeframe indicator tables and produces strong calibrated probabilities. |
| **Support Vector Machine (SVC - RBF)** | Margin Classifier | Captures complex non-linear decision boundaries in standardized indicator space for small-to-medium historical lookbacks. |

### 8.4 Deep Learning Algorithms (Sequential & Temporal Pattern Modeling)
Required when modeling raw temporal sequences (`[batch, lookback_window, features]`) to capture multi-step momentum and regime shifts:

| Algorithm | Architecture Type | Role & Why It Is Required |
|---|---|---|
| **LSTM (Long Short-Term Memory)** | Recurrent Neural Network | Learns long- and short-range temporal dependencies across consecutive trading days/candles (e.g., 30–60 step sequences of OHLCV + indicators) without vanishing gradients. |
| **GRU (Gated Recurrent Unit)** | Recurrent Neural Network | Lighter, faster alternative to LSTM with fewer parameters—ideal for rapid retraining on single-stock datasets and live dashboard inference. |
| **1D-CNN + LSTM Hybrid** | Convolutional + Recurrent | `Conv1D` layers extract local candlestick/indicator motifs (breakouts, divergences), while the `LSTM` layers model temporal progression toward the directional bias output. |
| **Temporal Transformer / Multi-Head Self-Attention** | Attention Sequence Model | Attends directly across arbitrary lags in the lookback window to weigh which past volatility spikes or indicator crossovers most strongly drive the current Up/Down bias. |

### 8.5 Ensemble / Meta-Bias Fusion & Validation
- **Hybrid Ensemble (Optional):** Combine tabular probabilities ($p_{\text{XGB/RF}}$) and sequence probabilities ($p_{\text{LSTM/GRU}}$) via soft voting or a Logistic Regression meta-learner for more stable directional bias.
- **Validation Protocol:** Strictly **chronological train/validation/test splits** and **Walk-Forward Validation (`TimeSeriesSplit`)**—never random K-fold—to prevent look-ahead bias.
- **Evaluation Metrics:** **Accuracy**, **F1-score** (primary metrics in ER Diagram & Abstract), Precision, Recall, Confusion Matrix, and ROC-AUC.

---

## 9. Detailed Project Structure

```text
StockPulse_AI/
├── Documentation/                      # Academic documentation, UML & DFD diagrams
│   ├── Abstract.pdf                    # Initial project overview & problem statement
│   ├── Abstract Final.pdf              # Final abstract, objectives & methodology
│   ├── DFD 0.jpeg                      # Level 0 Data Flow Diagram (Context Diagram)
│   ├── DFD 1.jpeg                      # Level 1 Data Flow Diagram
│   ├── DFD 2.jpeg                      # Level 2 Data Flow Diagram (Sub-processes)
│   ├── ER Diagram.pdf                  # Entity-Relationship Diagram (STOCK, HISTORICAL_DATA, PREDICTION)
│   └── USE CASE Diagram.pdf            # System Use Case Diagram
│
├── config/                             # Module 5.0: System configuration & parameters
│   ├── __init__.py
│   ├── settings.py                     # API keys, indicator windows, model & DB settings
│   └── logging_config.py               # Structured logging & diagnostics setup
│
├── data/                               # Local cache & fallback datasets (gitignored)
│   ├── raw/                            # Raw OHLCV CSV/Parquet snapshots
│   ├── processed/                      # Cleaned D1 & engineered D2 feature datasets
│   └── stockpulse.db                   # SQLite database implementing the ER schema
│
├── src/                                # Core application source code
│   ├── __init__.py
│   │
│   ├── ingestion/                      # Module 1.0: Data Ingestion & Preprocessing
│   │   ├── __init__.py
│   │   ├── base_provider.py            # Abstract Market Data API interface
│   │   ├── yfinance_provider.py        # Historical & quote fetcher via yfinance
│   │   ├── realtime_provider.py        # Live REST/WebSocket adapters (Finnhub, Alpha Vantage, Polygon/Alpaca)
│   │   ├── csv_provider.py             # Offline CSV dataset loader
│   │   └── preprocessor.py             # Date alignment, missing-value handling, OHLCV cleaning
│   │
│   ├── features/                       # Module 2.0: Feature Engineering & Labeling
│   │   ├── __init__.py
│   │   ├── trend_indicators.py         # SMA, EMA, crossovers across multi-timeframes
│   │   ├── momentum_indicators.py      # RSI, MACD, ROC, log returns
│   │   ├── volume_indicators.py        # Volume spikes, divergences, OBV, ATR
│   │   ├── target_generator.py         # Binary Up (1) / Down (0) label generation
│   │   └── pipeline.py                 # Unified feature matrix builder (D2)
│   │
│   ├── models/                         # Module 3.0: ML & DL Training & Inference
│   │   ├── __init__.py
│   │   ├── ml_classifiers.py           # Logistic Regression, Random Forest, Gradient Boosting, XGBoost, SVM
│   │   ├── dl_sequences.py             # PyTorch/Keras LSTM, GRU, 1D-CNN+LSTM, Transformer
│   │   ├── trainer.py                  # Chronological splits, walk-forward CV, model persistence
│   │   ├── evaluator.py                # Accuracy, F1-score, Precision, Recall, ROC-AUC
│   │   └── predictor.py                # Direction & confidence/bias inference engine
│   │
│   ├── database/                       # Persistence layer matching ER Diagram
│   │   ├── __init__.py
│   │   ├── models.py                   # ORM models: Stock, HistoricalData, Prediction
│   │   ├── session.py                  # DB engine & session management
│   │   └── repository.py               # CRUD queries & prediction history log retrieval
│   │
│   └── api/                            # Optional REST/WebSocket Backend (FastAPI / Flask)
│       ├── __init__.py
│       ├── app.py                      # API entrypoint & CORS/health routes
│       └── routes.py                   # /predict, /stocks, /indicators, /history endpoints
│
├── app/                                # Module 4.0: Frontend Dashboard & Visualization
│   ├── dashboard.py                    # Streamlit main application entrypoint
│   ├── components/
│   │   ├── sidebar.py                  # Ticker, lookback, horizon & model selector
│   │   ├── charts.py                   # Plotly OHLCV candlesticks, volume, SMA/EMA/RSI/MACD
│   │   ├── prediction_card.py          # Up/Down signal badge & confidence gauge
│   │   └── metrics_view.py             # Accuracy, F1-score & Prediction History Log table
│   └── assets/                         # Custom CSS / UI branding
│
├── artifacts/                          # Saved trained model weights & scalers (.pkl / .pt)
├── tests/                              # Automated unit & integration tests
│   ├── test_ingestion.py               # Provider & preprocessor validation tests
│   ├── test_features.py                # Indicator math & zero-leakage label tests
│   ├── test_models.py                  # Chronological split, training & metric tests
│   └── test_pipeline.py                # End-to-end prediction & DB persistence tests
│
├── .env.example                        # Template for Market Data API keys & DB URI
├── requirements.txt                    # Python dependencies (ML, DL, APIs, Dashboard)
└── README.md                           # Project documentation (this file)
```

---

## 10. Configuration & Environment Variables

When implementing the codebase, sensitive API keys and runtime parameters are managed by **Module 5.0** via `.env`:

```env
# Market Data API Keys
ALPHA_VANTAGE_API_KEY=your_alpha_vantage_key
FINNHUB_API_KEY=your_finnhub_key
POLYGON_API_KEY=your_polygon_key
TWELVE_DATA_API_KEY=your_twelve_data_key

# Data & Model Defaults
DEFAULT_DATA_PROVIDER=yfinance
DEFAULT_LOOKBACK_DAYS=365
DEFAULT_FORECAST_HORIZON=1D
CONFIDENCE_THRESHOLD=0.55

# Database
DATABASE_URL=sqlite:///data/stockpulse.db
```

---

## 11. Documentation Index

All original design documents and diagrams are located in [`Documentation/`](Documentation/):
- [Abstract.pdf](Documentation/Abstract.pdf) — Initial project overview and problem comparison against manual analysis & TradingView
- [Abstract Final.pdf](Documentation/Abstract%20Final.pdf) — Final academic abstract detailing objectives, methodology, and expected outcomes
- [DFD 0.jpeg](Documentation/DFD%200.jpeg) — Level 0 Data Flow Diagram (Context Diagram)
- [DFD 1.jpeg](Documentation/DFD%201.jpeg) — Level 1 Data Flow Diagram
- [DFD 2.jpeg](Documentation/DFD%202.jpeg) — Level 2 Data Flow Diagram (Sub-process decomposition)
- [ER Diagram.pdf](Documentation/ER%20Diagram.pdf) — Entity-Relationship Diagram (`STOCK`, `HISTORICAL_DATA`, `PREDICTION`)
- [USE CASE Diagram.pdf](Documentation/USE%20CASE%20Diagram.pdf) — System Use Case Diagram (`End User / Student` and `Developer / Maintainer`)

---

## 12. Disclaimer

StockPulse AI is an academic **decision-support and machine learning research prototype** developed to demonstrate supervised ML and sequence DL techniques on directional equity forecasting. Outputs should not be construed as guaranteed financial or investment advice.
