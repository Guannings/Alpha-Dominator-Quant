# The Alpha Dominator v10.0 (frozen)

A Streamlit backtester that allocates across eleven US ETFs with a walk-forward
XGBoost and decision-tree signal, rule-based vetoes and an SLSQP optimiser. It
is the earlier version of
[alpha_dual_engine](https://github.com/Guannings/alpha_dual_engine).

**The trading rules have not been changed since 7 February 2026.** The
repository is kept for that reason: the months since then are data the rules
were never tuned on, which makes it possible to test them honestly. In
December 2026 the measurement was corrected (the rules were not) and the test
below was added.

The long write-up further down this page is the original description from
February 2026, kept as it was written.
[Where it does not match the code](#where-the-original-write-up-does-not-match-the-code)
is listed before it.

## What the rules give when measured properly

`python evaluate.py` runs the frozen rules without the dashboard and writes
the tables in [`results/`](results/). Prices are Yahoo Finance closes up to 24 December 2026. The backtest runs from 17 October 2016 to 24 December 2026;
"since the freeze" means the 225 trading days after 7 February 2026, which hold 6 rebalances.

![Growth of 1 under the frozen rules from every start day, against QQQ, SPY and the rules' first allocation](results/equity.png)

| | CAGR | Volatility | Sharpe | Worst drawdown | Since the freeze |
|---|---|---|---|---|---|
| The rules as first published (same-day fills) | 19.7% | 23.8% | 0.66 | −30.1% | +20.2% |
| **The rules, fills corrected** | 17.7% | 23.8% | 0.58 | −30.1% | +15.5% |
| SPY, bought and held | 14.9% | 18.1% | 0.60 | −33.7% | +8.4% |
| QQQ, bought and held | 19.7% | 22.9% | 0.69 | −35.1% | +12.3% |
| The eleven funds in equal weight | 13.7% | 14.1% | 0.69 | −22.4% | +5.9% |
| SPY above its 200-day average, otherwise SHY | 10.5% | 12.2% | 0.54 | −24.3% | +1.9% |
| The rules' own first allocation, held throughout | 24.0% | 26.7% | 0.75 | −34.8% | +15.6% |
| QQQ, XLK, SMH and VGT in equal parts | 24.0% | 26.5% | 0.75 | −37.3% | +16.0% |

Sharpe is (CAGR − 4%) / volatility, as the app defines it. Every row pays 10
basis points per unit of turnover and trades at a day's close for the next
day's return, except the first row. Each row is measured from its first close,
which leaves out the cost of the first purchase; the dashboard counts it and
prints about 0.1 point less. `tests/test_readme.py` rebuilds this table and
the figures below from `results/` and fails if they differ.

The table is one start day and one set of prices. Points 2 and 3 are why the
rest of this section reports ranges.

1. **Same-day fills flattered the default run by about 2 points a year, and a
   typical start day by about half a point.** The first version let a
   portfolio chosen at a day's close also earn that day's return. At the
   default start day that is
   worth 2.0 points of CAGR (19.7% → 17.7%, Sharpe 0.66 → 0.58),
   the 2nd largest gain of the 42 start days: a handful of
   regime switches fell on days with large moves. Across all start days the
   gain has a median of 0.6 points and runs from −1.5 to +2.0;
   at 8 of the 42 the old fills did worse.
   The second correction, a 21-day gap between the training labels and the
   year being predicted, changes no rebalance decision at the default start
   day (the two sets of probabilities correlate 0.987) and
   at least one at 35 of the 42. It moves a start day's
   CAGR by between −1.9 and +1.7 points and leaves the picture as
   it is: without the gap the median CAGR is 16.3% and the rules beat QQQ on Sharpe from 12 start days.

2. **The start day decides the result.** The rules rebalance every 42 trading
   days. Starting the same backtest on each of the 42 possible days gives a
   CAGR between 5.9% and 26.0% (median 16.1%) and a Sharpe
   between 0.09 and 0.91 (median 0.52). The default start day
   ranks 18th of 42. The rules beat QQQ on Sharpe
   from 13 of the 42 start days and SPY from 17.

3. **So does rounding.** Multiplying every price by a random factor that
   differs from 1 by about one part in ten billion leaves the model's
   probabilities exactly as they were and still moves a portfolio weight
   by up to 27 percentage points.
   Over 20 such runs the default start day's CAGR ranges from 18.2% to 21.4%,
   on prices no data feed would tell apart. The cause is in the optimiser. It
   keeps a solver's answer only if the solver reports success; when none of
   its three starts does, it discards their answers and buys a fixed basket
   instead, and whether a start is flagged as converged can turn on the last
   bits of its inputs. The run in the table fell back to that basket
   at 4 of its 62 rebalances, all of them DEFENSIVE; the count moved
   between 3 and 7 in the nudged runs. The table's run is
   also the lowest of the lot:
   all 20 nudged runs did better (median 18.7%).
   A single backtest figure for these rules is not reproducible to better
   than a couple of points a year. The price file is not redistributed, and a
   fresh download differs from it in the last decimal places, so a rerun of
   `evaluate.py` will not reproduce the table's digits. The spread across
   start days is what reproduces.

4. **Most of the time the rules hold a technology basket.**
   The median rebalance changes the target weights by 8%, and 25 of 61 change them by less than 5%.
   RISK_ON averages 96% in QQQ, XLK, SMH and VGT.
   In 6 of the 25 DEFENSIVE rebalances those four still make up over 80% of the
   portfolio, because the turnover penalty keeps it where it was
   (with the penalty removed that happens in 0 of the 25); bonds and
   gold exceed 30% in 13 of the 25. Daily returns
   correlate 0.83 with the four funds held in equal parts. Holding the
   rules' own first allocation for the whole period beats the rules:
   24.0% a year against 17.7% in the table and 18.7% for the median nudged run.
   As a diagnostic only, since the penalty is one of the frozen rules: the
   default start day gives 20.6% and a Sharpe of 0.77 with the penalty at 0.3, 19.5% and 0.84 with none.
   One start day each, which point 2 says not to trust.

5. **Since the freeze the rules are ahead at the default start day, with more
   risk, and not from every start day.**
   +15.5% against +12.3% for QQQ and +8.4% for SPY,
   at a volatility of 36% against 25% and 16% and a drawdown of −28% against −20% and −12%.
   Across the 42 start days the same months return
   between −17.7% and +18.9%, median +6.7%, which is below SPY.

None of this says the idea cannot work. It says this backtest cannot tell.

## Where the original write-up does not match the code

| The write-up or the app says | The code does |
|---|---|
| A Rate Shock Guard vetoes risk in inflationary regimes ("The 2022 Shield") | The guard needs a negative "equity risk premium". That input is (SPY's one-year average price / its price) − 0.04. It was above zero on all 4,075 days of data (lowest 0.785) and would turn negative only with SPY above 25 times its own one-year average. The guard has never fired, and the code reads no inflation or yield series. |
| A "Consensus Rule": risk is taken only when both models agree | The backtest trades on the average of the two models' probabilities against 0.55. The both-agree rule is scored and logged, nothing more. |
| "eliminating any possibility of look-ahead bias" | The first version let a portfolio earn the return of the day whose close it was chosen on, and trained on labels reaching 21 days into the year being predicted. Both are corrected by default; `execution='same_bar'` and `purge=False` reproduce the old behaviour exactly. |
| "rigorous, out-of-sample validation" over "a 15-year historical horizon" | The backtest covers about ten years. It was not out of sample: pull request #3 chose the fund universe "to target >20% CAGR" and added SMH and VGT, and pull request #11 added the Anxiety Veto to address "poor Sniper Scores in Windows 7-8 (2021-2022)". Only the months since the freeze are untouched. |
| Rebalancing adapts between 21, 42 and 63 days | The period is fixed at 42. |
| Each year the training window discards its oldest year | The window only grows. |
| A Sniper Score of 75.7% | At the default start day 27 of 33 RISK_ON calls were followed by a higher SPY 21 trading days later (82%), which looks better than the 69% of all days on which that happened. It is one phase of 42: across the start days the share runs from 47% to 90% (median 68%), and over all 1,386 days the rule says RISK_ON it is 68%, against 71% on the other days. The calls do not beat the base rate. |
| A 19.5% CAGR (in the app's disclaimer) | That figure was typed in, not computed. It is removed; the table above replaces it. |
| A growth floor that rises from 20% to 60% as the model's probability goes from 55% to 75%, an IR filter, a 35% cap, a minimum Effective N of 3 | The 20% to 60% scale is a penalty on the optimiser's objective, not a floor, and reaches 60% at a probability of 0.80. The four growth funds skip the IR filter. A single eligible fund gets 100%; with two, the 35% cap cannot be met and a fixed split is used (the rebalance of 22 December 2026 is half XLE, half SHY). Effective N is displayed, not enforced. |
| The ML Threshold slider | It did not reach the trading rule: 0.55 was typed in. It only moved a tick mark and a warning on the dashboard. It now reaches the rule. |
| The "Train (Ref)" line on the model-health chart | It was the constant 0.65. It is now measured. |
| A Monte Carlo that builds a 1.26-billion-point matrix and draws 100 paths with a 95% confidence band | It keeps one million end values and 10,000 paths, draws all 10,000 with their mean and no band, and simulates one fixed portfolio with constant drift and volatility, not the strategy. |
| It "runs consistently" in any environment through Docker | The requirements are not pinned, so a fresh build installs pandas 3, and under it the first version's backtest stopped on its first day ("assignment destination is read-only"). Fixed; the numbers do not change. |

Not fixed here, on purpose: the rules themselves. Changing them would end the
test. The maintained version is
[alpha_dual_engine](https://github.com/Guannings/alpha_dual_engine).

## Running the test and the tests

```bash
pip install -r requirements.txt pytest

python evaluate.py            # downloads prices once, then about 12 minutes; writes results/
python evaluate.py --quick    # 6 start days and 4 rounding runs, 2 minutes; writes results_quick/
python -m pytest              # made-up market, nothing downloaded, about a minute
```

`evaluate.py` keeps the downloaded prices in `data_cache/` (not tracked). The
committed tables were made with `--end 2026-12-25`. The tests cover the fills
(the value of the account on the day a portfolio is chosen must not depend on
the choice), what the backtest hands to the optimiser and the regime rule at
each rebalance (nothing dated after the decision), the use of time (results,
indicators and forecasts up to a date must not change when later prices do),
the training gap, each row and column of the evaluation, and this page's
numbers.

# **🚀 How to Run the Docker File**

This project is fully containerized to ensure reproducibility. 

**It runs consistently on whatever software envirionment using Docker.**

### 1. Prerequisites
**a. Docker Desktop (The Environment)**

  Installed and running ([Download here if you don't have one](https://www.docker.com/products/docker-desktop/))
  
**b. Git (The Code Downloader)** 

  Check if you have it by typing `git --version` in your terminal. If not installed:
  
   **macOS:** Open Terminal and type `xcode-select --install` or download from [git-scm.com](https://git-scm.com/download/mac).
   
   **Windows:** Download and install **Git for Windows** from [gitforwindows.org](https://gitforwindows.org/).
   
   **Linux:** Run `sudo apt-get install git` (Debian/Ubuntu).


### 2. Installation
Open your terminal (or Command Prompt) and run:

```bash
# Clone the repository
git clone https://github.com/Guannings/Alpha-Dominator-Quant.git
```

### 3. Enter the project folder
```bash
cd alpha-dominator-quant
```

### 4. Build the Docker Image (This installs the Python 3.11 environment + XGBoost + SHAP.)
```bash
docker build --no-cache -t alpha-dominator .
```

### 5. Launching the Dashboard (Choose One Method)

Method A: The "One-Click" Launch (Recommended) Best for first-time setup. This script builds the image and starts the container with the port mapped.

```bash
# 1. Make the script executable (only needed once)
chmod +x run_app.sh
```

```bash
# 2. Launch the App
./run_app.sh
```

Method B: Manual Build & Run (Advanced) Use this if you want to configure specific ports or debug the Dockerfile manually.

```bash
# 1. Build the Image (Force fresh build)
docker build --no-cache -t alpha-dominator .
```

```bash
# 2. Run the Container
docker run --rm --dns 8.8.8.8 -p 127.0.0.1:8501:8501 alpha-dominator
```

### 💡 Troubleshooting & Best Practices
#### **1. Avoid System Folders (Windows Users)**
Do **not** clone this repository into `C:\Windows\System32` or other restricted system directories. This will cause permission errors with Git and Docker. 

**Recommended Path:** Clone into a user-controlled folder via the commands below:
```bash
# Go to your user folder
cd ~
# Then go to oyur desktop:
cd Desktop
```
Then proceed with **2. Installation** and its following commands.

#### **2. Case Sensitivity & Folder Names**
If you encounter a "Path not found" error when using `cd`, ensure you are matching the exact capitalization of the repository:
```powershell
# Use Tab-completion in your terminal to avoid typos
cd Alpha-Dominator-Quant
```

#### **3. Port Conflicts:**
**If port 8501 is busy, simply use Option B above to map it to a different local port (replace the 4-digit number before -8501 to with a 4-digit number of your choice).**

====================================================================================

# **🖥️ Computational Requirements**

To ensure the stability of the **Monte Carlo simulation engine** and the **XGBoost training pipeline**, the following resources are recommended:

**1. Memory (RAM):**

  **a. System Total:** 8GB minimum.
      
  **b. Docker Allocation:**
      
 Ensure at least **4GB** is dedicated to the container in Docker Desktop settings.
      
 This prevents **Out-of-Memory (OOM)** errors during the 1,000,000-path stress tests.
      
**2. Processor (CPU):**
  
a. **4+ Cores** recommended.
    
b. The machine learning model utilizes multi-threading for rapid retraining and regime classification.
      
**3. Connectivity:**
  
Data Pipeline: High-speed internet access is mandatory for real-time data ingestion via the Yahoo Finance API.

====================================================================================
# **⚠️ Disclaimer and Terms of Use**
**1. Educational Purpose Only**

This software is for educational and research purposes only and was built as a personal project by a student, PARVAUX, studing at National Chengchi University (NCCU). It is not intended to be a source of financial advice, and the author is not registered financial advisors. The algorithms, simulations, and optimization techniques implemented herein—including Consensus Machine Learning, Shannon Entropy, and Geometric Brownian Motion—are demonstrations of theoretical concepts and should not be construed as a recommendation to buy, sell, or hold any specific security or asset class.

**2. No Financial Advice**

Nothing in this repository constitutes professional financial, legal, or tax advice. Investment decisions should be made based on your own research and consultation with a qualified financial professional. The strategies modeled in this software—specifically the 60% Growth Anchor and IR Filter—may not be suitable for your specific financial situation, risk tolerance, or investment goals.

**3. Risk of Loss**

All investments involve risk, including the possible loss of principal.

a. Past Performance: Historical returns (such as the CAGR in any plots generated from this model) and volatility data used in these simulations are not indicative of future results.

b. Simulation Limitations: Monte Carlo simulations are probabilistic models based on assumptions (such as constant drift and volatility) that may not reflect real-world market conditions, black swan events, or liquidity crises.

c. Model Vetoes: While the trend, volatility and Anxiety vetoes are designed to mitigate losses, they are based on historical thresholds that may fail in unprecedented macro-economic environments. The Rate Shock Guard in this version never triggers (see the top of this page).

d. Market Data: Data fetched from third-party APIs (e.g., Yahoo Finance) may be delayed, inaccurate, or incomplete.

**4. Hardware and Computation Liability**

The author assumes no responsibility for hardware failure, system instability, or data loss resulting from the execution of the 1,000,000 Monte Carlo simulations. Execution of this code at the configured scale is a high-stress computational event that should only be performed on hardware meeting the minimum specified 32GB RAM requirements.

**5. "AS-IS" SOFTWARE WARRANTY**

**THIS SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE, AND NON-INFRINGEMENT. IN NO EVENT SHALL THE AUTHOR OR COPYRIGHT HOLDER BE LIABLE FOR ANY CLAIM, DAMAGES, OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT, OR OTHERWISE, ARISING FROM, OUT OF, OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.**

**BY USING THIS SOFTWARE, YOU AGREE TO ASSUME ALL RISKS ASSOCIATED WITH YOUR INVESTMENT DECISIONS AND HARDWARE USAGE, RELEASING THE AUTHOR (PARVAUX) FROM ANY LIABILITY REGARDING YOUR FINANCIAL OUTCOMES OR SYSTEM INTEGRITY.**

====================================================================================
# **📖Regime-Adaptive Mean-Variance Optimization & Multi-Model Consensus Engine**

> **This is the original write-up from February 2026, kept as it was written.**
> Several of its statements do not match the code. They are listed in
> [Where the original write-up does not match the code](#where-the-original-write-up-does-not-match-the-code)
> near the top of this page, and the results there replace the figures quoted below.

This documentation provides an exhaustive, sequential breakdown of the Alpha Dominator v10.0, a robust framework algorithmic trading strategy engineered to navigate complex market regimes through a synthesis of machine learning, macro-economic veto guards, and entropy-weighted optimization. Established by PARVAUX, a Public Finance and Economics double major at National Chengchi University, the system represents a "Safety-First" approach to high-alpha asset management.

**I. Prosperous Configuration (StrategyConfig)**

The Prosperous Configuration (StrategyConfig) acts as the "Constitution" for the Alpha Dominator v10.0, establishing the rigorous mathematical boundaries required for potent framework portfolio management. It serves as a centralized control center, ensuring that every calculation—from signal detection to trade execution—adheres to predefined risk and performance standards.

**1. Conviction & Entry Thresholds**

This layer defines the "barrier to entry" for taking risk in the market.

a. ml_threshold (0.55): The system requires at least 55% conviction from the ML Consensus Engine before considering a "Risk-On" signal. This prevents "coin-flip" trades and ensures that capital is only deployed when there is a statistical edge.

b. prob_ema_span (10-day): Probabilities are smoothed using a 10-day Exponential Moving Average (EMA) to filter out daily market noise and prevent "regime flickering," which can lead to excessive and costly trading.

**2. The "Velvet Rope" (Alpha Selection)**

Vigorious portfolios must focus on efficiency, not just raw returns.

a. ir_threshold (0.5): Assets must maintain an Information Ratio (IR) greater than 0.5 against the SPY benchmark to be eligible for the portfolio. This ensures that the strategy only "dominates" by holding assets that provide genuine, risk-adjusted outperformance.

b. rs_lookback (126-day): The IR is calculated over a 6-month window to capture sustained relative strength rather than short-term price spikes.

**3. Strategic Guardrails & Anchors**

These settings force the model to respect specific structural biases and safety limits.

a. min_growth_anchor (60%): During bullish cycles, the configuration mandates a 60% minimum allocation to high-growth sectors (QQQ, XLK, SMH, VGT) to capture the primary drivers of modern market returns.

b. gold_cap_risk_on (5%): Even when bullish, the system caps defensive assets like Gold at 5% to prevent "drag" on the portfolio's performance during strong equity rallies.

c. max_single_weight (35%): No single asset can exceed 35% of the total portfolio, enforcing robust framework concentration limits.

**4. Cost and Execution Management**

A strategy is only as good as its execution in a high-slippage environment.

a. turnover_penalty (50.0): The "Turnover Brake" applies a quadratic penalty to the optimizer's objective function for every percentage point of weight change. This forces the model to only trade when the expected alpha significantly outweighs the transaction costs.

b. transaction_cost_bps (10.0): The backtest assumes a 10 basis point (0.10%) cost per trade, providing a conservative and realistic estimate of net-of-fee performance.

**5. Macro-Economic Veto Thresholds**

The configuration also sets the "tripwires" for the strategy's safety overrides.

a. anxiety_vix_threshold (0.18): When market fear (VIX) crosses 18, the strategy enters an "Anxious" state.

b. anxiety_ml_prob_threshold (0.75): In an Anxious state, the conviction requirement jumps from 55% to 75%—the model must be "absolutely certain" before staying in the market during volatility.



**II. Data Orchestration & Feature Engineering (DataManager)**

The Data Orchestration (DataManager) layer is the engine responsible for the ingestion, cleaning, and complex transformation of raw market data into robust framework features. 

By moving beyond simple price action, this section builds a high-dimensional view of the market that captures the interplay between momentum, volatility, and macro-economic risk.

**1. Data Acquisition and Universe Selection**

The orchestration begins with the curation of a "High-Alpha" universe. This selection is non-arbitrary; it specifically targets equity sectors with high growth potential, such as Semiconductors (SMH) and Information Technology (VGT and XLK), while maintaining anchors in the broad market (SPY and QQQ). For defensive balance, the system integrates Fixed Income (TLT, IEF) and Alternatives (GLD) to ensure the optimizer has liquid "safe havens" to rotate into during market distress. Data is pulled via the Yahoo Finance API, spanning from 2010 to the present to ensure the model learns from multiple market cycles, including the post-2008 recovery, the 2020 crash, and the 2022 inflationary spike.

**2. The Information Ratio (IR) Engine**

A critical component of this layer is the calculation of the Information Ratio for every asset. The DataManager calculates the active return of each ticker relative to the SPY benchmark over a 126-day (6-month) rolling window. This active return is divided by the tracking error (the volatility of the active return) to produce the IR. This mathematical process acts as the "Velvet Rope" for the strategy: it identifies which assets are providing superior risk-adjusted returns through genuine skill or sector tailwinds rather than just riding general market beta.

**3. The 7-Factor Feature Synthesis**

The most sophisticated part of the orchestration is the engineering of the "Endgame" feature set. These seven features are specifically chosen to satisfy the monotonic constraints of the machine learning model:

a. Realized Volatility: This uses the VIX (Market Fear Index) to establish a baseline for systematic risk.

b. Volatility Momentum: This measures the 21-day rate of change in the VIX. A rapid spike in fear is a more powerful signal than a high but stable VIX.

c. Equity Risk Premium (ERP): This compares the inverse of the S&P 500's price-to-mean ratio against the risk-free rate, providing a macro-valuation signal.

d. Trend Score: This is the percentage distance of the SPY from its 200-day moving average. It serves as the primary "truth" for the market's long-term direction.

e. 21-Day Momentum: This captures short-term price strength in the broad market to identify "exhaustion" or "breakout" phases.

f. Cross-Asset Signal (QQQ vs. SPY): This measures the relative momentum between Tech and the broad market. When Tech leads, risk appetite is generally high.

g. Bond Signal (TLT Momentum): This tracks the 21-day performance of long-term Treasuries. It is a vital inclusion for the "2022 Shield," as it allows the model to detect interest rate shocks that usually precede equity sell-offs.

**4. Temporal Alignment and Integrity**

The final stage of orchestration is the rigorous temporal alignment of all datasets. Because indicators like the 200-day SMA or the 6-month IR have different "warm-up" periods, the DataManager performs an intersection of all indices. This ensures that on any given backtest day, the model is looking at a perfectly synchronized snapshot of the market—preventing "NaN" errors and, more importantly, eliminating any possibility of look-ahead bias that could invalidate the results.



**III. The Consensus Intelligence Engine (AdaptiveRegimeClassifier)**

The Regime Intelligence (AdaptiveRegimeClassifier) is the decision-making "brain" of the strategy, responsible for translating the seven raw macro features into a definitive market regime. This section is engineered to solve the primary weakness of standard machine learning: the tendency to "hallucinate" or overfit to noise in historical data.

**1. The Consensus Ensemble: Aggressor vs. Skeptic**

The strategy avoids "single-model bias" by utilizing a dual-model voting system.

a. Model Alpha (The Aggressor): An XGBoost Classifier that excels at capturing complex, non-linear relationships between factors like volatility and momentum.

b. Model Beta (The Skeptic): A highly regularized Decision Tree with a shallow depth (max_depth=2) and a large minimum leaf size (min_samples_leaf=200). This model acts as a "sanity check," filtering out any signals that are not supported by large, stable historical patterns.

c. The Consensus Rule: A "Risk-On" signal is only generated if both models agree on a bullish probability above their respective thresholds (55% for XGBoost and 50% for the Decision Tree) and the market's current trend score is positive.

**2. The Role of Monotonic Constraints**

The most critical innovation in this section is the application of Monotonic Constraints to the XGBoost model. In traditional ML, a model might accidentally learn that "higher volatility leads to higher returns" if it sees a few lucky outliers in the training data. Monotonic constraints prevent this by enforcing the "Laws of Finance" directly into the mathematical structure of the model.

a. Negative Monotonicity (-1): Applied to Realized Volatility and Volatility Momentum. This ensures that as market fear or volatility spikes, the model is mathematically forbidden from increasing its bullish probability score.

b. Positive Monotonicity (+1): Applied to Trend Score, 21-Day Momentum, and QQQ vs. SPY relative strength. This ensures that as price action and risk appetite improve, the model’s bullish conviction can only stay the same or increase, never decrease.

c. Neutral (0): Applied to features like Equity Risk Premium and TLT Momentum, allowing the model to find complex, non-linear "sweet spots" for these macro indicators.

**3. Walk-Forward Training: Preventing Look-Ahead Bias**

To ensure the system remains career-relevant in 2026 and beyond, the classifier uses an Adaptive Walk-Forward Training loop.

a. Annual Re-Calibration: Every 12 months, the system shifts its training window forward, incorporating the most recent year of market data while discarding the oldest.

b. Out-of-Sample Testing: The model is never tested on data it has already seen. Each "Window" (e.g., 2021, 2022) is a pure simulation of what would have happened if the model were running live at that time.

c. Model Stability Tracking: The system monitors the standard deviation of accuracy scores across these windows. If performance varies too wildly, it flags the "Model Stability" as LOW, providing a transparent warning of potential regime shifts that the ML cannot yet handle.

**4. Explainability via SHAP Values**

Because black-box models are unacceptable in institutional advisory, the classifier integrates SHAP (SHapley Additive exPlanations). This provides a detailed "Feature Importance" report, allowing the user to explain exactly why a decision was made. For instance, the user can point to a SHAP summary plot to show that TLT Momentum was the primary factor that triggered a defensive exit during the bond market crash of 2022.



**IV. Strategic Veto Logic (The "Regime Shield")**

The Strategic Veto Logic (internally referred to as the "Regime Shield") serves as the final risk-control layer, designed to protect the portfolio from "Black Swan" events and structural macro-economic shifts that machine learning models might overlook. By applying hard overrides based on serious financial logic, the strategy ensures that capital preservation takes priority over theoretical alpha generation during periods of extreme market stress.

**1. The Hard Trend Veto (The 200-Day SMA Guard)**

The most foundational override is the 200-Day Simple Moving Average (SMA) Veto.

a. Logic: If the closing price of the SPY is below its 200-day SMA, the system immediately categorizes the regime as DEFENSIVE, regardless of any bullish signals from the machine learning models.

b. Objective: This prevents the strategy from "fighting the tape" during prolonged bear markets, ensuring that it remains in cash or defensive assets until a clear long-term upward trend is re-established.

**2. The Anxiety Veto (Conviction Scaling in High Volatility)**

In "Anxious" markets—defined as periods where the VIX is elevated but has not yet reached a full panic spike—the system automatically raises the bar for market entry.

a. Threshold: When current volatility (VIX) exceeds 18%, the system enters an "Anxious" state.

b. Override: The required ML probability for a RISK_ON signal jumps from a standard 55% to a high-conviction 75%.

c. Effect: If the consensus engine has only moderate conviction during a choppy, high-volatility environment, the Veto Guard will override the signal to DEFENSIVE. This specifically filters out "whipsaw" losses common in 2021 and early 2022.

**3. The Rate Shock Guard (The 2022 Shield)**

Traditional equity models often fail during inflationary periods where bonds and stocks crash simultaneously. This guard was specifically engineered to address the "bond-equity correlation" risk.

a. The Trigger: This veto monitors TLT (Long-Term Treasuries) momentum alongside the Equity Risk Premium.

b. The Rule: If TLT experiences a monthly drop exceeding 3% while the Equity Risk Premium is negative, the system triggers an immediate defensive exit.

c. Significance: In 2022, while the VIX remained relatively "quiet," interest rate shocks were devastating equity valuations. This guard allows the strategy to detect these "rate-driven crashes" and exit before the damage is reflected in standard volatility metrics.

**4. The Panic Veto (Immediate De-Risking)**

For extreme volatility events (e.g., the 2020 COVID crash), the system employs a "Panic Threshold".

a. The Limit: If realized volatility exceeds 35%, the system bypasses all other logic and forces a DEFENSIVE allocation.

b. Purpose: This acts as a circuit breaker, moving the portfolio to safe havens when the market enters a state of irrational liquidation where historical correlations and machine learning patterns typically break down.



**V. Alpha Dominator Optimization (AlphaDominatorOptimizer)**

The Alpha Dominator Optimization (AlphaDominatorOptimizer) is the final execution layer where the strategy translates market regime forecasts into a precisely weighted portfolio. Unlike standard mean-variance optimizers that often produce "all-or-nothing" allocations, this class uses a high-conviction objective function to balance aggressive growth with mechanical risk constraints.

**1. The Velvet Rope (Information Ratio Filter)**

Before the optimization math begins, the system applies a qualitative filter to the asset universe.

a. Eligibility: During a RISK_ON regime, only assets with an Information Ratio (IR) > 0.5 against the S&P 500 are allowed into the portfolio.

b. Purpose: This ensures the portfolio is not just "buying the market," but is instead concentrated in elite assets that have historically provided superior risk-adjusted returns.

**2. Dynamic Conviction Sizing (The Smart Anchor)**

The system incorporates a "Growth Anchor" composed of tech and semiconductor leaders (QQQ, XLK, SMH, VGT).

a. Logic: Rather than using a fixed weight, the optimizer calculates a dynamic_anchor floor based on the machine learning probability score.

b. Scaling: If the ML conviction is near 55%, the anchor floor may be as low as 20%; if conviction exceeds 75%, the floor automatically scales up to 60%. This ensures the portfolio’s aggressiveness is directly proportional to the model's confidence in the current trend.

**3. Shannon Entropy: The Anti-Concentration Term**

To prevent the optimizer from putting 100% of the capital into a single "best" stock (a common flaw in traditional optimization), the system uses Shannon Entropy.

a. The Math: The optimizer adds an entropy term (−∑wlnw) to the objective function, where w represents the weights of the assets.

b. Objective: Maximizing entropy forces the weights to be more "spread out" across the eligible assets.

c. Result: This creates a smoother risk profile, ensuring the portfolio maintains a Diversity Score (Effective N) of at least 3.0, meaning the risk is distributed as if there were at least three equally weighted, uncorrelated positions.

**4. The Turnover Brake (Penalty for Excess Trading)**

robust framework portfolios must account for the high cost of slippage and commissions. The Alpha Dominator addresses this through a Turnover Brake.

a. The Penalty: The optimizer calculates the "Manhattan Distance" between the new proposed weights and the current existing weights (∑∣new_w−old_w∣).

b. Impact: A penalty multiplier (set at 50.0) is applied to this distance.

c. Logic: For the optimizer to approve a trade, the expected gain from the new allocation must be high enough to "pay" for this turnover penalty. This effectively "brakes" the model, preventing it from making minor, low-value adjustments that would otherwise be eaten up by transaction costs.

**5. Optimized Fallbacks**

In environments where no assets meet the strict IR > 0.5 criteria or the regime is DEFENSIVE, the optimizer shifts its objective.

a. Risk Reduced: Switches to a standard Sharpe Ratio maximization to find the most efficient risk-adjusted path.

b. Defensive: Switches to a Minimum Variance objective, ignoring returns entirely to find the allocation with the lowest possible volatility.



**VI. Backtest Execution & Performance Analytics (BacktestEngine)**

The Backtest Execution & Performance Analytics (BacktestEngine) is the final investigative layer of the strategy, providing a rigorous, out-of-sample validation of the system's decision-making integrity over a 15-year historical horizon. This engine does not merely calculate returns; it audit-trails every regime shift, rebalance decision, and transaction cost to ensure the strategy's theoretical edge translates into robust framework performance.

**1. The Mechanics of Adaptive Rebalancing**

The BacktestEngine operates on a dynamic temporal scale to balance signal sensitivity with cost efficiency.

a. Adaptive Windows: Instead of rebalancing on a rigid monthly schedule, the engine consults the AdaptiveRegimeClassifier to determine the optimal rebalance period—typically 21, 42, or 63 days—based on the current stability of market signals.

b. Lookback Consistency: For every rebalance event, the engine provides the optimizer with a 252-day (one-year) rolling window of returns and covariance, ensuring that the mean-variance math is always grounded in recent, relevant market behavior.

c. Slippage Integration: The engine subtracts a 10 basis point transaction cost for every turnover event, reflecting the reality of trading where high-frequency adjustments can erode total alpha.

**2. The Sniper Score: A KPI for Precision**

The "Sniper Score" is the most critical proprietary metric within the Alpha Dominator framework, designed specifically to validate the accuracy of the RISK_ON regime signals.

a. Definition: It is a measure of Precision, defined mathematically as the ratio of "Correct Buy Signals" to "Total Buy Signals".

b. Signal Identification: A "Buy Signal" is recorded every time the system enters a RISK_ON regime.

c. Outcome Validation: To prevent look-ahead bias, the engine waits until the backtest is complete to evaluate each signal. It analyzes the 21-day forward return of the S&P 500 following each signal; if the market return is positive, the "Sniper" hit is marked as successful.

d. Hefty Threshold: The current version (v10.0) targets and achieves a Sniper Score of 75.7%, meaning that roughly three out of every four times the model decides to take risk, the market move justifies that decision.

**3. Advanced Performance Metrics**

Beyond the Sniper Score, the engine generates a comprehensive suite of analytics to satisfy professional advisory standards:

a. Diversity Score (Effective N): Utilizing the Shannon Entropy results from the optimizer, this metric ensures the portfolio never becomes a "hidden bet" on a single factor. It tracks how many independent, equally weighted assets the portfolio effectively behaves like at any given time.

b. Regime Distribution: A diagnostic that reveals how the model spent its time across the 15-year backtest (e.g., 1539 days in RISK_ON vs. 420 days in DEFENSIVE), proving the system's ability to sit out extended bear markets.

c. Final Allocation Receipt: The engine outputs a high-fidelity "Receipt" for the current date, listing every asset's weight, Information Ratio score, and individual risk contribution (PCTR), providing the "Why" behind the final portfolio state.

**4. Visualizing the Alpha Generation**

To make the data accessible for career-level presentations, the engine generates five distinct diagnostic plots:

a. Equity Curve: Compares the strategy against the SPY benchmark, with red/orange shaded regions indicating periods where the "Regime Shield" was active.

b. Allocation Stack: A historical visualization of how the portfolio rotated between Growth Anchors, Bonds, and Gold across different market cycles.

c. Regime Analysis: A multi-panel view aligning SPY price action with ML probabilities, revealing how the Anxiety Veto and Rate Shock Guard protected the portfolio during crashes.

By combining these metrics, the BacktestEngine proves that the Alpha Dominator is not just a "lucky" model, but a disciplined execution system that prioritizes high-conviction entries and multi-layered risk management.



**VII. Tail-Risk Stress Testing (MonteCarloSimulator)**

The Monte Carlo Simulator serves as the final, rigorous validation layer of the Alpha Dominator framework. It transitions the analysis from historical backtesting (what did happen) to stochastic modeling (what could happen), providing an robust framework assessment of tail risk and expected future performance.

**1. Stochastic Engine: Geometric Brownian Motion (GBM)**

a. Mathematical Foundation: The simulator utilizes Geometric Brownian Motion, the industry-standard model for projecting asset price paths. This model assumes that the logarithm of the asset price follows a Brownian motion with drift and diffusion components.

b. Drift Component (μ): The engine calculates the annualized drift based on the portfolio's optimized weighted returns from the backtest, adjusted for volatility drag (μ−0.5σ 
2).

c. Diffusion Component (σ): Volatility is modeled as a random walk, scaled by the annualized standard deviation of the portfolio and a standard normal random variable (Z).

d. Vectorized Execution: To handle the immense computational load, the simulation logic is fully vectorized using NumPy, allowing for the simultaneous generation of all price paths without slow iterative loops.

e. Sturdy Scale: The 1,000,000-Path Stress Test

f. Statistical Convergence: While standard academic projects run 1,000 to 10,000 simulations, the Alpha Dominator is configured to execute 1,000,000 independent simulations. This scale ensures the Law of Large Numbers applies, minimizing sampling error and producing smooth, reliable probability distributions.

g. Data Intensity: Projecting 1,000,000 paths over a 5-year horizon (1,260 trading days) generates a matrix containing over 1.26 billion data points. This capability acts as a dual stress test: verifying the financial strategy's robustness and demonstrating the hardware's computational capacity.

h. Extreme Tail Detection: At this magnitude, the simulation can capture rare "3-sigma" or "4-sigma" events that smaller simulations often miss, providing a more honest view of potential catastrophic downside.

**2. Risk Metrics & Output Analytics**

a. Probability of Loss: The system calculates the specific likelihood that the portfolio's value will be lower than the initial capital at the end of the 5-year period. This is a critical metric for advisory clients focused on capital preservation.

b. Risk-Adjusted Expectations: It computes the mean Compound Annual Growth Rate (CAGR) and the projected Sharpe Ratio across all 1,000,000 paths, helping to set realistic long-term return expectations beyond the specific path dependency of the historical backtest.

**3. Visualization & Interpretation**

a. Path Visualization: The system generates a visual plot of a subset of random paths (e.g., 100 paths), overlaid with the mean trajectory and the 95% Confidence Interval bands. This provides an intuitive visual representation of the range of potential outcomes.

b. Distribution Histograms: It plots the frequency distribution of both CAGR and Ending Portfolio Values. These histograms are color-coded to highlight loss zones (red), underperformance zones (orange), and target zones (green), allowing for an immediate visual assessment of the strategy's risk/reward skew.



**VIII. Conclusion**

The Alpha Dominator v10.0 represents a modern evolution in finance and asset management—shifting from reactive rebalancing to proactive, regime-aware navigation. It is a robust asset for firms specializing in infrastructure advisory and hearty wealth preservation.

====================================================================================
# **Development Methodology**

**The core financial strategy—Mean-Variance Optimization and Machine Learning-driven Regime Detection—was conceptualized and architected by the author.**

This project was built using an AI-Accelerated Workflow.

Large Language Models (Gemini, Claude Opus 4.5, GitHub Copilot) were utilized to accelerate syntax generation and boilerplate implementation, allowing the focus to remain on quantitative logic, parameter tuning, and risk management validation.
