import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split


def generate_credit_bureau_data(n_samples: int = 12000) -> pd.DataFrame:
  """Simula una cartera de solicitantes de crédito con variables financieras y tasa de default."""
  rng = np.random.default_rng(42)

  age = rng.integers(21, 70, size=n_samples)
  annual_income = rng.lognormal(mean=10.55, sigma=0.55, size=n_samples).clip(12000, 220000)
  dti_ratio = rng.beta(2.2, 4.5, size=n_samples) * 0.75  # Debt-to-Income (0% - 75%)
  credit_utilization = rng.beta(2.0, 2.8, size=n_samples)  # Revolving utilization (0% - 100%)
  delinquencies_24m = rng.poisson(lam=0.35, size=n_samples).clip(0, 6)
  credit_history_years = np.minimum(age - 18, rng.exponential(scale=8.5, size=n_samples)).clip(0.5, 40)

  # Log-odds latentes reales de incumplimiento (Default = 1)
  logit = (
      -2.35
      + 2.45 * dti_ratio
      + 1.95 * credit_utilization
      + 0.68 * delinquencies_24m
      - 0.045 * credit_history_years
      - 0.35 * np.log(annual_income / 35000.0)
      + rng.normal(0, 0.25, size=n_samples)
  )
  prob_default = 1.0 / (1.0 + np.exp(-logit))
  default = rng.binomial(1, prob_default)

  return pd.DataFrame({
      "annual_income": np.round(annual_income, 2),
      "dti_ratio": np.round(dti_ratio, 4),
      "credit_utilization": np.round(credit_utilization, 4),
      "delinquencies_24m": delinquencies_24m,
      "credit_history_years": np.round(credit_history_years, 1),
      "default": default,
  })


def compute_woe_iv(df: pd.DataFrame, feature: str, target: str, bins: int = 5):
  """Calcula Weight of Evidence (WoE) e Information Value (IV) mediante discretización por cuantiles."""
  temp = df[[feature, target]].copy()

  if temp[feature].nunique() > bins:
    temp["bin"] = pd.qcut(temp[feature], q=bins, duplicates="drop")
  else:
    temp["bin"] = temp[feature].astype(str)

  grouped = (
      temp.groupby("bin", observed=False)[target]
      .agg(total="count", bad="sum")
      .reset_index()
  )
  grouped["good"] = grouped["total"] - grouped["bad"]

  total_good = max(grouped["good"].sum(), 1)
  total_bad = max(grouped["bad"].sum(), 1)

  # Suavizado de Laplace (+0.5) para evitar divisiones por cero en tramos extremos
  dist_good = (grouped["good"] + 0.5) / (total_good + 0.5 * len(grouped))
  dist_bad = (grouped["bad"] + 0.5) / (total_bad + 0.5 * len(grouped))

  grouped["woe"] = np.log(dist_good / dist_bad)
  grouped["iv_component"] = (dist_good - dist_bad) * grouped["woe"]
  iv_total = float(grouped["iv_component"].sum())

  woe_map = dict(zip(grouped["bin"], grouped["woe"]))
  return grouped, iv_total, temp["bin"].cat.categories if hasattr(temp["bin"], "cat") else None, woe_map


def transform_with_bins(series: pd.Series, categories, woe_map: dict) -> pd.Series:
  """Aplica los cortes y valores WoE aprendidos en entrenamiento al conjunto de prueba."""
  if categories is not None:
    binned = pd.cut(series, bins=categories, include_lowest=True)
    return binned.map(woe_map).astype(float).fillna(0.0)
  return series.astype(str).map(woe_map).astype(float).fillna(0.0)


def probability_to_score(pd_probs: np.ndarray, pdo: float = 40.0, base_score: float = 600.0, base_odds: float = 19.0) -> np.ndarray:
  """Convierte probabilidad de default en puntaje crediticio escalado (300 - 850)."""
  factor = pdo / np.log(2.0)
  offset = base_score - factor * np.log(base_odds)
  pd_clipped = np.clip(pd_probs, 1e-6, 1.0 - 1e-6)
  good_bad_odds = (1.0 - pd_clipped) / pd_clipped
  scores = offset + factor * np.log(good_bad_odds)
  return np.clip(np.round(scores), 300, 850)


def run_credit_scorecard_pipeline():
  df = generate_credit_bureau_data()
  features = [
      "annual_income",
      "dti_ratio",
      "credit_utilization",
      "delinquencies_24m",
      "credit_history_years",
  ]

  train_df, test_df = train_test_split(
      df, test_size=0.30, stratify=df["default"], random_state=42
  )
  train_df = train_df.copy()
  test_df = test_df.copy()

  iv_records = []
  X_train_woe = pd.DataFrame(index=train_df.index)
  X_test_woe = pd.DataFrame(index=test_df.index)

  for feat in features:
    _, iv_val, cats, woe_map = compute_woe_iv(train_df, feat, "default", bins=5)
    iv_records.append({"feature": feat, "information_value": round(iv_val, 4)})
    X_train_woe[feat] = transform_with_bins(train_df[feat], cats, woe_map)
    X_test_woe[feat] = transform_with_bins(test_df[feat], cats, woe_map)

  iv_summary = pd.DataFrame(iv_records).sort_values(by="information_value", ascending=False)

  # Entrenar Regresión Logística sobre variables transformadas a WoE
  clf = LogisticRegression(solver="lbfgs", random_state=42)
  clf.fit(X_train_woe, train_df["default"])

  test_pd = clf.predict_proba(X_test_woe)[:, 1]
  test_df["pred_pd"] = test_pd
  test_df["credit_score"] = probability_to_score(test_pd)

  roc_auc = roc_auc_score(test_df["default"], test_pd)
  gini = 2.0 * roc_auc - 1.0

  # Calcular estadístico Kolmogorov-Smirnov (KS)
  fpr, tpr, _ = roc_curve(test_df["default"], test_pd)
  ks_stat = float(np.max(tpr - fpr))

  print("=== Regulatory Credit Risk Scorecard Report ===")
  print(f"Test Default Rate: {test_df['default'].mean()*100:.2f}%")
  print(f"ROC-AUC: {roc_auc:.4f} | Gini Coefficient: {gini:.4f} | KS Statistic: {ks_stat:.4f}")
  print("\nInformation Value (IV) Feature Ranking:\n")
  print(iv_summary.to_string(index=False))

  # Generar gráfico triple: IV Ranking + KS Cumulative Separation + Score Distribution
  fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=150)

  # Panel 1: Information Value (IV)
  iv_plot = iv_summary.iloc[::-1]
  axes[0].barh(iv_plot["feature"], iv_plot["information_value"], color="#1d4ed8")
  axes[0].axvline(0.30, color="#16a34a", linestyle="--", linewidth=1.2, label="Strong Predictor (IV ≥ 0.30)")
  axes[0].axvline(0.10, color="#d97706", linestyle=":", linewidth=1.2, label="Medium Predictor (IV ≥ 0.10)")
  axes[0].set_xlabel("Information Value (IV)")
  axes[0].set_title("1. Predictive Power (IV Ranking)", fontsize=11, fontweight="bold")
  axes[0].grid(axis="x", linestyle="--", alpha=0.35)
  axes[0].legend(fontsize=8)

  # Panel 2: Curvas acumuladas Good vs. Bad (KS Statistic)
  sorted_df = test_df.sort_values(by="credit_score").reset_index(drop=True)
  cum_bad = np.cumsum(sorted_df["default"]) / sorted_df["default"].sum()
  cum_good = np.cumsum(1 - sorted_df["default"]) / (1 - sorted_df["default"]).sum()
  ks_idx = int(np.argmax(np.abs(cum_bad - cum_good)))

  axes[1].plot(sorted_df["credit_score"], cum_bad * 100, label="Cumulative Bad (Defaults)", color="#dc2626", linewidth=2)
  axes[1].plot(sorted_df["credit_score"], cum_good * 100, label="Cumulative Good (Non-Defaults)", color="#16a34a", linewidth=2)
  axes[1].vlines(
      sorted_df.loc[ks_idx, "credit_score"],
      cum_good.iloc[ks_idx] * 100,
      cum_bad.iloc[ks_idx] * 100,
      color="#0f172a",
      linestyle="--",
      linewidth=1.8,
      label=f"Max KS = {ks_stat*100:.1f}%",
  )
  axes[1].set_xlabel("Credit Score (300 - 850)")
  axes[1].set_ylabel("Cumulative Population (%)")
  axes[1].set_title("2. Kolmogorov-Smirnov (KS) Separation", fontsize=11, fontweight="bold")
  axes[1].grid(True, linestyle="--", alpha=0.35)
  axes[1].legend(fontsize=8.5)

  # Panel 3: Distribución de Puntajes Crediticios (Good vs. Bad)
  good_scores = test_df[test_df["default"] == 0]["credit_score"]
  bad_scores = test_df[test_df["default"] == 1]["credit_score"]
  axes[2].hist(good_scores, bins=25, alpha=0.65, density=True, color="#2563eb", label="Good Payers")
  axes[2].hist(bad_scores, bins=25, alpha=0.65, density=True, color="#ef4444", label="Defaulted")
  axes[2].set_xlabel("Scaled Credit Score")
  axes[2].set_ylabel("Density")
  axes[2].set_title("3. Scorecard Distribution by Outcome", fontsize=11, fontweight="bold")
  axes[2].grid(True, linestyle="--", alpha=0.35)
  axes[2].legend(fontsize=8.5)

  plt.tight_layout()
  plt.savefig("credit_scorecard_report.png")
  print("\nScorecard report saved as: credit_scorecard_report.png")


if __name__ == "__main__":
  run_credit_scorecard_pipeline()
