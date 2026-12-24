import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================
# این کد فرض می‌کنه شما همون pipeline قبلی (aml_graph_features_ensemble.py)
# رو تا مرحله‌ی ساخت feature_df اجرا کرده‌اید (یعنی همون دیتافریمی که شامل
# فیچرهای اصلی + فیچرهای گراف مرحله‌ی اول + فیچرهای عمیق‌تر گراف مرحله‌ی
# دوم است). این اسکریپت را مستقیماً بعد از بخش "Final Feature Assembly &
# Cleaning" (یعنی بعد از ساخته شدن feature_df) در همان اسکریپت اجرا کنید،
# یا feature_df را قبلاً به csv ذخیره کرده و اینجا load کنید.
# ============================================================

# اگر feature_df از قبل در حافظه موجود است (در ادامه‌ی همان اسکریپت)،
# این خط را کامنت کنید و مستقیم از متغیر feature_df استفاده کنید.
# در غیر این صورت، اگر آن را ذخیره کرده‌اید:
# feature_df = pd.read_csv("feature_df_with_graph_features.csv")

# لیست فیچرهای مهندسی‌شده در دو مرحله‌ی اخیر (برای برجسته کردن در نمودار)
engineered_cols = [
    'from_acct_out_degree', 'to_acct_in_degree',
    'from_acct_cum_amount_sent', 'to_acct_cum_amount_received',
    'from_acct_in_out_ratio', 'to_acct_in_out_ratio', 'txn_amount_ratio',
    'from_acct_fraud_rate_so_far', 'to_acct_fraud_rate_so_far',
    'is_cross_bank', 'from_acct_txn_count_1h',
    'from_acct_fan_out', 'to_acct_fan_in',
    'from_acct_pass_through_gap_hours', 'is_fast_pass_through',
]

target_col = 'Is Laundering' if 'Is Laundering' in feature_df.columns else 'isLaundering'

# فقط ستون‌های فیچرهای مهندسی‌شده + خود target را برای خوانایی بهتر نگه می‌داریم
# (اگر می‌خواهید همبستگی همه‌ی فیچرها را ببینید، خط زیر را با
#  cols_for_corr = feature_df.columns.tolist()  جایگزین کنید)
cols_for_corr = [c for c in engineered_cols if c in feature_df.columns] + [target_col]

corr_df = feature_df[cols_for_corr].copy()

# جایگزینی inf/-inf و NaN احتمالی قبل از محاسبه‌ی همبستگی
corr_df = corr_df.replace([np.inf, -np.inf], np.nan).fillna(0)

# ماتریس همبستگی (پیرسون)
corr_matrix = corr_df.corr()

# ============================================================
# رسم Heatmap کامل (همه‌ی فیچرهای مهندسی‌شده در برابر هم)
# ============================================================
plt.figure(figsize=(12, 10))
sns.heatmap(
    corr_matrix,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    square=True,
    linewidths=0.5,
    cbar_kws={"shrink": 0.8},
)
plt.title(
    "همبستگی بین فیچرهای مهندسی‌شده (گراف تراکنش) و لیبل پولشویی",
    fontsize=13,
)
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig("correlation_heatmap_engineered_features.png", dpi=150)
print("Heatmap کامل ذخیره شد: correlation_heatmap_engineered_features.png")
plt.show()

# ============================================================
# رسم نمودار میله‌ای جداگانه: همبستگی هر فیچر با target
# (خواناتر برای گزارش چون فقط یک ستون از ماتریس بالا را نشان می‌دهد)
# ============================================================
target_corr = corr_matrix[target_col].drop(target_col).sort_values(key=abs, ascending=False)

plt.figure(figsize=(10, 6))
colors = ['#d62728' if v < 0 else '#2ca02c' for v in target_corr.values]
plt.barh(target_corr.index[::-1], target_corr.values[::-1], color=colors[::-1])
plt.axvline(0, color='black', linewidth=0.8)
plt.xlabel("ضریب همبستگی پیرسون با Is Laundering")
plt.title("همبستگی فیچرهای مهندسی‌شده با لیبل پولشویی (مرتب‌شده بر اساس قدرت همبستگی)")
plt.grid(True, axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig("correlation_with_target_engineered_features.png", dpi=150)
print("نمودار همبستگی با target ذخیره شد: correlation_with_target_engineered_features.png")
plt.show()

# چاپ جدول خلاصه هم برای گزارش
print("\nهمبستگی هر فیچر مهندسی‌شده با Is Laundering (مرتب‌شده):")
print(target_corr.to_string())
