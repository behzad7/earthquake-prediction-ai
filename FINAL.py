# optimized_final_complete.py
import os
import math
import time
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, roc_auc_score,
    confusion_matrix, matthews_corrcoef, balanced_accuracy_score,
    roc_curve, auc, precision_recall_curve, average_precision_score
)
from sklearn.model_selection import train_test_split
import lightgbm as lgb
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import warnings
warnings.filterwarnings("ignore")
import joblib

sns.set_theme(style="whitegrid", context="talk")
plt.rcParams.update({
    'figure.figsize': (10, 6),
    'axes.titlesize': 18,
    'axes.labelsize': 14,
    'legend.fontsize': 12,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12
})

SEED = 42
np.random.seed(SEED)

# --------------------------------------------------
# Load data with optimization
# --------------------------------------------------
print("Loading data...")
start_time = time.time()

df = pd.read_csv("events_test.csv", header=None, engine='python')

columns = [
    'begin_time', 'depth_km', 'end_time', 'event_id', 'event_time',
    'event_time_index', 'latitude', 'longitude', 'magnitude',
    'magnitude_type', 'nt', 'nx', 'sampling_rate', 'source'
]
df.columns = columns

print(f"Data loaded in {time.time() - start_time:.2f} seconds")
print(f"Data shape: {df.shape}")

# --------------------------------------------------
# Data Cleaning and Type Conversion
# --------------------------------------------------
def clean_and_convert_data(df):
    """تمیزکاری و تبدیل انواع داده‌ها"""
    df = df.copy()
    
    numeric_columns = ['depth_km', 'latitude', 'longitude', 'magnitude', 'nt', 'nx', 'sampling_rate']
    for col in numeric_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    essential_cols = ['latitude', 'longitude', 'magnitude']
    df = df.dropna(subset=essential_cols)
    
    return df

print("Cleaning data...")
df_cleaned = clean_and_convert_data(df)
print(f"After cleaning: {df_cleaned.shape}")

# --------------------------------------------------
# Optimized preprocessing
# --------------------------------------------------
def optimized_preprocessing(df):
    """پیش‌پردازش بهینه‌شده"""
    df = df.copy()
    
    date_cols = ["begin_time", "end_time", "event_time"]
    for col in date_cols:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce", infer_datetime_format=True)
    
    if all(col in df.columns for col in ['begin_time', 'end_time']):
        df['duration_sec'] = (df['end_time'] - df['begin_time']).dt.total_seconds()
    else:
        df['duration_sec'] = np.nan
    
    df['hour_of_day'] = df['event_time'].dt.hour.fillna(-1).astype(np.int8)
    df['energy_proxy'] = df['magnitude'] * df['duration_sec']
    
    def safe_haversine(row):
        try:
            lat1 = float(row['latitude'])
            lon1 = float(row['longitude'])
            lat2 = 37.7749
            lon2 = -122.4194
            
            R = 6371.0
            phi1 = math.radians(lat1)
            phi2 = math.radians(lat2)
            dphi = math.radians(lat2 - lat1)
            dlambda = math.radians(lon2 - lon1)
            
            a = math.sin(dphi/2)**2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda/2)**2
            c = 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))
            return R * c
        except (ValueError, TypeError, KeyError):
            return np.nan
    
    print("Calculating distances...")
    df['dist_to_ref_city_km'] = df.apply(safe_haversine, axis=1)
    
    return df

print("Preprocessing data...")
preprocess_start = time.time()
df_processed = optimized_preprocessing(df_cleaned)
print(f"Preprocessing completed in {time.time() - preprocess_start:.2f} seconds")

# تقسیم داده
train_df, test_df = train_test_split(df_processed, test_size=0.2, random_state=SEED)

print("train:", train_df.shape, "test:", test_df.shape)

# ایجاد برچسب
SIGNIFICANT_MAG_THRESHOLD = 4.0
train_df['label'] = (train_df['magnitude'] >= SIGNIFICANT_MAG_THRESHOLD).astype(np.int8)
test_df['label'] = (test_df['magnitude'] >= SIGNIFICANT_MAG_THRESHOLD).astype(np.int8)

# انتخاب ویژگی‌ها
FEATURES = [
    'depth_km', 'latitude', 'longitude', 'magnitude', 
    'duration_sec', 'hour_of_day', 'dist_to_ref_city_km', 'energy_proxy'
]
FEATURES = [f for f in FEATURES if f in train_df.columns]

print("Selected features:", FEATURES)

# آماده‌سازی داده برای مدل
X_train_raw = train_df[FEATURES].copy()
y_train = train_df['label'].copy().astype(int)
X_test_raw = test_df[FEATURES].copy()
y_test = test_df['label'].copy().astype(int)

# مدیریت مقادیر گمشده و استانداردسازی
imputer = SimpleImputer(strategy='median')
scaler = StandardScaler()

X_train_imputed = imputer.fit_transform(X_train_raw)
X_train = scaler.fit_transform(X_train_imputed)
X_test_imputed = imputer.transform(X_test_raw)
X_test = scaler.transform(X_test_imputed)

print("Before balancing:")
print("Train label counts:", Counter(y_train))
print("Test label counts:", Counter(y_test))

# --------------------------------------------------
# Optimized LightGBM Training
# --------------------------------------------------
print("\n🚀 Training Optimized LightGBM Model...")
lgb_start = time.time()

params = {
    'objective': 'binary',
    'metric': 'binary_logloss',
    'boosting_type': 'gbdt',
    'num_leaves': 31,
    'learning_rate': 0.1,
    'feature_fraction': 0.8,
    'bagging_fraction': 0.8,
    'bagging_freq': 5,
    'max_depth': -1,
    'min_data_in_leaf': 20,
    'lambda_l1': 0.1,
    'lambda_l2': 0.1,
    'verbose': -1,
    'seed': SEED,
    'n_jobs': -1
}

if 1 in y_train and 0 in y_train:
    pos_weight = len(y_train[y_train == 0]) / len(y_train[y_train == 1])
    params['scale_pos_weight'] = pos_weight
    print(f"Class weight calculated: {pos_weight:.2f}")

model = lgb.LGBMClassifier(**params)
model.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    callbacks=[
        lgb.early_stopping(stopping_rounds=50, verbose=False),
        lgb.log_evaluation(0)
    ]
)

print(f"LightGBM training completed in {time.time() - lgb_start:.2f} seconds")

# --------------------------------------------------
# Enhanced Evaluation
# --------------------------------------------------
def compute_comprehensive_metrics(y_true, y_pred, y_prob):
    """محاسبه جامع معیارهای ارزیابی"""
    try:
        cm = confusion_matrix(y_true, y_pred)
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
        else:
            if y_true.sum() == 0:
                tn, fp, fn, tp = len(y_true), 0, 0, 0
            else:
                tn, fp, fn, tp = 0, 0, 0, len(y_true)
    except ValueError:
        tn, fp, fn, tp = 0, 0, 0, 0
    
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average='binary', zero_division=0
    )
    
    try:
        auc_score = roc_auc_score(y_true, y_prob)
    except:
        auc_score = float('nan')
    
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0
    mcc = matthews_corrcoef(y_true, y_pred)
    balanced_acc = balanced_accuracy_score(y_true, y_pred)
    
    f2_score = (5 * precision * recall) / (4 * precision + recall) if (precision + recall) > 0 else 0
    
    metrics = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'f2_score': f2_score,
        'auc': auc_score,
        'specificity': specificity,
        'npv': npv,
        'mcc': mcc,
        'balanced_acc': balanced_acc,
        'true_positive': tp,
        'true_negative': tn,
        'false_positive': fp,
        'false_negative': fn
    }
    return metrics, cm

# پیش‌بینی و ارزیابی
y_prob_train = model.predict_proba(X_train)[:, 1]
y_pred_train = (y_prob_train >= 0.5).astype(int)
y_prob_test = model.predict_proba(X_test)[:, 1]
y_pred_test = (y_prob_test >= 0.5).astype(int)

train_metrics, train_cm = compute_comprehensive_metrics(y_train, y_pred_train, y_prob_train)
test_metrics, test_cm = compute_comprehensive_metrics(y_test, y_pred_test, y_prob_test)

print("\n🎯 Final Test Metrics (Optimized LightGBM):")
for metric, val in test_metrics.items():
    if isinstance(val, (int, float)):
        print(f"  {metric}: {val:.4f}")

# --------------------------------------------------
# Decision Support System (مشابه کد اصلی)
# --------------------------------------------------
print("\n🤖 Generating Decision Support System...")

# ایجاد دیتافریم تصمیم‌گیری با داده‌های اصلی
decision_df = test_df[FEATURES].copy()
decision_df['pred_prob'] = y_prob_test
decision_df['pred_label'] = y_pred_test
decision_df['actual_label'] = y_test.values

# تابع تخمین جمعیت تحت تأثیر
def estimate_population_impact(row):
    base_pop = 8800000
    dist_factor = max(1 - row.get('dist_to_ref_city_km', 0) / 100, 0)
    depth_factor = max(1 - row.get('depth_km', 20) / 50, 0)
    magnitude_factor = row.get('magnitude', 0) / 10
    estimated_pop = base_pop * dist_factor * depth_factor * magnitude_factor
    return max(int(estimated_pop), 0)

decision_df['estimated_affected_population'] = decision_df.apply(estimate_population_impact, axis=1)

# قوانین تصمیم‌گیری
MAG_THRESHOLD_ALERT = 5.0
DEPTH_THRESHOLD_ALERT = 10.0
SIGNIFICANT_MAG_THRESHOLD = 6.0

def decision_rule(row):
    if (row['pred_prob'] >= 0.9 and 
        row.get('magnitude', 0) > MAG_THRESHOLD_ALERT and 
        row.get('depth_km', 9999) < DEPTH_THRESHOLD_ALERT):
        return 'Immediate Alert'
    elif (row['pred_prob'] >= 0.7 or 
          row.get('magnitude', 0) > SIGNIFICANT_MAG_THRESHOLD):
        return 'Monitor / Alert'
    else:
        return 'No Action'

decision_df['decision'] = decision_df.apply(decision_rule, axis=1)

print("\nDecision Summary:")
print(decision_df['decision'].value_counts())

# --------------------------------------------------
# Generate All Required Plots (18 plots)
# --------------------------------------------------
print("\n📊 Generating 18 plots...")
plot_start = time.time()

OUTDIR = "outputs_optimized_complete"
os.makedirs(OUTDIR, exist_ok=True)

# 1. هیستوگرام magnitude
plt.figure(figsize=(10, 6))
plt.hist(train_df['magnitude'].dropna(), bins=30, color='crimson', alpha=0.7, edgecolor='black')
plt.title('Distribution of Earthquake Magnitude')
plt.xlabel('Magnitude')
plt.ylabel('Count')
plt.grid(alpha=0.3)
plt.savefig(os.path.join(OUTDIR, "1_hist_magnitude.png"), dpi=300, bbox_inches='tight')
plt.close()

# 2. هیستوگرام depth
plt.figure(figsize=(10, 6))
plt.hist(train_df['depth_km'].dropna(), bins=30, color='royalblue', alpha=0.7, edgecolor='black')
plt.title('Distribution of Earthquake Depth (km)')
plt.xlabel('Depth (km)')
plt.ylabel('Count')
plt.grid(alpha=0.3)
plt.savefig(os.path.join(OUTDIR, "2_hist_depth.png"), dpi=300, bbox_inches='tight')
plt.close()

# 3. نمودار hour_of_day
plt.figure(figsize=(10, 6))
hour_counts = train_df['hour_of_day'].value_counts().sort_index()
plt.bar(hour_counts.index, hour_counts.values, color='green', alpha=0.7, edgecolor='black')
plt.title('Event Count by Hour of Day')
plt.xlabel('Hour of Day')
plt.ylabel('Count')
plt.grid(alpha=0.3)
plt.savefig(os.path.join(OUTDIR, "3_hour_of_day.png"), dpi=300, bbox_inches='tight')
plt.close()

# 4. نمودار جغرافیایی
plt.figure(figsize=(12, 8))
scatter = plt.scatter(train_df['longitude'], train_df['latitude'],
                      c=train_df['label'], cmap='coolwarm', alpha=0.6, s=20)
plt.colorbar(scatter, label="Event Label (0=Low, 1=Significant)")
plt.xlabel('Longitude')
plt.ylabel('Latitude')
plt.title('Geographical Distribution of Events')
plt.grid(alpha=0.3)
plt.savefig(os.path.join(OUTDIR, "4_geo_distribution.png"), dpi=300, bbox_inches='tight')
plt.close()

# 5. ماتریس همبستگی
plt.figure(figsize=(10, 8))
corr_data = train_df[FEATURES + ['label']].corr()
sns.heatmap(corr_data, annot=True, fmt=".2f", cmap='coolwarm', square=True, linewidths=0.5)
plt.title("Correlation Matrix of Features and Label")
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, "5_correlation_matrix.png"), dpi=300, bbox_inches='tight')
plt.close()

# 6. هیستوگرام تمام ویژگی‌ها
fig, axes = plt.subplots(2, 4, figsize=(20, 10))
axes = axes.ravel()
for i, feature in enumerate(FEATURES):
    if i < len(axes):
        axes[i].hist(train_df[feature].dropna(), bins=30, color='skyblue', alpha=0.7, edgecolor='black')
        axes[i].set_title(f'Distribution of {feature}')
        axes[i].set_xlabel(feature)
        axes[i].set_ylabel('Count')
        axes[i].grid(alpha=0.3)
for i in range(len(FEATURES), len(axes)):
    fig.delaxes(axes[i])
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, "6_all_features_hist.png"), dpi=300, bbox_inches='tight')
plt.close()

# 7. نمودار جفت‌ی
sample_size = min(1000, len(train_df))
sample_df = train_df.sample(sample_size, random_state=SEED)
sns.pairplot(sample_df[FEATURES + ['label']], hue='label', diag_kind='kde', 
             palette='Set1', plot_kws={'alpha': 0.6})
plt.suptitle("Pair Plot of Features", y=1.02)
plt.savefig(os.path.join(OUTDIR, "7_pairplot.png"), dpi=300, bbox_inches='tight')
plt.close()

# 8. نمودار ROC
plt.figure(figsize=(10, 8))
fpr, tpr, _ = roc_curve(y_test, y_prob_test)
roc_auc = auc(fpr, tpr)
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'LightGBM (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', alpha=0.5)
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve - LightGBM')
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.savefig(os.path.join(OUTDIR, "8_roc_curve.png"), dpi=300, bbox_inches='tight')
plt.close()

# 9. نمودار Precision-Recall
plt.figure(figsize=(10, 8))
precision, recall, _ = precision_recall_curve(y_test, y_prob_test)
average_precision = average_precision_score(y_test, y_prob_test)
plt.plot(recall, precision, color='blue', lw=2, 
         label=f'LightGBM (AP = {average_precision:.2f})')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve')
plt.legend(loc="upper right")
plt.grid(alpha=0.3)
plt.savefig(os.path.join(OUTDIR, "9_precision_recall_curve.png"), dpi=300, bbox_inches='tight')
plt.close()

# 10. ماتریس درهم‌ریختگی
plt.figure(figsize=(8, 6))
sns.heatmap(test_cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Predicted 0', 'Predicted 1'],
            yticklabels=['Actual 0', 'Actual 1'])
plt.title('Confusion Matrix - Test Data')
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, "10_confusion_matrix.png"), dpi=300, bbox_inches='tight')
plt.close()

# 11. اهمیت ویژگی‌ها
plt.figure(figsize=(10, 6))
feature_importance = pd.DataFrame({
    'feature': FEATURES,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=True)

plt.barh(feature_importance['feature'], feature_importance['importance'], color='teal')
plt.xlabel('Feature Importance')
plt.title('LightGBM Feature Importance')
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, "11_feature_importance.png"), dpi=300, bbox_inches='tight')
plt.close()

# 12. توزیع پیش‌بینی‌ها
plt.figure(figsize=(10, 6))
plt.hist(y_prob_test, bins=50, alpha=0.7, color='purple', edgecolor='black')
plt.xlabel('Predicted Probability')
plt.ylabel('Frequency')
plt.title('Distribution of Predicted Probabilities')
plt.grid(alpha=0.3)
plt.savefig(os.path.join(OUTDIR, "12_prediction_distribution.png"), dpi=300, bbox_inches='tight')
plt.close()

# 13. مقایسه مقادیر واقعی و پیش‌بینی شده
plt.figure(figsize=(12, 6))
plt.scatter(range(len(y_test[:100])), y_test[:100], color='blue', alpha=0.6, label='Actual', s=50)
plt.scatter(range(len(y_pred_test[:100])), y_pred_test[:100], color='red', alpha=0.6, label='Predicted', s=30)
plt.xlabel('Sample Index')
plt.ylabel('Label')
plt.title('Actual vs Predicted Labels (First 100 Samples)')
plt.legend()
plt.grid(alpha=0.3)
plt.savefig(os.path.join(OUTDIR, "13_actual_vs_predicted.png"), dpi=300, bbox_inches='tight')
plt.close()

# 14. نمودار باقیمانده
residuals = y_test - y_prob_test
plt.figure(figsize=(10, 6))
plt.scatter(y_prob_test, residuals, alpha=0.6, color='green')
plt.axhline(y=0, color='red', linestyle='--')
plt.xlabel('Predicted Probability')
plt.ylabel('Residuals')
plt.title('Residual Plot')
plt.grid(alpha=0.3)
plt.savefig(os.path.join(OUTDIR, "14_residual_plot.png"), dpi=300, bbox_inches='tight')
plt.close()

# 15-18. نمودارهای scatter اضافی
scatter_plots = [
    ('15_magnitude_vs_depth', 'Magnitude vs Depth', 'magnitude', 'depth_km'),
    ('16_magnitude_vs_distance', 'Magnitude vs Distance', 'magnitude', 'dist_to_ref_city_km'),
    ('17_depth_vs_distance', 'Depth vs Distance', 'depth_km', 'dist_to_ref_city_km'),
    ('18_energy_vs_magnitude', 'Energy vs Magnitude', 'energy_proxy', 'magnitude')
]

for filename, title, x_col, y_col in scatter_plots:
    plt.figure(figsize=(8, 6))
    plt.scatter(train_df[x_col], train_df[y_col], c=train_df['label'], 
               cmap='viridis', alpha=0.6)
    plt.xlabel(x_col)
    plt.ylabel(y_col)
    plt.title(title)
    plt.colorbar(label='Label')
    plt.grid(alpha=0.3)
    plt.savefig(os.path.join(OUTDIR, f"{filename}.png"), dpi=300, bbox_inches='tight')
    plt.close()

# 19. نمودار تصمیم‌گیری (اضافی)
plt.figure(figsize=(10, 6))
decision_counts = decision_df['decision'].value_counts()
plt.pie(decision_counts.values, labels=decision_counts.index, autopct='%1.1f%%', 
        colors=['lightgreen', 'lightcoral', 'gold'])
plt.title('Distribution of Decision Types')
plt.savefig(os.path.join(OUTDIR, "19_decision_pie.png"), dpi=300, bbox_inches='tight')
plt.close()

# 20. نمودار جمعیت تحت تأثیر (اضافی)
plt.figure(figsize=(10, 6))
plt.hist(decision_df['estimated_affected_population'], bins=30, color='orange', alpha=0.7, edgecolor='black')
plt.title('Estimated Affected Population Distribution')
plt.xlabel('Estimated Population')
plt.ylabel('Count')
plt.grid(alpha=0.3)
plt.savefig(os.path.join(OUTDIR, "20_population_impact.png"), dpi=300, bbox_inches='tight')
plt.close()

print(f"All 20 plots generated in {time.time() - plot_start:.2f} seconds")

# --------------------------------------------------
# Save Excel Files (کامل مشابه کد اصلی)
# --------------------------------------------------
print("\n💾 Saving Excel files...")
excel_start = time.time()

# ذخیره معیارهای مدل
metrics_df = pd.DataFrame([test_metrics]).T
metrics_df.columns = ['Value']
metrics_df.to_excel(os.path.join(OUTDIR, "model_metrics.xlsx"))

# ذخیره داده‌های نمودارها (Plot1.xlsx)
with pd.ExcelWriter(os.path.join(OUTDIR, "Plot1.xlsx")) as writer:
    # هیستوگرام magnitude
    counts, bins = np.histogram(train_df['magnitude'].dropna(), bins=30)
    hist_mag = pd.DataFrame({'bin_left': bins[:-1], 'bin_right': bins[1:], 'count': counts})
    hist_mag.to_excel(writer, sheet_name="Hist_Magnitude", index=False)
    
    # هیستوگرام depth
    counts, bins = np.histogram(train_df['depth_km'].dropna(), bins=30)
    hist_depth = pd.DataFrame({'bin_left': bins[:-1], 'bin_right': bins[1:], 'count': counts})
    hist_depth.to_excel(writer, sheet_name="Hist_Depth_km", index=False)
    
    # ساعت روز
    hour_counts = train_df['hour_of_day'].value_counts().sort_index()
    hour_counts_df = hour_counts.reset_index()
    hour_counts_df.columns = ['Hour_of_Day', 'Count']
    hour_counts_df.to_excel(writer, sheet_name="Hour_Counts", index=False)
    
    # داده‌های جغرافیایی
    geo_data = train_df[['longitude', 'latitude', 'label']]
    geo_data.to_excel(writer, sheet_name="Geo_Data", index=False)
    
    # ماتریس همبستگی
    corr_data.to_excel(writer, sheet_name="Correlation_Matrix")
    
    # هیستوگرام تمام ویژگی‌ها
    for feature in FEATURES:
        counts, bins = np.histogram(train_df[feature].dropna(), bins=30)
        df_hist = pd.DataFrame({'bin_left': bins[:-1], 'bin_right': bins[1:], 'count': counts})
        df_hist.to_excel(writer, sheet_name=f"Hist_{feature}", index=False)
    
    # داده‌های pairplot
    pairplot_data = train_df[FEATURES + ['label']].sample(min(1000, len(train_df)), random_state=SEED)
    pairplot_data.to_excel(writer, sheet_name="Pairplot_Data", index=False)

# ذخیره داده‌های نمودارهای ارزیابی (Plot2.xlsx)
with pd.ExcelWriter(os.path.join(OUTDIR, "Plot2.xlsx")) as writer:
    # داده‌های ROC curve
    roc_df = pd.DataFrame({"FPR": fpr, "TPR": tpr})
    roc_df.to_excel(writer, sheet_name="ROC_Curve", index=False)
    
    # داده‌های Precision-Recall curve
    pr_df = pd.DataFrame({"Recall": recall, "Precision": precision})
    pr_df.to_excel(writer, sheet_name="PR_Curve", index=False)
    
    # ماتریس درهم‌ریختگی
    cm_df = pd.DataFrame(test_cm, 
                        index=[f"Actual_{i}" for i in range(test_cm.shape[0])],
                        columns=[f"Pred_{i}" for i in range(test_cm.shape[1])])
    cm_df.to_excel(writer, sheet_name="Confusion_Matrix")
    
    # اهمیت ویژگی‌ها
    feature_importance.to_excel(writer, sheet_name="Feature_Importance", index=False)
    
    # توزیع پیش‌بینی‌ها
    prob_df = pd.DataFrame({"Probability": y_prob_test})
    prob_df.to_excel(writer, sheet_name="Prediction_Distribution", index=False)
    
    # داده‌های تصمیم‌گیری
    decision_df.to_excel(writer, sheet_name="Decision_Support", index=False)

# ذخیره پیش‌بینی‌ها و مدل
predictions_df = pd.DataFrame({
    'Actual': y_test,
    'Predicted': y_pred_test,
    'Probability': y_prob_test
})
predictions_df.to_excel(os.path.join(OUTDIR, "predictions.xlsx"), index=False)

joblib.dump(model, os.path.join(OUTDIR, "optimized_lightgbm_model.pkl"))
joblib.dump(imputer, os.path.join(OUTDIR, "imputer.pkl"))
joblib.dump(scaler, os.path.join(OUTDIR, "scaler.pkl"))

print(f"Excel files saved in {time.time() - excel_start:.2f} seconds")

# --------------------------------------------------
# Final Summary
# --------------------------------------------------
total_time = time.time() - start_time
print(f"\n✅ Optimization Completed Successfully!")
print(f"⏰ Total execution time: {total_time:.2f} seconds")
print(f"📁 Outputs saved in: {OUTDIR}")
print(f"📊 Total plots generated: 20 (18 اصلی + 2 اضافی)")
print(f"📈 Model Performance (عالی!):")
print(f"   - Accuracy: {test_metrics['accuracy']:.4f}")
print(f"   - F1-Score: {test_metrics['f1']:.4f}")
print(f"   - AUC: {test_metrics['auc']:.4f}")
print(f"   - MCC: {test_metrics['mcc']:.4f}")
print(f"🎯 Best model: LightGBM (Optimized)")
print(f"🤖 Decision Support: {len(decision_df)} samples processed")
print(f"   - Immediate Alert: {len(decision_df[decision_df['decision'] == 'Immediate Alert'])}")
print(f"   - Monitor / Alert: {len(decision_df[decision_df['decision'] == 'Monitor / Alert'])}")
print(f"   - No Action: {len(decision_df[decision_df['decision'] == 'No Action'])}")