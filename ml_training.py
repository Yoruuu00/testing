import pandas as pd
import numpy as np
import pickle
import json
import os
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings

warnings.filterwarnings('ignore')

# ============================================================================
# KONFIGURASI
# ============================================================================
OUTPUT_PATH = 'output'
MODEL_PATH = os.path.join(OUTPUT_PATH, 'models')
os.makedirs(MODEL_PATH, exist_ok=True)

DATA_FILE = os.path.join(OUTPUT_PATH, 'ML_Dataset_Enriched_Google.csv')

def check_data_leakage(df):
    """Deteksi data leakage sebelum training"""
    print("\n🔍 CHECKING DATA LEAKAGE...")
    
    leakage_found = False
    
    # Check 1: Item_Price vs Total_Amount
    if 'Item_Price' in df.columns and 'Total_Amount' in df.columns:
        corr = df[['Item_Price', 'Total_Amount']].corr().iloc[0, 1]
        print(f"   Korelasi Item_Price ↔ Total_Amount: {corr:.4f}")
        
        if corr > 0.85:
            print(f"   🚨 DATA LEAKAGE DETECTED!")
            print(f"   ⚠️  Total_Amount sangat bergantung pada Item_Price")
            print(f"   ✅ SOLUSI: SEMUA fitur berbasis Item_Price akan DIHAPUS")
            leakage_found = True
        else:
            print(f"   ✓ Korelasi aman")
    
    # Check 2: Quantity
    if 'Quantity' in df.columns:
        print(f"   ✓ Quantity tersedia (akan digunakan)")
    
    return leakage_found

def create_non_leakage_features(df):
    """Feature Engineering TANPA menggunakan Item_Price"""
    print("   🔧 Creating Features (WITHOUT Item_Price)...")
    
    # 1. Quality & Popularity Score
    if 'google_rating_clean' in df.columns and 'google_page_count_clean' in df.columns:
        # Skor kualitas: Rating × log(halaman)
        df['Quality_Score'] = df['google_rating_clean'] * np.log1p(df['google_page_count_clean'])
        
        # Popularity tier berdasarkan rating
        df['Rating_Tier'] = pd.cut(
            df['google_rating_clean'], 
            bins=[0, 3.5, 4.0, 4.5, 5.1],
            labels=[1, 2, 3, 4]
        ).astype(float).fillna(2)
    
    # 2. Book Characteristics
    if 'google_page_count_clean' in df.columns:
        # Kategori panjang buku
        df['Book_Length_Category'] = pd.cut(
            df['google_page_count_clean'],
            bins=[0, 150, 300, 500, 10000],
            labels=[1, 2, 3, 4]  # 1=Tipis, 2=Sedang, 3=Tebal, 4=Sangat Tebal
        ).astype(float).fillna(2)
        
        # Log transformation untuk stabilitas
        df['Page_Count_Log'] = np.log1p(df['google_page_count_clean'])
    
    # 3. Seasonality (Cyclical encoding untuk musim)
    if 'Month' in df.columns:
        df['Month_Sin'] = np.sin(2 * np.pi * df['Month'] / 12)
        df['Month_Cos'] = np.cos(2 * np.pi * df['Month'] / 12)
        
        # Quarter (Q1=Jan-Mar, Q2=Apr-Jun, dll)
        df['Quarter'] = ((df['Month'] - 1) // 3) + 1
    
    # 4. Book Age Features
    if 'Book_Age' in df.columns:
        df['Is_New_Release'] = (df['Book_Age'] <= 1).astype(int)
        df['Is_Recent'] = (df['Book_Age'] <= 3).astype(int)
        df['Is_Classic'] = (df['Book_Age'] > 10).astype(int)
        df['Book_Age_Log'] = np.log1p(df['Book_Age'])
    
    # 5. Category Interactions
    if 'Category_Encoded' in df.columns and 'google_rating_clean' in df.columns:
        df['Category_Quality'] = df['Category_Encoded'] * df['google_rating_clean']
    
    if 'Category_Encoded' in df.columns and 'Book_Age' in df.columns:
        df['Category_Age'] = df['Category_Encoded'] * np.log1p(df['Book_Age'])
    
    # 6. Quantity Features (jika ada)
    if 'Quantity' in df.columns:
        df['Quantity_Log'] = np.log1p(df['Quantity'])
        df['Is_Bulk_Order'] = (df['Quantity'] >= 3).astype(int)
    
    return df

def auto_process_data(df):
    """Processing data dengan anti-leakage"""
    print("\n📊 DATA PREPROCESSING...")
    
    # 1. Bersihkan Nama Kolom
    df.columns = [c.strip().replace(' ', '_').replace('-', '_').replace('(', '').replace(')', '') for c in df.columns]
    print(f"   ✓ Columns cleaned: {len(df.columns)} columns")
    
    # 2. Deteksi Kolom Kategori
    cat_col_source = None
    possible_names = ['Category', 'Category_OLTP', 'category', 'Genre']
    
    for col in possible_names:
        if col in df.columns:
            cat_col_source = col
            break
            
    if cat_col_source is None:
        print("      ⚠️  Kolom Kategori tidak ditemukan. Menggunakan default 'General'.")
        df['Category_Source'] = 'General'
    else:
        df['Category_Source'] = df[cat_col_source]
        print(f"   ✓ Category column found: {cat_col_source}")

    # 3. Gabungkan dengan Kategori Google
    if 'google_categories' in df.columns:
        df['Final_Category'] = df['google_categories'].replace('Unknown', np.nan).fillna(df['Category_Source'])
    else:
        df['Final_Category'] = df['Category_Source']
    
    le = LabelEncoder()
    df['Category_Encoded'] = le.fit_transform(df['Final_Category'].astype(str))
    
    # Simpan encoder
    with open(os.path.join(MODEL_PATH, 'category_encoder.pkl'), 'wb') as f:
        pickle.dump(le, f)

    # 4. Imputasi Data Google
    if 'google_rating' in df.columns:
        mean_rating = df[df['google_rating'] > 0]['google_rating'].mean()
        if pd.isna(mean_rating): mean_rating = 4.0
        df['google_rating_clean'] = df['google_rating'].replace(0, mean_rating)
    else:
        df['google_rating_clean'] = 4.0

    if 'google_page_count' in df.columns:
        mean_pages = df[df['google_page_count'] > 0]['google_page_count'].mean()
        if pd.isna(mean_pages): mean_pages = 250
        df['google_page_count_clean'] = df['google_page_count'].replace(0, mean_pages)
    else:
        df['google_page_count_clean'] = 250

    # 5. Month
    date_cols = [c for c in df.columns if 'date' in c.lower() or 'purchase' in c.lower()]
    if date_cols:
        tgl_col = date_cols[0]
        df[tgl_col] = pd.to_datetime(df[tgl_col], errors='coerce')
        df['Month'] = df[tgl_col].dt.month.fillna(6).astype(int)
    else:
        df['Month'] = 6
            
    # 6. Book Age
    if 'Book_Age' not in df.columns:
        df['Book_Age'] = 5
    
    print(f"   ✓ Basic features prepared")

    return df

def train_models():
    print("\n" + "="*70)
    print(" 🚀 ML TRAINING: ZERO-LEAKAGE VERSION")
    print(" Strategi: TANPA Item_Price - Murni Prediksi Berbasis Karakteristik")
    print("="*70)

    # 1. Load Data
    if not os.path.exists(DATA_FILE):
        print(f"❌ Error: File {DATA_FILE} belum ada!")
        return

    try:
        df = pd.read_csv(DATA_FILE)
        print(f"✓ Data loaded: {len(df)} rows, {len(df.columns)} columns")
    except Exception as e:
        print(f"❌ Error: {e}")
        return

    # 2. Check Data Leakage
    has_leakage = check_data_leakage(df)
    
    # 3. Process Data
    df = auto_process_data(df)
    df = create_non_leakage_features(df)

    # 4. FEATURE SELECTION - ZERO LEAKAGE
    # ❌ TIDAK PAKAI: Item_Price, Price_per_Page, Price_Tier
    # ✅ PAKAI: Karakteristik buku, rating, kategori, musim
    
    features_base = [
        # Category & Genre
        'Category_Encoded',
        'Category_Quality',
        'Category_Age',
        
        # Book Characteristics
        'google_page_count_clean',
        'Page_Count_Log',
        'Book_Length_Category',
        
        # Quality & Popularity
        'google_rating_clean',
        'Rating_Tier',
        'Quality_Score',
        
        # Age & Trend
        'Book_Age',
        'Book_Age_Log',
        'Is_New_Release',
        'Is_Recent',
        'Is_Classic',
        
        # Seasonality
        'Month_Sin',
        'Month_Cos',
        'Quarter',
        
        # Quantity (jika ada)
        'Quantity',
        'Quantity_Log',
        'Is_Bulk_Order'
    ]
    
    # Filter fitur yang ada
    features = [f for f in features_base if f in df.columns]
    
    target_col = 'Total_Amount'

    print(f"\n📋 SELECTED FEATURES ({len(features)}) - ZERO LEAKAGE:")
    print("   🚫 Item_Price: TIDAK DIGUNAKAN")
    print("   🚫 Price_per_Page: TIDAK DIGUNAKAN")
    print("   ✅ Murni karakteristik & konteks buku")
    print()
    for i, f in enumerate(features, 1):
        print(f"   {i:2d}. {f}")
    
    # 5. Clean Data
    df_clean = df.dropna(subset=features + [target_col]).copy()
    print(f"\n✓ Clean data: {len(df_clean)} rows (dropped {len(df) - len(df_clean)} rows)")
    
    X = df_clean[features]
    y_original = df_clean[target_col]

    # Statistik target
    print(f"\n📊 TARGET STATISTICS:")
    print(f"   Mean: Rp {y_original.mean():,.0f}")
    print(f"   Median: Rp {y_original.median():,.0f}")
    print(f"   Std: Rp {y_original.std():,.0f}")
    print(f"   Min: Rp {y_original.min():,.0f}")
    print(f"   Max: Rp {y_original.max():,.0f}")

    # 6. Log Transformation
    y_log = np.log1p(y_original)
    print("✓ Target transformed using Log1p")

    # 7. Train-Test Split
    X_train, X_test, y_train_log, y_test_log = train_test_split(
        X, y_log, test_size=0.2, random_state=42
    )
    
    # 8. Feature Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    with open(os.path.join(MODEL_PATH, 'feature_scaler.pkl'), 'wb') as f:
        pickle.dump(scaler, f)
    
    print("✓ Features scaled using StandardScaler")

    # 9. MODEL TRAINING
    models = {
        "Ridge Regression": Ridge(alpha=1.0, random_state=42),
        "Random Forest": RandomForestRegressor(
            n_estimators=150,
            max_depth=10,
            min_samples_split=10,
            min_samples_leaf=5,
            max_features='sqrt',
            random_state=42
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=150,
            max_depth=5,
            learning_rate=0.05,
            min_samples_split=10,
            min_samples_leaf=5,
            subsample=0.8,
            random_state=42
        )
    }

    results = {}
    best_model_name = ""
    best_score = -999
    best_model = None

    print("\n" + "="*70)
    print("🎯 MODEL TRAINING & VALIDATION")
    print("="*70)

    for name, model in models.items():
        print(f"\n--- {name} ---")
        
        # A. Cross-Validation
        cv_scores = cross_val_score(
            model, X_train_scaled, y_train_log, 
            cv=5, scoring='r2'
        )
        cv_mean = cv_scores.mean()
        cv_std = cv_scores.std()
        
        print(f"   📊 CV Scores: {cv_scores}")
        print(f"   📊 CV Mean: {cv_mean:.4f} (±{cv_std:.4f})")
        
        # B. Train Model
        model.fit(X_train_scaled, y_train_log)
        
        # C. Predictions
        y_pred_log = model.predict(X_test_scaled)
        y_pred_real = np.expm1(y_pred_log)
        y_test_real = np.expm1(y_test_log)
        
        # D. Metrics
        mae = mean_absolute_error(y_test_real, y_pred_real)
        rmse = np.sqrt(mean_squared_error(y_test_real, y_pred_real))
        r2 = r2_score(y_test_real, y_pred_real)
        
        # E. Overfitting Check
        train_pred_log = model.predict(X_train_scaled)
        train_pred_real = np.expm1(train_pred_log)
        train_real = np.expm1(y_train_log)
        r2_train = r2_score(train_real, train_pred_real)
        
        overfitting_gap = r2_train - r2
        
        print(f"   📈 R² Train: {r2_train:.4f}")
        print(f"   📉 R² Test:  {r2:.4f}")
        print(f"   ⚠️  Gap: {overfitting_gap:.4f}")
        print(f"   💰 MAE: Rp {mae:,.2f}")
        print(f"   💰 RMSE: Rp {rmse:,.2f}")
        
        # Interpretation
        if r2 > 0.90:
            print(f"   🚨 WARNING: R² terlalu tinggi - cek data leakage!")
        elif r2 > 0.75:
            print(f"   ✅ Sangat bagus!")
        elif r2 > 0.60:
            print(f"   ✅ Bagus untuk forecasting")
        else:
            print(f"   ⚠️  Model perlu improvement")
        
        if overfitting_gap > 0.15:
            print(f"   🚨 Model overfit (gap > 0.15)")
        elif overfitting_gap > 0.10:
            print(f"   ⚠️  Slight overfitting (gap > 0.10)")
        else:
            print(f"   ✅ Generalisasi baik")
        
        # F. Save Model
        filename = f"regression_{name.lower().replace(' ', '_')}.pkl"
        pickle.dump(model, open(os.path.join(MODEL_PATH, filename), 'wb'))
        
        results[name] = {
            "R2_Train": float(r2_train),
            "R2_Test": float(r2),
            "CV_Mean": float(cv_mean),
            "CV_Std": float(cv_std),
            "Overfitting_Gap": float(overfitting_gap),
            "MAE": float(mae),
            "RMSE": float(rmse)
        }
        
        if cv_mean > best_score:
            best_score = cv_mean
            best_model_name = name
            best_model = model

    # 10. FINAL RESULTS
    print("\n" + "="*70)
    print("🏆 HASIL AKHIR")
    print("="*70)
    
    print(f"\n🥇 BEST MODEL: {best_model_name}")
    print(f"   CV Score: {results[best_model_name]['CV_Mean']:.4f}")
    print(f"   Test R²: {results[best_model_name]['R2_Test']:.4f}")
    print(f"   MAE: Rp {results[best_model_name]['MAE']:,.2f}")
    print(f"   RMSE: Rp {results[best_model_name]['RMSE']:,.2f}")
    
    # 11. Feature Importance
    if hasattr(best_model, 'feature_importances_'):
        print(f"\n📊 FEATURE IMPORTANCE (Top 10):")
        importances = best_model.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        for i in range(min(10, len(features))):
            idx = indices[i]
            print(f"   {i+1:2d}. {features[idx]:30s}: {importances[idx]:.4f} ({importances[idx]*100:.1f}%)")
        
        # Check dominance
        top_importance = importances[indices[0]]
        if top_importance > 0.70:
            print(f"\n   🚨 WARNING: 1 fitur terlalu dominan ({top_importance:.2%})!")
            print(f"   🚨 Kemungkinan masih ada data leakage tersembunyi")
    
    # 12. Save Summary
    summary = {
        "best_model": best_model_name,
        "features_used": features,
        "num_features": len(features),
        "has_item_price": False,
        "models": results
    }
    
    with open(os.path.join(OUTPUT_PATH, 'ml_models_summary_zero_leakage.json'), 'w') as f:
        json.dump(summary, f, indent=4)
    
    print(f"\n✓ Summary saved to ml_models_summary_zero_leakage.json")
    print("="*70)
    
    # 13. Final Guidance
    print("\n💡 INTERPRETASI HASIL:")
    print("   ✅ R² 0.50-0.65: Realistis untuk prediksi tanpa price")
    print("   ✅ R² 0.65-0.75: Sangat bagus")
    print("   ✅ R² 0.75-0.85: Excellent")
    print("   🚨 R² > 0.90: Kemungkinan masih ada leakage")
    print("\n   📌 Catatan: Tanpa Item_Price, akurasi akan lebih rendah")
    print("   📌 Tapi ini MURNI PREDIKSI - bukan hafalan rumus!")

if __name__ == "__main__":
    train_models()