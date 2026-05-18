import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import (
    RandomForestRegressor, GradientBoostingRegressor)
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.linear_model import LinearRegression
import time
from sklearn.tree import DecisionTreeRegressor

sns.set_style("whitegrid")
folder_path = r"D:\New folder (2)"

file_path = r"D:\New folder (2)\House_Rent_Dataset.csv"
df = pd.read_csv(file_path)
# print(df.head())
# print(df.isnull().sum())

# print(df.describe())

# for col in df.columns:
#     print(col)

# print(df['Floor'].value_counts())

# print(df['Tenant Preferred'].value_counts())

#checking for duplicate
duplicate=df[df.duplicated()]
# print(duplicate.size)

# for col in df.columns:
#     print(col,df[col].dtype)

# print(df['Furnishing Status'].value_counts())

le = LabelEncoder()
df['Furnishing_Status_Encoded'] = le.fit_transform(df['Furnishing Status'])
df['Tenant_Preferance_Encoded'] = le.fit_transform(df['Tenant Preferred'])
df['City_Encoded'] = le.fit_transform(df['City'])
df['Area_Type_Encoded'] = le.fit_transform(df['Area Type'])

df['Floor'] = df['Floor'].str.replace('Ground','0',regex=False)
df['Floor'] = df['Floor'].str.replace('Upper Basement','-1',regex=False)
df['Floor'] = df['Floor'].str.replace('Lower Basement','-2',regex=False)
df[["Current_Floor", "Total_Floors"]] = df["Floor"].str.split(" out of ", expand=True)
df["Current_Floor"] = pd.to_numeric(df["Current_Floor"], errors="coerce")
df["Total_Floors"] = pd.to_numeric(df["Total_Floors"], errors="coerce")

num_cols = df.select_dtypes(include=['int', 'float']).columns
print(num_cols)
for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

cat_cols = df.select_dtypes(include='str').columns
for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])
print(cat_cols)

# print(df)

#doing some eda
print(df['City'][df["Rent"] == df["Rent"].max()]) #max rent city

#does large rent means higher size
# sns.scatterplot(x=df['Size'], y=df['Rent'])
# plt.ticklabel_format(style='plain', axis='y')

# plt.title("Rent vs Size")
# plt.show()

#does furnishing increatse rent
# sns.boxplot(x=df['Furnishing Status'], y=df['Rent'])
# plt.ticklabel_format(style='plain', axis='y')

# plt.title("Rent vs Size")
# plt.show()


#how rent changes with bhk
sns.lineplot(x=df['BHK'], y=df['Rent'])
plt.ticklabel_format(style='plain', axis='y')

plt.title("Rent vs Size")
# plt.show()


# --------------------------------
# Boxplot for Outlier Detection
# --------------------------------

plt.figure(figsize=(8,5))
sns.boxplot(x=df['Rent'])

plt.title("Boxplot of Rent")

# plt.show()

# --------------------------------
# Detect Outliers Using IQR
# --------------------------------

Q1 = df['Rent'].quantile(0.25)
Q3 = df['Rent'].quantile(0.75)

IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

print("Lower Bound:", lower_bound)
print("Upper Bound:", upper_bound)

# Find outliers
outliers = df[(df['Rent'] < lower_bound) | (df['Rent'] > upper_bound)]

outliers_sorted = outliers.sort_values(by='Rent', ascending=False)

# Print important columns
print(
    outliers_sorted[
        ['Rent', 'Size', 'BHK', 'City', 'Area Locality']
    ].head(50)
)


#removing high outliers
df_cleaned = df[df['Rent'] <= 600000]

# Check shapes
print("Original Shape:", df.shape)
print("New Shape:", df_cleaned.shape)

# Verify highest remaining rent
print("Highest Remaining Rent:")
print(df_cleaned['Rent'].max())


#checking skewness
# skewness = df['Rent'].skew()

# print("Skewness of Rent:", skewness)


# Apply Log Transformation
# --------------------------------

df_cleaned['Log_Rent'] = np.log1p(df_cleaned['Rent']) #applying log transformation since data is highly right skewed

# Check first few values
print(
    df_cleaned[['Rent', 'Log_Rent']].head()
)

#checking skewness
skewness = df_cleaned['Log_Rent'].skew()

print("Skewness of Rent:", skewness) #now skewness decreased drastically


#Scaling

# Numerical columns
X = df_cleaned.drop(columns=['Log_Rent'])
y = df_cleaned['Log_Rent']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
num_cols = ['Size', 'Bathroom', 'BHK']

# Scaling
scaler = StandardScaler()

X_train[num_cols] = scaler.fit_transform(X_train[num_cols])

X_test[num_cols] = scaler.transform(X_test[num_cols])
print(X_train[num_cols])

"""
Interpretation

After scaling:

Feature	Mean	Std Dev
Size	~0	~1
Bathroom	~0	~1
BHK	~0	~1

This means:

Features are standardized
All numerical columns are now on similar scale
ML models can learn more effectively
"""
print(X_train[num_cols].mean())
print(X_train[num_cols].std())


#Feature Engineering

#Rent/size
# df_cleaned['Rent per Size'] = df_cleaned['Rent'] / df_cleaned['Size'] #commenting it since model is indirectly knows the rent so it is predicting based on this feature...rely heavily on this

# Top Floor Flag
df_cleaned['Is_Top_Floor'] = np.where(
    df_cleaned['Current_Floor'] ==
    df_cleaned['Total_Floors'],
    1,
    0
)

# Ground Floor Flag
df_cleaned['Is_Ground_Floor'] = np.where(
    df_cleaned['Current_Floor'] == 0,
    1,
    0
)

#  Size Per BHK
df_cleaned['Size_Per_BHK'] = (
    df_cleaned['Size'] /
    (df_cleaned['BHK'] )
)

# large house flag
df_cleaned['large_house_flag'] = np.where( df_cleaned['Size'] > df['Size'].median() ,1 ,0 )
print(df_cleaned['large_house_flag'])

# City Average Rent
city_avg_rent = df_cleaned.groupby(
    'City_Encoded'
)['Rent'].mean()

# df_cleaned['City_Avg_Rent'] = (
#     df_cleaned['City_Encoded'].map(city_avg_rent)
# ) #commenting it since model is indirectly knows the rent so it is predicting based on this feature...rely heavily on this


# Locality Average Rent
# locality_average_rent = df_cleaned.groupby(['Area Locality'])['Rent'].mean()
# df["Locality Average Rent"] = (df["Area Locality"].map(locality_average_rent)) #commenting it since model is indirectly knows the rent so it is predicting based on this feature...rely heavily on this

# City Average Rent
# city_average_rent = df_cleaned.groupby(['City_Encoded'])['Rent'].mean()
# df["City Average Rent"] = (df["City_Encoded"].map(city_avg_rent)) #commenting it since model is indirectly knows the rent so it is predicting based on this feature...rely heavily on this

#Premium furnishing flag
df_cleaned['Premium_Furnishing'] = np.where(
    df_cleaned['Furnishing_Status_Encoded'] == 2,
    1,
    0
)

#City Rent Rank
# city_rank = (
#     df_cleaned.groupby('City_Encoded')['Rent']
#     .mean()
#     .rank()
# )

# df_cleaned['City_Rent_Rank'] = (
#     df_cleaned['City_Encoded'].map(city_rank)
# )#commenting it since model is indirectly knows the rent so it is predicting based on this feature...rely heavily on this


# Luxury Score
df_cleaned['Luxury_Score'] = (
    df_cleaned['Size'] * 0.4 +
    df_cleaned['Bathroom'] * 0.3 +
    df_cleaned['Furnishing_Status_Encoded'] * 0.2 +
    df_cleaned['Current_Floor'] * 0.1
)

# Creating correlation matrix to understand the numeric cols relation with rent
corr_matrix = df_cleaned.corr(numeric_only=True)

print(corr_matrix['Rent'].sort_values(ascending=False))
# plt.figure(figsize=(10,18))
# sns.heatmap(corr_matrix, annot=True,cmap='coolwarm')
# plt.show()


#checking non linear correlation by random forest 

#First Scaling on the new features
X_new = df_cleaned.drop(columns=[
    'Rent',
    'Log_Rent',
    'Posted On',
    'Floor',
    'Area Type',
    'Area Locality',
    'City',
    'Furnishing Status',
    'Tenant Preferred',
    'Point of Contact'
])

y_new = df_cleaned['Log_Rent']

X_train_new, X_test_new, y_train_new, y_test_new = train_test_split(
    X_new,
    y_new,
    test_size=0.2,
    random_state=42
)

num_cols_new = X_train_new.select_dtypes(
    include=['int64', 'float64']
).columns

# Create scaler
scaler_new = StandardScaler()

# Fit and transform training data
X_train_new[num_cols_new] = scaler_new.fit_transform(
    X_train_new[num_cols_new]
)

# Transform test data
X_test_new[num_cols_new] = scaler_new.transform(
    X_test_new[num_cols_new]
)

rf_model_new = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

# Train model
rf_model_new.fit(X_train_new, y_train_new)

#PREDICTIONS
y_pred_new = rf_model_new.predict(X_test_new)

importance_new = rf_model_new.feature_importances_

feature_importance_new = pd.DataFrame({
    'Feature': X_train_new.columns,
    'Importance': importance_new
})

feature_importance_new = feature_importance_new.sort_values(
    by='Importance',
    ascending=False
)

print(feature_importance_new)


#Model evaluation

#MEAN ABSOLUTE ERROR = ACTUAL - PREDICTED RENT . SO WE ARE CHECKING HOW MUCH ERROR CAN BE THERE IN PREDICTION
mae_new = mean_absolute_error(
    y_test_new,
    y_pred_new
)

#MEAN SQUARED ERROR - SQUARING THE RENT BEFORE AVERAGING THEM => JUST TO PUNISH THE MISTAKES HEAVILY
mse_new = mean_squared_error(
    y_test_new,
    y_pred_new
)

#ROOT MEANS SQUARED ERROR - Gives average error size while penalizing large mistakes.
rmse_new = np.sqrt(mse_new)

#How much variance in rent is explained by model.
"""
| R²  | Meaning            |
| --- | ------------------ |
| 1.0 | Perfect prediction |
| 0.9 | Excellent          |
| 0.7 | Good               |
| 0.5 | Moderate           |
| 0   | Poor               |

"""
r2_new = r2_score(
    y_test_new,
    y_pred_new
)

print("MAE :", mae_new)
print("MSE :", mse_new)
print("RMSE :", rmse_new)
print("R2 Score :", r2_new) #Captures 82% variance in pricing
# MAE : 0.3053019110080599
# MSE : 0.1621571734708707
# RMSE : 0.4026874389285947
# R2 Score : 0.8199524902808468
# since it is trained on log therefore these are good scores


#visualization of model
plt.figure(figsize=(12,7))

sns.barplot(
    x='Importance',
    y='Feature',
    data=feature_importance_new
)

plt.title("Random Forest Feature Importance")

# plt.show()

#Multiple models evaluation
models = {
    "Linear Regression": LinearRegression(),

    "Decision Tree": DecisionTreeRegressor(
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        random_state=42
    )
}

results = []
# TRAINING MULTIPLE MODELS
# ============================================

for name, model in models.items():

    print(f"\nTraining {name}...")

    # Training start time
    start_time = time.time()

    # Train model
    model.fit(X_train_new, y_train_new)

    # Training end time
    end_time = time.time()

    # Training time
    training_time = end_time - start_time

    # Predictions
    y_pred = model.predict(X_test_new)

    # Metrics
    mae = mean_absolute_error(
        y_test_new,
        y_pred
    )

    mse = mean_squared_error(
        y_test_new,
        y_pred
    )

    rmse = np.sqrt(mse)

    r2 = r2_score(
        y_test_new,
        y_pred
    )

    # Overfitting Check
    train_score = model.score(
        X_train_new,
        y_train_new
    )

    test_score = model.score(
        X_test_new,
        y_test_new
    )

    # Store results
    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2,
        "Train Score": train_score,
        "Test Score": test_score,
        "Training Time": training_time
    })

# RESULTS DATAFRAME
# ============================================
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by='R2 Score',
    ascending=False
)

print("\nMODEL COMPARISON")
print(results_df)

# OVERFITTING ANALYSIS
# ============================================

print("\nOVERFITTING ANALYSIS")

for index, row in results_df.iterrows():

    gap = row['Train Score'] - row['Test Score']

    print(f"""
Model : {row['Model']}

Train Score : {row['Train Score']:.4f}

Test Score : {row['Test Score']:.4f}

Difference : {gap:.4f}
""")

    if gap > 0.10:
        print("Possible Overfitting Detected\n")

    else:
        print("Model Generalizes Well\n")


# HYPERPARAMETER TUNING
# ============================================

from sklearn.model_selection import GridSearchCV

param_grid = {
    'n_estimators': [100, 200],

    'max_depth': [10, 20, None],

    'min_samples_split': [2, 5]
}

grid_search = GridSearchCV(
    estimator=RandomForestRegressor(
        random_state=42
    ),

    param_grid=param_grid,

    cv=3,

    scoring='r2',

    n_jobs=-1
)

print("\nRunning Grid Search...")

grid_search.fit(
    X_train_new,
    y_train_new
)

# Best Parameters
print("\nBest Parameters:")
print(grid_search.best_params_)

# Best CV Score
print("\nBest Cross Validation Score:")
print(grid_search.best_score_)


# ============================================
# FINAL OPTIMIZED MODEL
# ============================================

best_rf_model = grid_search.best_estimator_

# Predictions
y_pred_best = best_rf_model.predict(
    X_test_new
)

# Final Metrics
final_mae = mean_absolute_error(
    y_test_new,
    y_pred_best
)

final_rmse = np.sqrt(
    mean_squared_error(
        y_test_new,
        y_pred_best
    )
)

final_r2 = r2_score(
    y_test_new,
    y_pred_best
)

print("\nFINAL TUNED MODEL PERFORMANCE")

print("MAE :", final_mae)

print("RMSE :", final_rmse)

print("R2 Score :", final_r2)


# ============================================
# ACTUAL VS PREDICTED VISUALIZATION
# ============================================

plt.figure(figsize=(8,6))

plt.scatter(
    y_test_new,
    y_pred_best
)

plt.xlabel("Actual Log Rent")

plt.ylabel("Predicted Log Rent")

plt.title("Actual vs Predicted Rent")

plt.show()


# ============================================
# RESIDUAL ANALYSIS
# ============================================

residuals = y_test_new - y_pred_best

plt.figure(figsize=(8,6))

sns.histplot(
    residuals,
    bins=30,
    kde=True
)

plt.title("Residual Distribution")

plt.xlabel("Prediction Error")

plt.show()