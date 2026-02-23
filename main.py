import pandas as pd
import numpy as np
import time

from sklearn.model_selection import train_test_split, KFold, GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from xgboost import XGBRegressor


# =========================
# 1) Data + Feature Engineering
# =========================

def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def engineer_features(games: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    games = games.copy()

    # release_year
    games["release_year"] = pd.to_datetime(games["release_date"], errors="coerce").dt.year

    # genres -> top 20 dummies
    # NOTE: dataset seems to use ';' as separator in genres
    games["genres"] = games["genres"].fillna("")
    genre_dummies = games["genres"].str.get_dummies(sep=";")
    top_genres = genre_dummies.sum().sort_values(ascending=False).head(20).index
    genre_dummies = genre_dummies[top_genres].add_prefix("genre_")

    games = pd.concat([games, genre_dummies], axis=1)

    # review-based features
    games["positive"] = pd.to_numeric(games["positive"], errors="coerce").fillna(0)
    games["negative"] = pd.to_numeric(games["negative"], errors="coerce").fillna(0)
    games["total_reviews"] = games["positive"] + games["negative"]
    games["sentiment_ratio"] = games["positive"] / (games["total_reviews"] + 1)

    # genre count (avoid saying 1 when empty string)
    # if genres == "" => count should be 0
    games["genre_count"] = np.where(
        games["genres"].str.len() == 0,
        0,
        games["genres"].str.count(";") + 1
    )

    # platform cols
    for col in ["windows", "mac", "linux"]:
        if col in games.columns:
            games[col] = games[col].astype(str).str.lower().map({"true": 1, "false": 0}).fillna(games[col])
            games[col] = pd.to_numeric(games[col], errors="coerce").fillna(0).astype(int)
        else:
            games[col] = 0

    # NEW FEATURES
    # median_playtime_forever
    games["median_playtime_forever"] = pd.to_numeric(games["median_playtime_forever"], errors="coerce").fillna(0)
    
    # user_score
    games["user_score"] = pd.to_numeric(games["user_score"], errors="coerce").fillna(0)
    
    # metacritic_score
    games["metacritic_score"] = pd.to_numeric(games["metacritic_score"], errors="coerce").fillna(0)
    
    # developers -> single value; top 15 dummies
    games["developers"] = games["developers"].fillna("").str.replace(",", "").str.replace("[", "").str.replace("]", "").str.replace("<", "").str.replace(">", "")
    # Get top 15 developers first to avoid memory issues
    top_developers_list = games["developers"].value_counts().head(15).index.tolist()
    games["developers"] = games["developers"].apply(lambda x: x if x in top_developers_list else "Other")
    developer_dummies = games["developers"].str.get_dummies().add_prefix("dev_")
    games = pd.concat([games, developer_dummies], axis=1)
    
    # publishers -> single value; top 15 dummies
    games["publishers"] = games["publishers"].fillna("").str.replace(",", "").str.replace("[", "").str.replace("]", "").str.replace("<", "").str.replace(">", "")
    # Get top 15 publishers first to avoid memory issues
    top_publishers_list = games["publishers"].value_counts().head(15).index.tolist()
    games["publishers"] = games["publishers"].apply(lambda x: x if x in top_publishers_list else "Other")
    publisher_dummies = games["publishers"].str.get_dummies().add_prefix("pub_")
    games = pd.concat([games, publisher_dummies], axis=1)

    features = [
        "release_year",
        "total_reviews",
        "sentiment_ratio",
        "genre_count",
        "windows", "mac", "linux",
        "median_playtime_forever",
        "user_score",
        "metacritic_score",
    ] + list(genre_dummies.columns) + list(developer_dummies.columns) + list(publisher_dummies.columns)

    return games, features


# =========================
# 2) Metrics
# =========================

def eval_model(model, X_test, y_test) -> dict:
    preds = model.predict(X_test)
    preds = np.clip(preds, 0, None)  # Prevent negative prices
    rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
    mae = float(mean_absolute_error(y_test, preds))
    r2 = float(r2_score(y_test, preds))
    return {"RMSE": rmse, "MAE": mae, "R2": r2}


# =========================
# 3) Model Selection with K-Fold + GridSearchCV
# =========================

def tune_xgboost_with_cv(X_trainval, y_trainval, cv_splits=5, random_state=42):
    kf = KFold(n_splits=cv_splits, shuffle=True, random_state=random_state)

    # XGBoost model with hyperparameter grid
    xgb = XGBRegressor(
        random_state=random_state,
        n_jobs=-1,
        tree_method='hist',  # Faster training
    )
    
    xgb_param_grid = {
        "n_estimators": [100, 200, 300],
        "max_depth": [3, 5, 7, 10],
        "learning_rate": [0.01, 0.05, 0.1],
        "subsample": [0.7, 0.8, 1.0],
        "colsample_bytree": [0.7, 0.8, 1.0],
        "min_child_weight": [1, 3, 5],
    }

    xgb_search = GridSearchCV(
        estimator=xgb,
        param_grid=xgb_param_grid,
        cv=kf,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
        verbose=1,
    )

    # Fit search
    print("\n===== Tuning XGBoost (GridSearchCV) =====")
    t0 = time.time()
    xgb_search.fit(X_trainval, y_trainval)
    xgb_time = time.time() - t0

    tuned = {
        "XGBoost": {
            "model": xgb_search.best_estimator_,
            "best_params": xgb_search.best_params_,
            "cv_best_score": float(-xgb_search.best_score_),  # RMSE (positive)
            "tune_time_s": xgb_time,
        },
    }

    return tuned


# =========================
# 4) Main
# =========================

def main():
    # Load
    games = load_data(r"games_march2025_cleaned.csv")

    # Features
    games, features = engineer_features(games)

    # Clean target + features
    games["price"] = pd.to_numeric(games["price"], errors="coerce")
    games = games.dropna(subset=["price"])  # remove rows with no price
    
    games = games[games["price"] > 0].copy()

    X = games[features].copy()
    y = games["price"].copy()

    # Handle any remaining NaNs in features
    X = X.fillna(0)

    # Holdout split (final test set stays untouched)
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Tune XGBoost using K-Fold CV on trainval only
    tuned = tune_xgboost_with_cv(X_trainval, y_trainval, cv_splits=5, random_state=42)

    # Evaluate on test set
    print("\n==============================")
    print("FINAL HOLDOUT TEST RESULTS")
    print("==============================")

    results_rows = []
    for key in ["XGBoost"]:
        model = tuned[key]["model"]
        metrics = eval_model(model, X_test, y_test)

        row = {
            "Model": key,
            **metrics,
            "CV_Best_RMSE": tuned[key]["cv_best_score"],
            "Best_Params": tuned[key]["best_params"],
            "TuneTime_s": tuned[key]["tune_time_s"],
        }
        results_rows.append(row)

        print(f"\n--- {key} ---")
        print(f"RMSE: {metrics['RMSE']:.3f}")
        print(f"MAE:  {metrics['MAE']:.3f}")
        print(f"R²:   {metrics['R2']:.3f}")
        print(f"Best Params: {tuned[key]['best_params']}")
        print(f"Best CV RMSE: {tuned[key]['cv_best_score']:.3f}")
        print(f"Tuning/Fit Time: {tuned[key]['tune_time_s']:.2f}s")

    # Save results
    results_df = pd.DataFrame(results_rows)
    results_df.to_csv("model_results_kfold_gridsearch.csv", index=False)

    # Save demo predictions from XGBoost model
    best_model = tuned["XGBoost"]["model"]

    demo_candidates = games[games["price"] > 0]
    demo_sample = demo_candidates.sample(150, random_state=313) if len(demo_candidates) >= 150 else demo_candidates
    demo_X = demo_sample[features].fillna(0)

    demo_out = demo_sample[["name", "price"]].rename(columns={"price": "TruePrice"}).copy()
    demo_out["XGBoost_Pred"] = best_model.predict(demo_X)
    demo_out["XGBoost_Error"] = demo_out["XGBoost_Pred"] - demo_out["TruePrice"]
    demo_out.to_csv("demo_predictions_bestmodel.csv", index=False)

    print("\nSaved:")
    print("- model_results_kfold_gridsearch.csv")
    print("- demo_predictions_bestmodel.csv")

if __name__ == "__main__":
    main()
