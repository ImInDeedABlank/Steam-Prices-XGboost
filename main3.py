import pandas as pd
import numpy as np
from tqdm import tqdm

tqdm.pandas()

my_df = pd.read_csv(r"games_march2025_cleaned.csv")
    
def my_function():
    games = my_df.copy()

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
    print("Processing developers...")
    games["developers"] = games["developers"].fillna("").str.replace(",", "").str.replace("[", "").str.replace("]", "").str.replace("<", "").str.replace(">", "")
    # Get top 15 developers first to avoid memory issues
    top_developers_list = games["developers"].value_counts().head(15).index.tolist()
    games["developers"] = games["developers"].progress_apply(lambda x: x if x in top_developers_list else "Other")
    developer_dummies = games["developers"].str.get_dummies().add_prefix("dev_")
    games = pd.concat([games, developer_dummies], axis=1)

    # publishers -> single value; top 15 dummies
    print("Processing publishers...")
    games["publishers"] = games["publishers"].fillna("").str.replace(",", "").str.replace("[", "").str.replace("]", "").str.replace("<", "").str.replace(">", "")
    # Get top 15 publishers first to avoid memory issues
    top_publishers_list = games["publishers"].value_counts().head(15).index.tolist()
    games["publishers"] = games["publishers"].progress_apply(lambda x: x if x in top_publishers_list else "Other")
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
    return games , features

games, features = my_function()
