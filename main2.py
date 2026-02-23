import pandas as pd

from sklearn.model_selection import train_test_split, KFold, GridSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.compose import TransformedTargetRegressor

def main():
    agesDF = pd.read_csv("GaltonFamilies.csv")
    agesDF = agesDF[["family","father", "mother", "gender","childNum", "childHeight"]]
    agesDF = agesDF.rename(columns={"childHeight": "height"})
    agesDF = agesDF.groupby(["family","childNum"]).first().reset_index()
    
    
    print(agesDF.head())
    
    
    
    
    
    
if __name__ == "__main__":
    main()