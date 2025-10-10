import os,sys
from dataclasses import dataclass

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import AdaBoostRegressor,RandomForestRegressor,GradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor
from sklearn.metrics import r2_score
from catboost import CatBoost

from src.logger import logging
from src.exception import CustomException
from src.utils import save_object,evaluate_models


@dataclass
class model_trainer_config:
    train_model_file_path=os.path.join("artifacts","model.pkl")

class ModelTrainer:
    def __init__(self):
        self.model_trainer_config=model_trainer_config()
    
    def initate_model_trainer(self,train_arr,test_arr):
        try:
            X_train,y_train,X_test,y_test=(
                train_arr[:,:-1],
                train_arr[:,-1],
                test_arr[:,:-1],
                test_arr[:,-1]
            )
            models={
                'LinearRegression':LinearRegression(),
                'RandomForestRegressor':RandomForestRegressor(),
                'DecisionTreeRegressor':DecisionTreeRegressor(),
                'XGBRegressor':XGBRegressor(),
                'AdaBoostRegressor':AdaBoostRegressor(),
                'CatBoost':CatBoost(),
                'KNeighborsRegressor':KNeighborsRegressor(),
                'GradientBoostingRegressor':GradientBoostingRegressor()
            }
            model_rep:dict=evaluate_models(X_train=X_train,X_test=X_test,y_train=y_train,y_test=y_test,models=models)
            best_score=max(sorted(model_rep.values()))

            best_model_name=list(model_rep.keys())[list(model_rep.values()).index(best_score)]
            best_model=models[best_model_name]

            if best_score<0.6:
                raise CustomException("no model found")
            logging.info("model found for data with acc above 0.6")
            save_object(
                file_path=self.model_trainer_config.train_model_file_path,
                obj=best_model
            )

            predicted=best_model.predict(X_test)
            r2=r2_score(y_test,predicted)

            return r2
        except Exception as e:
            raise CustomException(e,sys)
