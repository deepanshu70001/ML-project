from dataclasses import dataclass
import os 
import sys
from src.logger import logging
from src.exception import CustomException
from src.utils import save_object


import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


@dataclass
class DatatransformationConfig:
    preprocessor_obj_file_path=os.path.join("artifacts","preprocessor.pkl")


class DataTransformation:
    def __init__(self):
        self.data_transformation_config=DatatransformationConfig()
    
    def get_data_transforner_obj(self):
        '''this function is used for data transforation'''
        try:

            num_col=["writing_score","reading_score"]
            cat_col=['gender','race_ethnicity','parental_level_of_education','lunch','test_preparation_course']

            num_pipeline=Pipeline(
                steps=[("imputer",SimpleImputer(strategy="median")),
                       ("scaler",StandardScaler())]
            )

            cat_pipeline=Pipeline(
                steps=[
                    ("imputer",SimpleImputer(strategy="most_frequent")),
                    ("onehot encoder",OneHotEncoder()),
                    ("scaler",StandardScaler(with_mean=False))
                ]
            )

            logging.info("categorical features encoding done")
            logging.info("numerical features scaling done")

            preprocessor=ColumnTransformer(
                [("numerical pipeline",num_pipeline,num_col),
                 ("col pipeline",cat_pipeline,cat_col)]
            )

            return preprocessor

        except Exception as e:
            raise CustomException(e,sys)
    def initiate_transfom(self,train_path,test_path):
        try:
            train_df=pd.read_csv(train_path)
            test_df=pd.read_csv(test_path)
            logging.info("Reading of train and test done")
            logging.info("obtaining preprocessor obj")
            preprocessing_obj=self.get_data_transforner_obj()
            target_column_name="math_score"
            num_col=["writing_score","reading_score"]

            input_feature_train_df=train_df.drop(columns=[target_column_name],axis=1)
            target_feature_train_df=train_df[target_column_name]

            input_feature_test_df=test_df.drop(columns=[target_column_name],axis=1)
            target_feature_test_df=test_df[target_column_name]
            
            logging.info("applying preprocessing on test and train data")

            input_freature_train_arr=preprocessing_obj.fit_transform(input_feature_train_df)
            input_freature_test_arr=preprocessing_obj.transform(input_feature_test_df)

            train_arr=np.c_[input_freature_train_arr,np.array(target_feature_train_df)]
            test_arr=np.c_[input_freature_test_arr,np.array(target_feature_test_df)]

            save_object(
                file_path=self.data_transformation_config.preprocessor_obj_file_path,
                obj=preprocessing_obj
            )

            return(
                train_arr,
                test_arr,
                self.data_transformation_config.preprocessor_obj_file_path,

            )

        except Exception as e:
            raise CustomException(e,sys)


