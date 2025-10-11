from flask import Flask,request,render_template
import pandas as pd
import numpy as np
import sys
from sklearn.preprocessing import StandardScaler
from src.pipeline.prediction_pipeline import CustomData,predictpipeline
from src.exception import CustomException

applicatiion=Flask(__name__)
app=applicatiion

#route home page

@app.route('/')
def index():
    return render_template("index.html")

@app.route('/predictdata',methods=['GET','POST'])
def predict_data():
    if request.method=='GET':
        return render_template('home.html')
    else:
        try:
            data=CustomData(
                gender=request.form.get('gender'),
                race_ethnicity=request.form.get('ethnicity'),
                parental_level_of_education=request.form.get('parental_level_of_education'),
                lunch=request.form.get('lunch'),
                test_preparation_course=request.form.get('test_preparation_course'),
                reading_score=float(request.form.get('writing_score')),
                writing_score=float(request.form.get('reading_score'))

            )
            pred_df=data.get_data_as_data_frame()

            predictpipe_line=predictpipeline()
            results=predictpipe_line.predict(pred_df)

            return render_template('home.html',results=results[0])
        except Exception as e:
            raise CustomException(e,sys)


if __name__=="__main__":
    app.run(host="0.0.0.0",debug=True)
