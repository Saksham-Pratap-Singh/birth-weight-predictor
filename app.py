from flask import Flask, request, jsonify
import pickle
import pandas as pd


app=Flask(__name__)

## define endpoint
@app.route('/predict',methods=['POST'])
def get_prediction():
    #get data from user
    baby_data=request.get_json()

    #convert data into dataframe
    baby_df=pd.DataFrame(baby_data)

    #load model
    with open('model.pkl','rb') as obj:
       model= pickle.load(obj)

    #Make prediction
    prediction=model.predict(baby_df)
    prediction=round(float(prediction),2)

    #retrun response in json
    response={'Prediction':prediction}
    return jsonify(response)

if __name__=='__main__':
    app.run(debug=True)