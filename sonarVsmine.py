#importing dependencies
import numpy as np 
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

#importing the Sonar and mine dataset

dataset=pd.read_csv(r'C:\Users\Trilogesh\Desktop\Sonar Prediction\sonar data.csv')

#analysing the data for understanding the structure 

print(dataset.head())
print(dataset.tail())
print(dataset.info())
print(dataset.isnull().sum())
print(dataset.shape)
print(dataset.columns)
print(dataset.iloc[:, 60].value_counts())


#Spliting the data for target and feature

x=dataset.iloc[:,:-1] 
y=dataset.iloc[:,-1]

print(x)
print(y)

#spliting the data into training and test data

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,stratify=y,random_state=2)

print(x.shape,x_train.shape,x_test.shape)


#importing the logistic regression model and traing the model with the data

model=LogisticRegression()

model.fit(x_train,y_train)

#lets test the accuracy of my training model

x_train_prediciton=model.predict(x_train)
x_train_accuracy=accuracy_score(x_train_prediciton,y_train)
print(x_train_accuracy)


#lets test the accuracy of test data

x_test_prediction=model.predict(x_test)
x_test_accuracy=accuracy_score(x_test_prediction,y_test)
print(x_test_accuracy)


#creating a function for predicting the fucntion

def predicting(data):
    data_num=np.asarray(data)
    data_reshape=data_num.reshape(1,-1)
    prediction=model.predict(data_reshape)
    return prediction

#Data input and calling the funciton to get the prediciton 

data=(0.0200,0.0371,0.0428,0.0207,0.0954,0.0986,0.1539,0.1601,0.3109,0.2111,0.1609,0.1582,0.2238,0.0645,0.0660,0.2273,0.3100,0.2999,0.5078,0.4797,0.5783,0.5071,0.4328,0.5550,0.6711,0.6415,0.7104,0.8080,0.6791,0.3857,0.1307,0.2604,0.5121,0.7547,0.8537,0.8507,0.6692,0.6097,0.4943,0.2744,0.0510,0.2834,0.2825,0.4256,0.2641,0.1386,0.1051,0.1343,0.0383,0.0324,0.0232,0.0027,0.0065,0.0159,0.0072,0.0167,0.0180,0.0084,0.0090,0.0032)

if predicting(data) == 'R':
    print("Rock")
else:
    print("Mine")