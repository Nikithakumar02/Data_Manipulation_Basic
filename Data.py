import numpy as np
import pandas as pd
dataset_name=pd.read_csv('/content/Iris.csv')
dataset_name
from sklearn.preprocessing import StandardScaler,LabelEncoder
ss=StandardScaler()
after_ss=ss.fit_transform(dataset_name)
le=LabelEncoder()
dataset_name['Species']=le.fit_transform(dataset_name['Species'])
dataset_name['Species']
after_ss
#data_splitting
x=dataset_name.drop(columns=['Species'])
y=dataset_name['Species']
x
y
from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
x_test
y_test
x_train
y_train
