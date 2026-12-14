#!/usr/bin/env python
# coding: utf-8

# In[19]:


import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SelectFromModel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_recall_fscore_support
from sklearn.metrics import confusion_matrix 
from sklearn.datasets import make_regression
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.dummy import DummyRegressor


# In[20]:


df = pd.read_csv('weather.csv')
df.head(5)


# In[21]:


# 2: Transforming & cleaning data
dataset = df.drop(['Unnamed: 15','Unnamed: 16','Unnamed: 17', 'Unnamed: 18', 'Unnamed: 19', 'Unnamed: 20', 'Unnamed: 21', 'Unnamed: 22','Unnamed: 23'], axis=1)


# In[22]:


dataset.info()


# In[23]:


dataset.isnull().sum()


# In[24]:


dataset.describe()


# In[25]:


sns.boxplot(dataset['Wind'])


# In[26]:


dataset = dataset.drop(dataset[dataset['Wind'] > 40].index,axis = 0)
sns.boxplot(dataset['Wind'])


# In[27]:


dataset = dataset.drop(dataset[dataset['Rain'] > 125].index,axis = 0)


# In[28]:


dataset[dataset['Rain'] == 0]


# In[29]:


X_train, X_test, y_train, y_test = train_test_split(dataset.drop(['Station','Date','Cum_Rain','Radiation', 'Rain'], axis=1), dataset["Rain"], random_state=0)


# In[30]:


dataset1= dataset.drop(['Station','Date','Cum_Rain','Radiation'],axis=1)


# In[31]:


minmax = MinMaxScaler()
minmax.fit(X_train)

X_scaled_train = minmax.transform(X_train)
X_scaled_test = minmax.transform(X_test)

#5 Reduce the dimensionality with PCA
pca = PCA(n_components=2)
pca.fit(X_scaled_train)

X_pca_train = pca.transform(X_scaled_train)
X_pca_test=pca.transform(X_scaled_test)


# In[32]:


class LinearRegression: 
    def __init__(self, learning_rate: float=0.01, n_iterations: int=1000):
        self.learning_rate=learning_rate
        self.n_iterations=n_iterations
        self.weights=None
        self.bias=None
        self.loss_history=[]
    def fit(self, X:np.ndarray, y:np.ndarray):
        n_samples, n_features=X.shape
        self.weights=np.zeros(n_features)
        self.bias=0.0
        for i in range(self.n_iterations):
            y_pred=X@self.weights+self.bias
            error = y_pred - y
            dw = (2 / n_samples) * np.dot(X.T, error)
            db = (2 / n_samples) * np.sum(error)

            # Update parameters
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

            # Track MSE loss
            mse = np.mean(error ** 2)
            self.loss_history.append(mse)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.dot(X, self.weights) + self.bias

    def r2_score(self, X: np.ndarray, y: np.ndarray) -> float:
        y_pred = self.predict(X)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        return 1 - (ss_res / ss_tot)


# In[34]:


model = LinearRegression(learning_rate=0.01, n_iterations=1000)
model.fit(X_pca_train, y_train)
print('Training Accuracy for built-in regression',model.r2_score(X_pca_train,y_train))
print('Testing Accuracy for built-in regression',model.r2_score(X_pca_test,y_test))


# In[ ]:




