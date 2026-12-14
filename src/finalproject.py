#!/usr/bin/env python
# coding: utf-8

# In[2]:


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


# In[3]:


# 1. Selecting dataset

df = pd.read_csv('weather.csv')
df.head(5)


# In[4]:


# 2: Transforming & cleaning data
dataset = df.drop(['Unnamed: 15','Unnamed: 16','Unnamed: 17', 'Unnamed: 18', 'Unnamed: 19', 'Unnamed: 20', 'Unnamed: 21', 'Unnamed: 22','Unnamed: 23'], axis=1)


# In[5]:


# Get the datatype info of each attribute
dataset.info()


# In[6]:


# Check if there is any null values in the dataset
dataset.isnull().sum()


# In[7]:


# Get descriptive statistics of all attributes and eye-balling for any outliers in the dataset
dataset.describe()


# In[8]:


# Plot the "Wind" attribute to see if there are outliers
sns.boxplot(dataset['Wind'])


# In[9]:


# Remove the row where the outlier for "Wind" were found
dataset = dataset.drop(dataset[dataset['Wind'] > 40].index,axis = 0)
sns.boxplot(dataset['Wind'])


# In[10]:


# Plot the "Rain" attribute to see if there are outliers
sns.boxplot(dataset['Rain'])


# In[11]:


# Remove the row where the outlier for "Rain" were found
dataset = dataset.drop(dataset[dataset['Rain'] > 125].index,axis = 0)
sns.boxplot(dataset['Rain'])


# In[12]:


# Check for why the values are concentrated around 0.0
dataset[dataset['Rain'] == 0]


# In[13]:


# plt.scatter(dataset['Rain'], x_vis[x_vis.columns.values[i][:100]],                                               color = 'g')
# plt.scatter(days[day_index], x_vis[x_vis.columns.values[i]][day_index], color ='r')
# plt.title(x_vis.columns.values[i])

plt.scatter(dataset['Date'][:100], dataset['Rain'][:100], color = 'g')
# plt.scatter(days[day_index], Y[day_index], color ='r')
plt.title("Precipitation level")
plt.xlabel("Days")
plt.ylabel("Precipitation in inches")


# In[14]:


# Split the data into train and test set
X_train, X_test, y_train, y_test = train_test_split(dataset.drop(['Station','Date','Cum_Rain','Radiation', 'Rain'], axis=1), dataset["Rain"], random_state=0)


# In[15]:


# Get the shape of the train and test set

print(X_train.shape)
print(X_test.shape)
print(y_train.shape)
print(y_test.shape)


# In[16]:


#3: Validate the data
dataset.describe()


# In[17]:


dataset1= dataset.drop(['Station','Date','Cum_Rain','Radiation'],axis=1)


# In[18]:


#4 Preprocess with MinMaxscale
minmax = MinMaxScaler()
minmax.fit(X_train)

X_scaled_train = minmax.transform(X_train)
X_scaled_test = minmax.transform(X_test)

#5 Reduce the dimensionality with PCA
pca = PCA(n_components=2)
pca.fit(X_scaled_train)

X_pca_train = pca.transform(X_scaled_train)
X_pca_test=pca.transform(X_scaled_test)


# In[19]:


#6 Train data on CV

cv = KFold(n_splits=5, shuffle=True, random_state=42)
scoring = {
    "rmse": "neg_root_mean_squared_error",
    "mae": "neg_mean_absolute_error",
    "r2": "r2",
}

models = {
    "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
    "Dummy (mean)": make_pipeline(StandardScaler(), DummyRegressor(strategy="mean")),
}

for name, estimator in models.items():
    results = cross_validate(estimator, X_pca_train, y_train, cv=cv, scoring=scoring)
    rmse = -results["test_rmse"]
    mae = -results["test_mae"]
    r2 = results["test_r2"]

    print(f"--- {name} ---")
    print(f"RMSE: {rmse.mean():.2f} (+/- {rmse.std():.2f})")
    print(f"MAE:  {mae.mean():.2f} (+/- {mae.std():.2f})")
    print(f"R²:   {r2.mean():.2f} (+/- {r2.std():.2f})")


# In[ ]:





# In[24]:


from sklearn.linear_model import LinearRegression


# In[21]:


#use the model to compare with my building model
model = LinearRegression()
model.fit(X_pca_train, y_train)
print('Training Accuracy',model.score(X_pca_train,y_train))
print('Testing Accuracy',model.score(X_pca_test,y_test))
# 4. Make predictions



# In[22]:


#6 Train data on Random Forest Regressor

forest = RandomForestRegressor(n_estimators=100, max_depth= 3)
forest.fit(X_pca_train, y_train)
print('Training Accuracy',forest.score(X_pca_train,y_train))
print('Testing Accuracy',forest.score(X_pca_test,y_test))

# The Random Forest Regressor models seem to be underfitting meaning that it does not perform well


# In[23]:


#6 Train data on Ridge Regression

ridge = Ridge().fit(X_pca_train, y_train)
print("Training set score:",ridge.score(X_pca_train, y_train))
print("Test set score:",ridge.score(X_pca_test, y_test))

# The Linear Regression models seem to be underfitting like Linear Regression meaning that it does not perform that well


# In[ ]:





# In[ ]:




