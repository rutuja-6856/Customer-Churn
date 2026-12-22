import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn import preprocessing
import pickle

df=pd.read_csv("customer_churn.csv")
df["InternetService"]=df["InternetService"].fillna('0')


le = preprocessing.LabelEncoder()
df = df.apply(le.fit_transform)


X = df[["Gender", "Age", "Tenure", "MonthlyCharges", "TotalCharges", "PaymentMethod",
        "ContractType", "InternetService", "StreamingServices", "TechSupport"]]
y = df["Churn"]

classifier_model = DecisionTreeClassifier()
classifier_model.fit(X, y)
pickle.dump(classifier_model, open("classifier_model.pkl", "wb"))
