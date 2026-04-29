import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

loan_data = pd.read_csv("loan.csv")

print("\nFirst 5 Rows:")
print(loan_data.head())

print("\nDataset Shape:")
print(loan_data.shape)

loan_data = loan_data.dropna()

print("\nMissing Values Removed")

label_encoder = LabelEncoder()

loan_data['Gender'] = label_encoder.fit_transform(loan_data['Gender'])
loan_data['Married'] = label_encoder.fit_transform(loan_data['Married'])
loan_data['Education'] = label_encoder.fit_transform(loan_data['Education'])
loan_data['Self_Employed'] = label_encoder.fit_transform(loan_data['Self_Employed'])
loan_data['Property_Area'] = label_encoder.fit_transform(loan_data['Property_Area'])
loan_data['Loan_Status'] = label_encoder.fit_transform(loan_data['Loan_Status'])

loan_data['Dependents'] = loan_data['Dependents'].replace('3+', 3)
loan_data['Dependents'] = loan_data['Dependents'].astype(int)

loan_data = loan_data.drop(columns='Loan_ID')

X = loan_data.drop(columns='Loan_Status')
Y = loan_data['Loan_Status']

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

X_train, X_test, Y_train, Y_test = train_test_split(
    X_scaled,
    Y,
    test_size=0.2,
    random_state=2,
    stratify=Y
)

model = LogisticRegression()

model.fit(X_train, Y_train)

train_prediction = model.predict(X_train)
train_accuracy = accuracy_score(Y_train, train_prediction)

test_prediction = model.predict(X_test)
test_accuracy = accuracy_score(Y_test, test_prediction)

print("\nTraining Accuracy:", train_accuracy)
print("Testing Accuracy:", test_accuracy)

while True:

    print("\n===== Loan Prediction =====")

    gender = int(input("Gender (1=Male, 0=Female): "))
    married = int(input("Married (1=Yes, 0=No): "))
    dependents = int(input("Dependents (0-3): "))
    education = int(input("Education (1=Graduate, 0=Not Graduate): "))
    self_employed = int(input("Self Employed (1=Yes, 0=No): "))
    applicant_income = float(input("Applicant Income: "))
    coapplicant_income = float(input("Coapplicant Income: "))
    loan_amount = float(input("Loan Amount: "))
    loan_term = float(input("Loan Amount Term: "))
    credit_history = float(input("Credit History (1=Good, 0=Bad): "))
    property_area = int(input("Property Area (0=Rural,1=Semiurban,2=Urban): "))

    input_data = (
        gender, married, dependents, education,
        self_employed, applicant_income,
        coapplicant_income, loan_amount,
        loan_term, credit_history, property_area
    )

    input_df = pd.DataFrame([input_data], columns=X.columns)

    input_scaled = scaler.transform(input_df)

    prediction = model.predict(input_scaled)

    print("\nPrediction Result:")

    if prediction[0] == 1:
        print("Loan Approved")
    else:
        print("Loan Rejected")

    again = input("\nCheck another loan? (yes/no): ")

    if again.lower() != "yes":
        print("Program Ended.")
        break