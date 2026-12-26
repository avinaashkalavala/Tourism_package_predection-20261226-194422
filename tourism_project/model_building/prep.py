
from pandas.core.arrays import categorical
import pandas as pd
from sklearn.model_selection import train_test_split

#Load dataset
df = pd.read_csv("tourism_project/data/tourism.csv")

print("Dataset loaded sucessfully.")
print("Intital dataset shape:", df.shape)

#checking duuplicate records
print("\n Duplicate records")
print(df.duplicated().sum())

#Remove duplicate records
df.drop_duplicates(inplace=True)

print("Shape after removing duplicates:",df.shape)


#checking missing values
print("\n Missing values")
print(df.isnull().sum())

print("\n Total Missing values:")
print(df.isnull().sum().sum())

#Remove missing values
df.dropna(inplace=True)


#statistical summary
print("\n Statistical summary")
print(df.describe().T)

print("\n Categorical summary")
print(df.describe(include='object').T)



# Checks Categorical values
categorical_columns = df.select_dtypes(
    include=['object']
    ).columns

print("\n Unique Categorical Values:")
for col in categorical_columns:
    print(f"{col}: {df[col].value_counts(dropna=False)}")

#Gender inconsistencies

if "Gender" in df.columns:

  gender_mapping = {
      "Fe Male": "Female",
      "M": "Male"
  }

  df["Gender"] = df["Gender"].replace(
      gender_mapping)
  
  print("\n Gender Mapping:")
  print(df["Gender"].value_counts(dropna=False))

#Correct MaritalStatus

if "MaritalStatus" in df.columns:
  martial_mapping ={
      "Unmarried": "Single"
  }

  df["MaritalStatus"] = df[
      "MaritalStatus"
      ].replace(martial_mapping)

  print("\n MaritalStatus after corrections:")
  print(df["MaritalStatus"].value_counts(dropna=False))



#Remove unnecessary columns
df.drop(
    columns= ['CustomerID','Unnamed: 0'],
    inplace=True,
    errors = "ignore")

print("\nColumns after removing:")
print(df.columns.tolist())


#Validate target variable
TARGET = "ProdTaken"

if TARGET not in df.columns:
  raise ValueError("ProdTaken column notfound!")

if df[TARGET].isnull().any():
  raise ValueError("Target variable contains missing values!")

if not set(df[TARGET].unique()).issubset({0,1}):
  raise ValueError("Unexpected values in target variable!")

#Seperate features and target
X = df.drop(columns=[TARGET])
y = df[TARGET]

print("\nFeature shape:", X.shape)
print("\nTarget shape:", y.shape)

#Split the data into training and testing sets
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, 
    y, 
    test_size=0.2, 
    random_state=42, 
    stratify=y
)

Xtrain.to_csv("Xtrain.csv", index=False)
Xtest.to_csv("Xtest.csv", index=False)
ytrain.to_csv("ytrain.csv", index=False)
ytest.to_csv("ytest.csv", index=False)

print("\n===================== DATA PREPRATION SUMMARY =====================")
print("Final Dataset shaep:",df.shape)

print("Training fetarues:", Xtrain.shape)
print("Testing features:", Xtest.shape)


print("\nTraining target distribution:")
print(ytrain.value_counts(normalize=True)*100)

print("\nTesting target distribution:")
print(ytest.value_counts(normalize=True)*100)


print("\nReamining missing values:")
print(df.isnull().sum()[df.isnull().sum() > 0])

print("\nData Prepration completed sucessfully.")
