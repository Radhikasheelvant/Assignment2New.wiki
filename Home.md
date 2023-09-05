QUestion - The problem statement for working on EDA on the Titanic dataset is to explore and analyze the dataset to gain insights and understanding of the factors that affected the survival of passengers on the Titanic.

Ans - 

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

titanic_data = pd.read_csv('titanic.csv')
print(titanic_data.info())

print(titanic_data.describe())
print(titanic_data.isnull().sum())

sns.countplot(data=titanic_data, x='Survived')
plt.title('Survival Count')
plt.show()

sns.histplot(data=titanic_data, x='Age', bins=20)
plt.title('Age Distribution')
plt.show()

sns.countplot(data=titanic_data, x='Sex', hue='Survived')
plt.title('Gender vs. Survival')
plt.show()

sns.countplot(data=titanic_data, x='Pclass', hue='Survived')
plt.title('Passenger Class vs. Survival')
plt.show()

titanic_data['FamilySize'] = titanic_data['SibSp'] + titanic_data['Parch']
sns.countplot(data=titanic_data, x='FamilySize', hue='Survived')
plt.title('Family Size vs. Survival')
plt.show()

sns.countplot(data=titanic_data, x='Embarked', hue='Survived')
plt.title('Embarkation Port vs. Survival')
plt.show()

sns.histplot(data=titanic_data, x='Fare', bins=30)
plt.title('Fare Distribution')
plt.show()

titanic_data['CabinDeck'] = titanic_data['Cabin'].str[0]
sns.countplot(data=titanic_data, x='CabinDeck', hue='Survived', order=sorted(titanic_data['CabinDeck'].dropna().unique()))
plt.title('Cabin Deck vs. Survival')
plt.show()

correlation_matrix = titanic_data.corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.show()
