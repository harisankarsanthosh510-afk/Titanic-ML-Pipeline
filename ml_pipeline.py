import pandas as pd
from sklearn.model_selection import train_test_split

# --- LOAD DATA ---
train_data = pd.read_csv('titanic/train.csv')
test_data = pd.read_csv('titanic/test.csv')

# --- 1. ENCODE CATEGORIES ---
train_data['Sex'] = train_data['Sex'].map({'male': 0, 'female': 1})
# Fill missing ages so scikit-learn doesn't throw an error later
train_data['Age'] = train_data['Age'].fillna(train_data['Age'].median())

# --- 2. SEPARATE FEATURES (X) AND TARGET (y) ---
features = ['Pclass', 'Sex', 'Age', 'Fare']
X = train_data[features]
y = train_data['Survived']

# --- 3. TRAIN/TEST SPLIT ---
# test_size=0.2 holds back 20% of the data for testing.
# random_state=42 ensures you get the exact same random split every time you run it.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Print the results to confirm it worked!
print("Step 1 Complete! Here is the breakdown of your data:")
print(f"Total rows in original data: {len(X)}")
print(f"Rows given to the model to learn from (X_train): {len(X_train)}")
print(f"Rows hidden away for testing later (X_test): {len(X_test)}")

# ==========================================
# PART 2, STEP 2: TRAIN THE MODELS
# ==========================================

# 1. Import your algorithms
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# 2. Initialize the models
# (We add max_iter=1000 to LogisticRegression to give the math enough time to calculate)
# (We add random_state=42 to the trees so your results stay consistent every time you run it)
log_model = LogisticRegression(max_iter=1000)
tree_model = DecisionTreeClassifier(random_state=42)
rf_model = RandomForestClassifier(random_state=42)

# 3. Train (fit) each one on your training data
print("\n--- Training Models ---")

# The .fit() command is where the model actually "reads" the flashcards to learn
log_model.fit(X_train, y_train)
print("1. Logistic Regression trained!")

tree_model.fit(X_train, y_train)
print("2. Decision Tree trained!")

rf_model.fit(X_train, y_train)
print("3. Random Forest trained!")

print("\nStep 2 Complete! All three models are fully trained and ready for testing.")

# ==========================================
# PART 2, STEP 3: TEST AND EVALUATE ACCURACY
# ==========================================
from sklearn.metrics import accuracy_score

print("\n--- Model Test Results ---")

# 1. Grade Logistic Regression
log_pred = log_model.predict(X_test)
log_accuracy = accuracy_score(y_test, log_pred)
print(f"Logistic Regression Accuracy: {log_accuracy * 100:.2f}%")

# 2. Grade Decision Tree
tree_pred = tree_model.predict(X_test)
tree_accuracy = accuracy_score(y_test, tree_pred)
print(f"Decision Tree Accuracy: {tree_accuracy * 100:.2f}%")

# 3. Grade Random Forest
rf_pred = rf_model.predict(X_test)
rf_accuracy = accuracy_score(y_test, rf_pred)
print(f"Random Forest Accuracy: {rf_accuracy * 100:.2f}%")

# ==========================================
# PART 2, STEP 4: VISUALIZE PERFORMANCE
# ==========================================
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay

print("\n--- Generating Visualizations ---")
print("Note: Close the first graph window to allow the second one to pop up!")

# 1. Confusion Matrix (Using your winning log_model)
ConfusionMatrixDisplay.from_estimator(log_model, X_test, y_test, cmap='Blues')
plt.title("Confusion Matrix: Logistic Regression")
plt.show()

# 2. ROC Curve (Using your winning log_model)
RocCurveDisplay.from_estimator(log_model, X_test, y_test)
plt.title("ROC Curve: Logistic Regression")
plt.show()

print("Pipeline Complete! All requirements met.")