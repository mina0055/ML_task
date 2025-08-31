import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, confusion_matrix
import tkinter as tk
from tkinter import ttk, messagebox
import joblib

# Load data
train_data = pd.read_csv('train_Data.csv')
test_data = pd.read_csv('test_Data.csv')

# Display dataset info
print("== TRAIN DATA INFO ==")
print(train_data.info())
print("\n== TEST DATA INFO ==")
print(test_data.info())

# Convert categorical variables to numerical
train_data['gender'] = train_data['gender'].map({'Male': 0, 'Female': 1, 'Other': 2})
test_data['gender'] = test_data['gender'].map({'Male': 0, 'Female': 1, 'Other': 2})

smoking_map = {'never': 0, 'former': 1, 'current': 2, 'other': 3}
train_data['smoking_history'] = train_data['smoking_history'].map(smoking_map)
test_data['smoking_history'] = test_data['smoking_history'].map(smoking_map)

# Fill missing values with mean
train_data.fillna(train_data.mean(), inplace=True)
test_data.fillna(test_data.mean(), inplace=True)

# Separate features and target
X_train = train_data.drop('diabetes', axis=1)
y_train = train_data['diabetes']
X_test = test_data.drop('diabetes', axis=1)
y_test = test_data['diabetes']

# Train Logistic Regression model
model = LogisticRegression(max_iter=1500)
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Calculate F1 score
f1 = f1_score(y_test, y_pred)
print(f"\nF1 Score: {f1:.4f}")

# Create confusion matrix
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)

# Create visualizations
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
correlation = train_data.corr()
sns.heatmap(correlation, annot=True, cmap='coolwarm')
plt.title('Feature Correlation')

plt.subplot(1, 2, 2)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')

plt.tight_layout()
plt.savefig('0xAI-MachineLearning/Task1_Diabetes_classify/Logistic Regression/results.png')
plt.show()

print("\nLogistic Regression training completed successfully!")

# Save the trained model
joblib.dump(model, '0xAI-MachineLearning/Task1_Diabetes_classify/diabetes_model.pkl')

# GUI Application
class DiabetesPredictorApp:
    def init(self, root):
        self.root = root
        self.root.title("Diabetes Prediction System")
        self.root.geometry("500x600")
        
        # Load the trained model
        self.model = joblib.load('0xAI-MachineLearning/Task1_Diabetes_classify/diabetes_model.pkl')
        
        self.create_widgets()
    
    def create_widgets(self):
        # Main frame
        main_frame = ttk.Frame(self.root, padding="20")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Title
        title_label = ttk.Label(main_frame, text="Diabetes Prediction", 
                               font=("Arial", 16, "bold"))
        title_label.grid(row=0, column=0, columnspan=2, pady=20)
        
        # Input fields
        self.entries = {}
        labels = [
            "Gender (0=Male, 1=Female, 2=Other)",
            "Age",
            "Hypertension (0=No, 1=Yes)",
            "Heart Disease (0=No, 1=Yes)",
            "Smoking History (0=never, 1=former, 2=current, 3=other)",
            "BMI",
            "HbA1c Level",
            "Blood Glucose Level"
        ]
        
        for i, label in enumerate(labels):
            ttk.Label(main_frame, text=label).grid(row=i+1, column=0, sticky=tk.W, pady=5)
            entry = ttk.Entry(main_frame)
            entry.grid(row=i+1, column=1, pady=5, padx=10)
            self.entries[label] = entry
        
        # Predict button
        predict_btn = ttk.Button(main_frame, text="Predict Diabetes", command=self.predict)
        predict_btn.grid(row=len(labels)+1, column=0, columnspan=2, pady=20)
        
        # Result label
        self.result_label = ttk.Label(main_frame, text="", font=("Arial", 14))
        self.result_label.grid(row=len(labels)+2, column=0, columnspan=2, pady=10)
        
        # Info label
        info_label = ttk.Label(main_frame, text="Enter patient details above and click 'Predict'", 
                              font=("Arial", 10), foreground="gray")
        info_label.grid(row=len(labels)+3, column=0, columnspan=2, pady=10)
    
    def predict(self):
        try:
            # Get input values
            input_data = []
            for label in [
                "Gender (0=Male, 1=Female, 2=Other)",
                "Age",
                "Hypertension (0=No, 1=Yes)",
                "Heart Disease (0=No, 1=Yes)",
                "Smoking History (0=never, 1=former, 2=current, 3=other)",
                "BMI",
                "HbA1c Level",
                "Blood Glucose Level"
            ]:
                value = float(self.entries[label].get())
                input_data.append(value)
            
            # Make prediction
            prediction = self.model.predict([input_data])[0]
            probability = self.model.predict_proba([input_data])[0][1]
            
            # Display result
            if prediction == 1:
                result_text = f"Diabetes Detected!\nProbability: {probability:.2%}"
                self.result_label.config(text=result_text, foreground="red")
            else:
                result_text = f"No Diabetes Detected\nProbability: {probability:.2%}"
                self.result_label.config(text=result_text, foreground="green")
                
        except ValueError:
            messagebox.showerror("Input Error", "Please enter valid numbers in all fields")
        except Exception as e:
            messagebox.showerror("Error", f"An error occurred: {str(e)}")

# Run the application
if __name__ == "main":
    root = tk.Tk()
    app = DiabetesPredictorApp(root)
    root.mainloop()