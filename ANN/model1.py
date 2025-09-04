import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

# --- 1. Data Loading and Preparation ---
print("Loading and preparing data...")
df_fake = pd.read_csv(r'ML MODEL\MODEL 1\archive\Fake.csv')
df_real = pd.read_csv(r'ML MODEL\MODEL 1\archive\True.csv')

df_fake['label'] = 0
df_real['label'] =  

df = pd.concat([df_fake, df_real], ignore_index=True)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)
print(f"Data loaded. Total articles: {len(df)}")

# --- 2. Feature and Target Separation & Data Splitting ---
X = df['text']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Data split. Training set: {len(X_train)}, Testing set: {len(X_test)}")

# --- 3. Text Vectorization using TF-IDF ---
print("\nConverting text data to numerical features using TF-IDF...")
tfidf_vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)
tfidf_train = tfidf_vectorizer.fit_transform(X_train)
tfidf_test = tfidf_vectorizer.transform(X_test)
print(f"Text vectorized. Number of features: {tfidf_train.shape[1]}")

# --- 4. Convert Sparse Matrices to Dense Arrays ---
print("Converting sparse matrices to dense format for the ANN...")
X_train_dense = tfidf_train.toarray()
X_test_dense = tfidf_test.toarray()

# --- 5. Build the Artificial Neural Network (ANN) ---
print("\nBuilding the ANN model...")
model = Sequential([
    # Input layer and first hidden layer
    Dense(units=128, activation='relu', input_shape=(X_train_dense.shape[1],)),
    
    # Dropout layer to prevent overfitting
    Dropout(0.2),
    
    # Second hidden layer
    Dense(units=64, activation='relu'),
    
    # Output layer
    Dense(units=1, activation='sigmoid')
])

# --- 6. Compile the Model ---
print("Compiling the model...")
model.compile(optimizer='adam', 
              loss='binary_crossentropy', 
              metrics=['accuracy'])

# --- 7. Train the Model ---
print("Training the model...")
model.fit(X_train_dense, y_train, 
          epochs=5, 
          batch_size=32, 
          validation_data=(X_test_dense, y_test))

# --- 8. Evaluate the Model ---
print("\nEvaluating the model...")
y_pred_proba = model.predict(X_test_dense)
y_pred = (y_pred_proba > 0.5).astype(int)

accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy * 100:.2f}%")

conf_matrix = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(conf_matrix)

# --- 9. Test with a New Article ---
print("\n--- Testing the model with a new article ---")
new_article_text = "“I have already arrived in Washington, tomorrow I am meeting with President Trump. Tomorrow we are also speaking with European leaders. I am grateful to @POTUS for the invitation. We all share a strong desire to end this war quickly and reliably. And peace must be lasting. Not like it was years ago, when Ukraine was forced to give up Crimea and part of our East—part of Donbas—and Putin simply used it as a springboard for a new attack. "
vectorized_new_article = tfidf_vectorizer.transform([new_article_text]).toarray()
prediction_proba = model.predict(vectorized_new_article)[0][0]
prediction = 1 if prediction_proba > 0.5 else 0

print(f"Model's confidence (probability of being REAL): {prediction_proba:.4f}")
if prediction == 1:
    print("Prediction: This article is likely REAL.")
else:
    print("Prediction: This article is likely FAKE.")