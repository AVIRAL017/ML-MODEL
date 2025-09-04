import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

print("Loading and preparing data...")

df_fake = pd.read_csv(r'archive\Fake.csv')
df_real = pd.read_csv(r'archive\True.csv')

df_fake['label'] = 0
df_real['label'] = 1

df = pd.concat([df_fake, df_real], ignore_index=True)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

print("Data loaded and shuffled successfully.")
print(f"Total articles: {len(df)}")

X = df['text']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("\nData split into training and testing sets.")
print(f"Training set size: {len(X_train)} articles")
print(f"Testing set size: {len(X_test)} articles")

print("\nConverting text data to numerical features using TF-IDF...")

tfidf_vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)
tfidf_train = tfidf_vectorizer.fit_transform(X_train) 
tfidf_test = tfidf_vectorizer.transform(X_test)

print("Text data vectorized successfully.")

print("\nTraining the Passive Aggressive Classifier model...")

pac = PassiveAggressiveClassifier(max_iter=50)
pac.fit(tfidf_train, y_train)

print("Model training complete.")

print("\nEvaluating the model...")

y_pred = pac.predict(tfidf_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy * 100:.2f}%")

conf_matrix = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(conf_matrix)

print("\n--- Testing the model with a new article ---")

new_article_text = "“I have already arrived in Washington, tomorrow I am meeting with President Trump. Tomorrow we are also speaking with European leaders. I am grateful to @POTUS for the invitation. We all share a strong desire to end this war quickly and reliably. And peace must be lasting. Not like it was years ago, when Ukraine was forced to give up Crimea and part of our East—part of Donbas—and Putin simply used it as a springboard for a new attack. "
vectorized_new_article = tfidf_vectorizer.transform([new_article_text])
prediction = pac.predict(vectorized_new_article)

if prediction[0] == 1:
    print("Prediction: This article is likely REAL.")
else:
    print("Prediction: This article is likely FAKE.")