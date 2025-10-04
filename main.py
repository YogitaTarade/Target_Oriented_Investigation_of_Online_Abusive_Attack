from flask import Flask, render_template, request
import joblib
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from tensorflow.keras.models import load_model
from gensim.models import Word2Vec
from apis.model import llm_output

# Download NLTK resources
nltk.download('stopwords')
nltk.download('wordnet')

app = Flask(__name__)

# Preprocessing functions
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    stop_words = set(stopwords.words('english'))
    tokens = [word for word in text.split() if word not in stop_words]
    lemmatizer = WordNetLemmatizer()
    text = ' '.join([lemmatizer.lemmatize(token) for token in tokens])
    return text

embedding_dimension = 300

def replace_float_with_zero_vector(features):
    if isinstance(features, np.ndarray):
        return features
    else:
        return np.zeros(embedding_dimension)

def truncate_to_100(features):
    return features[:100] if len(features) == 300 else features

def predict_query(query, models, word2vec_models, scalers):
    preprocessed_query = preprocess_text(query)
    predictions = {}


    llm_results = llm_output(query)

    for model_name, model in models.items():
        query_tokens = preprocessed_query.split()
        query_vector = np.mean([word2vec_models[model_name].wv[word] for word in query_tokens if word in word2vec_models[model_name].wv], axis=0)
        query_vector = replace_float_with_zero_vector(query_vector)
        query_vector = truncate_to_100(query_vector)
        query_vector = scalers[model_name].transform([query_vector])
        query_vector = query_vector.reshape(1, 1, query_vector.shape[1])
        prediction = model.predict(query_vector)
        #predictions[model_name] = "Toxic" if prediction >= 0.5 else "Non-Toxic"
        predictions[model_name] = 'Category: '+llm_results['category']
        
    
    # Customize outputs for specific models
    customized_predictions = {}
    for model_name, prediction in predictions.items():
        if model_name == 'identity_attack':
            #customized_predictions[model_name] = "No Identity Attack" if prediction == "Non-Toxic" else "Identity Attack"
            customized_predictions['LLM Output 2'] = 'Type: '+llm_results['toxicity_type']
        elif model_name == 'insult':
            customized_predictions[model_name] = "Insult" if prediction == "Toxic" else "No Insult"
        elif model_name == 'obscene':
            customized_predictions[model_name] = "Obscene" if prediction == "Toxic" else "Non-Obscene"
        else:
            customized_predictions[model_name] = prediction  # Default case for toxicity model
    


    return customized_predictions

# Load models and Word2Vec models
models = {
    'toxicity': load_model('Models/toxicity_model.keras'),
    'identity_attack': load_model('Models/identity_attack.keras'),
    'insult': load_model('Models/insult_model.keras'),
    'obscene': load_model('Models/obscene_model.keras')
}

word2vec_models = {
    'toxicity': Word2Vec.load("Models/word2vec_toxicity.model"),
    'identity_attack': Word2Vec.load("Models/word2vec_identity_attack.model"),
    'insult': Word2Vec.load("Models/word2vec_insult.model"),
    'obscene': Word2Vec.load("Models/word2vec_obscene.model")
}

scalers = {
    'toxicity': joblib.load('Models/fitted_scaler_toxicity.pkl'),
    'identity_attack': joblib.load('Models/fitted_scaler_identity_attack.pkl'),
    'insult': joblib.load('Models/fitted_scaler_insult.pkl'),
    'obscene': joblib.load('Models/fitted_scaler_obscene.pkl')
}

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        user_input = request.form['user_input']
        results = predict_query(user_input, models, word2vec_models, scalers)
        return render_template('index.html', results=results, user_input=user_input)
    return render_template('index.html')

if __name__ == '__main__':
    app.run(debug=True)
