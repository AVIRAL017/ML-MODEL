import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# Use the BART large CNN model for summarization
model_name = "facebook/bart-large-cnn"

# Load tokenizer and model
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

# If you have a GPU, move the model to the GPU
# device = "cuda" if torch.cuda.is_available() else "cpu"
# model.to(device)

news_article = """
The Indian Space Research Organisation (ISRO) is set to launch its third lunar mission, Chandrayaan-3, in mid-2023. 
The mission aims for a soft landing on the moon's surface, a feat that its predecessor, Chandrayaan-2, narrowly missed in 2019. 
Chandrayaan-3 will not include an orbiter, instead relying on the one already in place from the previous mission. 
The primary objectives are to demonstrate a safe landing, rover mobility on the lunar surface, and to conduct in-situ scientific experiments. 
Success in this mission would make India the fourth country to achieve a soft lunar landing, bolstering its position as a major space-faring nation.
"""

# Tokenize the input text
inputs = tokenizer(news_article, max_length=1024, return_tensors="pt", truncation=True)
# inputs = inputs.to(device)  # Uncomment if using GPU

# Generate the summary with custom parameters
summary_ids = model.generate(
    inputs.input_ids,
    max_length=80,
    min_length=25,
    num_beams=5,
    length_penalty=2.0,
    no_repeat_ngram_size=3,
    early_stopping=True
)

# Decode the generated IDs back to text
summary = tokenizer.batch_decode(
    summary_ids,
    skip_special_tokens=True,
    clean_up_tokenization_spaces=False
)[0]

print("--- BART Summary ---")
print(summary)
